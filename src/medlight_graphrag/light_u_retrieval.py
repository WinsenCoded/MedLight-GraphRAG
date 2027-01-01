"""
Light-U-Retrieval: Full Top-Down + Bottom-Up Clinical U-Retrieval in Constant 2 LLM Calls.

Workflow:
- Call 1 (Prompt P3, <100 tokens): Dual-Level Clinical Keywords + MedGraphRAG Clinical Tags.
- Top-Down Navigation (0 LLM calls): Clinical Tag Super-Nodes -> High-Level Relation Keys (K_e) & Low-Level Entity Keys (K_v).
- Bottom-Up Triple-Tier Expansion (0 LLM calls): 2-Hop Personalized PageRank across Tier-3 UMLS -> Tier-2 Textbooks -> Tier-1 Case Chunks.
- HPC Neural Reranking & Strict Token-Budget Packer (0 LLM calls): Maximizes clinical signal density within B_max tokens.
- Call 2 (Prompt P4): Single-Pass Evidence-Grounded Synthesis with verifiable [T1/T2/T3] inline citations.
- Zero-Hallucination Citation Verifier (0 LLM calls): Deterministically audits every bracketed citation.
"""

from __future__ import annotations

import re
import time
from typing import Literal

import networkx as nx

from medlight_graphrag.embeddings import BaseReranker, LexicalFallbackReranker, MultilingualClinicalReranker
from medlight_graphrag.language import (
    LanguageMode,
    ResolvedLanguage,
    expand_indonesian_terms,
    resolve_language,
)
from medlight_graphrag.light_triple_graph import LightTripleGraph
from medlight_graphrag.llm_client import parse_json_robust
from medlight_graphrag.schemas import (
    CitationAuditResult,
    DualKeywords,
    EvidenceItem,
    QueryResult,
    RetrievedContext,
)
from medlight_graphrag.telemetry import count_tokens

CITATION_PATTERN = re.compile(r"\[(T[123]:[A-Za-z0-9_\-:]+|E\d+)\]")
ALIAS_GROUP_PATTERN = re.compile(r"\[((?:E\d+)(?:\s*[,;]\s*E\d+)*)\]")
PAREN_ALIAS_GROUP_PATTERN = re.compile(r"(?<!APOE\s)(?<!apoe\s)(?<!prostaglandin\s)(?<!estradiol\s)\(((?:E\d+)(?:\s*[,;]\s*E\d+)*)\)")
FINAL_CHOICE_PATTERN = re.compile(
    r"(?:Final Answer|Jawaban Akhir)\s*:\s*\*?\*?(Yes|No|Maybe|Ya|Tidak|Mungkin|True|False|Benar|Salah|Mixture|Campuran|Unproven|Tidak Terbukti|[A-E])\b",
    flags=re.IGNORECASE,
)

_ID_CHOICE_NORMALIZE: dict[str, str] = {
    "YA": "YES",
    "TIDAK": "NO",
    "MUNGKIN": "MAYBE",
    "BENAR": "TRUE",
    "SALAH": "FALSE",
    "CAMPURAN": "MIXTURE",
    "TIDAK TERBUKTI": "UNPROVEN",
}


def expand_citation_aliases(answer_text: str, alias_map: dict[str, str]) -> str:
    """
    Deterministically expand short LLM-friendly aliases ([E1], [E1, E2], and mapped parenthesized
    variants like (E1) occasionally emitted in multilingual prose) to canonical [T1/T2/T3:ID] tags.
    Unmapped bracketed aliases (e.g. [E99]) are preserved so verify_citations() strictly flags them.
    """
    if not alias_map:
        return answer_text

    def _replace_bracket_group(match: re.Match[str]) -> str:
        raw_tokens = [tok.strip() for tok in re.split(r"[,;]", match.group(1)) if tok.strip()]
        expanded: list[str] = []
        for tok in raw_tokens:
            canonical = alias_map.get(tok)
            if canonical:
                expanded.append(f"[{canonical}]")
            else:
                # Keep unmapped fabricated alias as-is so verify_citations() strictly flags it as hallucinated
                expanded.append(f"[{tok}]")
        return "".join(expanded)

    def _replace_paren_group(match: re.Match[str]) -> str:
        raw_tokens = [tok.strip() for tok in re.split(r"[,;]", match.group(1)) if tok.strip()]
        if all(tok in alias_map for tok in raw_tokens):
            return "".join(f"[{alias_map[tok]}]" for tok in raw_tokens)
        return match.group(0)

    out = ALIAS_GROUP_PATTERN.sub(_replace_bracket_group, answer_text)
    return PAREN_ALIAS_GROUP_PATTERN.sub(_replace_paren_group, out)


def verify_citations(answer_text: str, valid_citation_ids: set[str]) -> CitationAuditResult:
    """Zero-Hallucination Deterministic Citation Verifier (0 LLM calls)."""
    found = CITATION_PATTERN.findall(answer_text)
    unique_found = list(dict.fromkeys(found))
    valid = [cid for cid in unique_found if cid in valid_citation_ids]
    hallucinated = [cid for cid in unique_found if cid not in valid_citation_ids]
    precision = (len(valid) / len(unique_found)) if unique_found else 0.0
    tiers = sorted({int(cid[1]) for cid in valid if len(cid) >= 2 and cid[1].isdigit()})
    return CitationAuditResult(
        cited_ids=unique_found,
        valid_cited_ids=valid,
        hallucinated_cited_ids=hallucinated,
        citation_precision=round(precision, 4),
        tiers_covered=tiers,
    )


def extract_final_choice(answer_text: str) -> str | None:
    match = FINAL_CHOICE_PATTERN.search(answer_text)
    if not match:
        return None
    val = match.group(1).strip().upper()
    return _ID_CHOICE_NORMALIZE.get(val, val)


class LightURetrieval:
    """Executes MedLight-GraphRAG online retrieval and synthesis in constant 2 LLM calls."""

    def __init__(
        self,
        triple_graph: LightTripleGraph,
        reranker: BaseReranker | None = None,
        enable_reranker: bool = True,
        enable_relevance_gating: bool = True,
        relevance_threshold: float = 0.50,
        min_keep_evidence: int = 2,
        enable_short_alias_citations: bool = True,
        retrieval_mode: Literal["hybrid", "low_only", "high_only"] = "hybrid",
        top_k_tags: int = 3,
        top_k_entities: int = 12,
        top_k_relations: int = 12,
        ppr_alpha: float = 0.85,
        token_budget: int = 3000,
        language: LanguageMode = "en",
        global_tier2_graph: LightTripleGraph | None = None,
        local_tier2_priority_bonus: float = 0.06,
    ) -> None:
        self.tg = triple_graph
        self.global_tier2_graph = global_tier2_graph
        self.local_tier2_priority_bonus = local_tier2_priority_bonus
        self.reranker = reranker or LexicalFallbackReranker(telemetry=triple_graph.telemetry)
        self.enable_reranker = enable_reranker
        self.enable_relevance_gating = enable_relevance_gating
        self.relevance_threshold = relevance_threshold
        self.min_keep_evidence = min_keep_evidence
        self.enable_short_alias_citations = enable_short_alias_citations
        self.retrieval_mode = retrieval_mode
        self.top_k_tags = top_k_tags
        self.top_k_entities = top_k_entities
        self.top_k_relations = top_k_relations
        self.ppr_alpha = ppr_alpha
        self.token_budget = token_budget
        self.language: LanguageMode = language

    def _extract_dual_keywords(self, query: str, resolved_lang: ResolvedLanguage = "en") -> DualKeywords:
        """
        Call 1: LightRAG Dual-Level Keyword Extraction + MedGraphRAG Tag Router.
        When `resolved_lang == 'id'`, uses P3_DUAL_KEYWORDS_ID to produce English canonical
        UMLS keywords + English bridge query + Indonesian native keywords in ONE single call
        (0 extra LLM calls!).
        """
        if resolved_lang == "id":
            prompt = self.tg.prompts.render("P3_DUAL_KEYWORDS_ID", user_query=query)
            raw = self.tg.llm.complete(prompt, phase="query_keywords", json_mode=True, max_tokens=180, temperature=0.0)
            parsed = parse_json_robust(raw)
            low_kw = [str(x) for x in parsed.get("low_level_keywords", []) if str(x).strip()]
            # Deterministically augment with Indonesian clinical abbreviation -> English UMLS bridge (0 LLM calls)
            for en_term in expand_indonesian_terms(query):
                if all(en_term.lower() != k.lower() for k in low_kw):
                    low_kw.append(en_term)
            return DualKeywords(
                low_level_keywords=low_kw[:6],
                high_level_keywords=[str(x) for x in parsed.get("high_level_keywords", []) if str(x).strip()][:5],
                clinical_tags=[str(x) for x in parsed.get("clinical_tags", []) if str(x).strip()][:3],
                native_keywords=[str(x) for x in parsed.get("native_keywords", []) if str(x).strip()][:5],
                english_query=str(parsed.get("english_query", "")).strip(),
                detected_language="id",
            )

        prompt = self.tg.prompts.render("P3_DUAL_KEYWORDS", user_query=query)
        raw = self.tg.llm.complete(prompt, phase="query_keywords", json_mode=True, max_tokens=100, temperature=0.0)
        parsed = parse_json_robust(raw)
        return DualKeywords(
            low_level_keywords=[str(x) for x in parsed.get("low_level_keywords", [])][:5],
            high_level_keywords=[str(x) for x in parsed.get("high_level_keywords", [])][:5],
            clinical_tags=[str(x) for x in parsed.get("clinical_tags", [])][:3],
            detected_language="en",
        )

    def retrieve(
        self,
        query: str,
        token_budget: int | None = None,
        language: LanguageMode | None = None,
    ) -> RetrievedContext:
        budget = token_budget or self.token_budget
        lang_mode: LanguageMode = language if language is not None else self.language
        resolved_lang = resolve_language(lang_mode, query)
        dual_kw = self._extract_dual_keywords(query, resolved_lang=resolved_lang)

        # Cross-lingual bridge query: for Indonesian queries, use Call-1 English clinical bridge for
        # English MedCPT/SapBERT dense retrieval, Tier-2 textbooks, and MedCPT-Cross-Encoder reranking!
        retrieval_query = dual_kw.english_query if (resolved_lang == "id" and dual_kw.english_query) else query

        # Build query vectors (0 LLM calls)
        low_text = "; ".join(dual_kw.low_level_keywords) or retrieval_query
        high_text = "; ".join(dual_kw.high_level_keywords) or retrieval_query
        native_kw_text = " ".join(dual_kw.native_keywords)
        q_vecs = self.tg.embedder.encode_queries([low_text, high_text, retrieval_query], phase="query_embed")
        q_low_vec, q_high_vec, q_full_vec = q_vecs[0], q_vecs[1], q_vecs[2]

        # --------------------------------------------------------------
        # TOP-DOWN NAVIGATION: Clinical Tag Super-Nodes -> Seed Nodes
        # --------------------------------------------------------------
        matched_tags = set(dual_kw.clinical_tags)
        if self.tg.enable_tag_hierarchy and len(self.tg.tag_index) > 0:
            for tag_name, _ in self.tg.tag_index.search(q_high_vec, top_k=self.top_k_tags):
                matched_tags.add(tag_name)

        ppr_seeds: dict[str, float] = {}
        for tag in matched_tags:
            tag_node = f"TAG:{tag}"
            if tag_node in self.tg.graph:
                ppr_seeds[tag_node] = ppr_seeds.get(tag_node, 0.0) + 0.5

        # Match Low-Level Entity Keys (K_v) via Hybrid Dense + BM25 RRF
        entity_hits: list[tuple[str, float]] = []
        if self.retrieval_mode in ("hybrid", "low_only") and len(self.tg.entity_index) > 0:
            ent_q_text = f"{low_text} {native_kw_text}".strip()
            entity_hits = self.tg.entity_index.search(q_low_vec, top_k=self.top_k_entities, query_text=ent_q_text)
            for eid, sim in entity_hits:
                tag_boost = 1.2 if (self.tg.entities[eid].clinical_tag in matched_tags) else 1.0
                ppr_seeds[eid] = ppr_seeds.get(eid, 0.0) + max(sim, 0.05) * tag_boost

        # Match High-Level Relation Keys (K_e) via Hybrid Dense + BM25 RRF
        relation_hits: list[tuple[str, float]] = []
        if self.retrieval_mode in ("hybrid", "high_only") and len(self.tg.relation_index) > 0:
            relation_hits = self.tg.relation_index.search(q_high_vec, top_k=self.top_k_relations, query_text=high_text)
            for rid, sim in relation_hits:
                rel = self.tg.relations[rid]
                ppr_seeds[rel.source_id] = ppr_seeds.get(rel.source_id, 0.0) + max(sim, 0.05) * 0.8
                ppr_seeds[rel.target_id] = ppr_seeds.get(rel.target_id, 0.0) + max(sim, 0.05) * 0.8

        # --------------------------------------------------------------
        # BOTTOM-UP TRIPLE-TIER EXPANSION via Personalized PageRank (0 LLM calls)
        # --------------------------------------------------------------
        ppr_scores: dict[str, float] = {}
        if ppr_seeds and len(self.tg.graph) > 0:
            total_w = sum(ppr_seeds.values())
            personalization = {n: w / total_w for n, w in ppr_seeds.items() if n in self.tg.graph}
            if personalization:
                try:
                    ppr_scores = nx.pagerank(
                        self.tg.graph.to_undirected(),
                        alpha=self.ppr_alpha,
                        personalization=personalization,
                        max_iter=50,
                    )
                except Exception:
                    ppr_scores = personalization

        # Collect candidate citable EvidenceItems across all 3 tiers
        candidates: list[EvidenceItem] = []
        seen_ids: set[str] = set()

        # 0. LightRAG Mix-Mode + MedGraphRAG Bottom-Up Tier-1 Source Passage Recovery (0 LLM calls)
        # Reconstructs FULL source document by assembling sibling chunks so Results/Conclusion are NEVER cut off!
        if len(self.tg.tier1_index) > 0:
            seen_source_docs: set[str] = set()
            t1_q_text = f"{native_kw_text} {low_text} {query}".strip()
            for t1_cid, sim in self.tg.tier1_index.search(q_full_vec, top_k=5, query_text=t1_q_text):
                if t1_cid not in self.tg.chunks:
                    continue
                t1_chunk = self.tg.chunks[t1_cid]
                if t1_chunk.source_doc in seen_source_docs:
                    continue
                seen_source_docs.add(t1_chunk.source_doc)
                # Assemble all sibling chunks belonging to the same primary study/case in original order
                sibling_chunks = sorted(
                    [c for c in self.tg.chunks.values() if c.tier == 1 and c.source_doc == t1_chunk.source_doc],
                    key=lambda c: c.chunk_id,
                )
                full_text = " ".join(c.text for c in sibling_chunks)
                t1_key = f"T1CHUNK:{t1_cid}"
                if t1_key not in seen_ids:
                    t1_text = f"Primary Clinical Evidence ({t1_chunk.source_doc}): {full_text}"
                    candidates.append(
                        EvidenceItem(
                            citation_id=f"T1:{t1_cid}",
                            tier=1,
                            level="low",
                            content=t1_text,
                            score=float(sim * 1.25 + 2.0 * ppr_scores.get(t1_cid, 0.0)),
                            token_count=count_tokens(t1_text) + 8,
                        )
                    )
                    seen_ids.add(t1_key)

        # 0b. Query-Time Live UMLS Tier-3 Grounding + Multi-Hop Semantic Bridge (0 extra LLM calls — SQLite cached ~3ms!)
        # Ensures open-book medical QA (MedQA/MedMCQA) without Tier-1 docs STILL gets real [T3:CUI] grounding
        # and uses UMLS official semantic relations to bridge Tier-3 concepts to relevant Tier-2 textbook passages.
        umls_expansion_terms: list[str] = []
        umls_bridge_targets: set[str] = set()
        if self.tg.enable_tier3_umls and self.tg.umls is not None:
            for kw in dual_kw.low_level_keywords[:3]:
                uc = self.tg.umls.lookup_term(kw, fetch_relations=True)
                if uc is not None:
                    self.tg._upsert_tier3_umls_node(uc)
                    umls_expansion_terms.append(uc.preferred_name)
                    for r in uc.relations[:5]:
                        tgt = str(r.get("target", "")).strip().lower()
                        if len(tgt) >= 4:
                            umls_bridge_targets.add(tgt)
                    u_key = f"T3:{uc.cui}"
                    if u_key not in seen_ids:
                        rel_snippet = ""
                        if uc.relations:
                            rel_str = "; ".join(f"{r['relation']}->{r['target']}" for r in uc.relations[:4])
                            rel_snippet = f" | UMLS Relations: {rel_str}"
                        u_text = (
                            f"UMLS {uc.preferred_name} ({', '.join(uc.semantic_types[:2])}): "
                            f"{uc.definition or 'Standardized UMLS clinical concept.'}{rel_snippet}"
                        )
                        candidates.append(
                            EvidenceItem(
                                citation_id=u_key,
                                tier=3,
                                level="low",
                                content=u_text,
                                score=0.88,
                                token_count=count_tokens(u_text) + 8,
                            )
                        )
                        seen_ids.add(u_key)

        # 1. High-Level Clinical Relationships (K_e, V_e)
        for rid, sim in relation_hits:
            rel = self.tg.relations[rid]
            src_name = self.tg.entities[rel.source_id].name if rel.source_id in self.tg.entities else rel.source_id
            tgt_name = self.tg.entities[rel.target_id].name if rel.target_id in self.tg.entities else rel.target_id
            ref_chunk = rel.source_chunk_ids[0] if rel.source_chunk_ids else rid
            cid = f"T1:{ref_chunk}"
            text = f"Relation ({src_name} --[{rel.relation_label}]--> {tgt_name}; Theme: {rel.key}): {rel.value}"
            ppr_bonus = ppr_scores.get(rel.source_id, 0.0) + ppr_scores.get(rel.target_id, 0.0)
            candidates.append(
                EvidenceItem(
                    citation_id=cid,
                    tier=1,
                    level="high",
                    content=text,
                    score=float(sim + 2.0 * ppr_bonus),
                    token_count=count_tokens(text) + 8,
                )
            )
            seen_ids.add(f"REL:{rid}")

        # 2. Low-Level Grounded Entities + Bottom-Up Tier-3 UMLS & Tier-2 Textbooks
        for eid, sim in entity_hits:
            ent = self.tg.entities[eid]
            ref_chunk = ent.source_chunk_ids[0] if ent.source_chunk_ids else eid
            cid = f"T1:{ref_chunk}"
            cui_note = f" (UMLS {ent.cui})" if ent.cui else ""
            text = f"Entity {ent.name}{cui_note} [{ent.entity_type} | {ent.clinical_tag}]: {ent.value}"
            candidates.append(
                EvidenceItem(
                    citation_id=cid,
                    tier=1,
                    level="low",
                    content=text,
                    score=float(sim + 2.0 * ppr_scores.get(eid, 0.0)),
                    token_count=count_tokens(text) + 8,
                )
            )

            # Bottom-Up Tier-3 UMLS Definition & Safety Relations
            if self.tg.enable_tier3_umls and ent.cui and ent.cui in self.tg.umls_concepts:
                u_key = f"T3:{ent.cui}"
                if u_key not in seen_ids:
                    uc = self.tg.umls_concepts[ent.cui]
                    rel_snippet = ""
                    if uc.relations:
                        rel_str = "; ".join(f"{r['relation']}->{r['target']}" for r in uc.relations[:4])
                        rel_snippet = f" | UMLS Relations: {rel_str}"
                    u_text = (
                        f"UMLS {uc.preferred_name} ({', '.join(uc.semantic_types[:2])}): "
                        f"{uc.definition or 'Standardized UMLS clinical concept.'}{rel_snippet}"
                    )
                    candidates.append(
                        EvidenceItem(
                            citation_id=u_key,
                            tier=3,
                            level="low",
                            content=u_text,
                            score=float(sim * 0.95 + 2.0 * ppr_scores.get(f"UMLS:{uc.cui}", 0.0)),
                            token_count=count_tokens(u_text) + 8,
                        )
                    )
                    seen_ids.add(u_key)

            # Bottom-Up Tier-2 Authoritative Textbook Passages
            if self.tg.enable_tier2_textbooks:
                for t2_cid in ent.linked_tier2_ids[:2]:
                    t2_key = f"T2:{t2_cid}"
                    if t2_key not in seen_ids and t2_cid in self.tg.chunks:
                        t2_chunk = self.tg.chunks[t2_cid]
                        t2_text = f"Textbook ({t2_chunk.source_doc} — {t2_chunk.section_header}): {t2_chunk.text[:550]}"
                        candidates.append(
                            EvidenceItem(
                                citation_id=t2_key,
                                tier=2,
                                level="high",
                                content=t2_text,
                                score=float(sim * 0.90 + 2.0 * ppr_scores.get(t2_cid, 0.0)),
                                token_count=count_tokens(t2_text) + 8,
                            )
                        )
                        seen_ids.add(t2_key)

        # Direct Tier-2 Textbook retrieval via Hybrid Dense + BM25 RRF
        # When operating in Indonesian mode with a native Indonesian Tier-2 index, query it with the
        # native Indonesian query + bilingual keywords (and apply a gentle local guideline priority bonus).
        if self.tg.enable_tier2_textbooks and len(self.tg.tier2_index) > 0:
            is_native_id_t2 = resolved_lang == "id" and self.tg.tier2_index.language in ("id", "auto")
            if is_native_id_t2:
                native_t2_q = f"{native_kw_text} {query[:400]}".strip()
                native_t2_vec = self.tg.embedder.encode_queries([native_t2_q], phase="query_embed")[0]
                t2_queries: list[tuple[Any, str]] = [
                    (native_t2_vec, native_t2_q),
                    (q_full_vec, f"{low_text} {retrieval_query[:300]}"),
                ]
            else:
                t2_queries = [(q_full_vec, f"{low_text} {retrieval_query[:400]}")]
                if umls_expansion_terms or dual_kw.high_level_keywords:
                    bridge_str = " ".join(sorted(umls_bridge_targets)[:4])
                    expanded_q = f"{'; '.join(umls_expansion_terms)} {'; '.join(dual_kw.high_level_keywords)} {bridge_str} {retrieval_query[:260]}"
                    t2_queries.append((self.tg.embedder.encode_queries([expanded_q], phase="query_embed")[0], expanded_q))
            for qv, qtxt in t2_queries:
                for t2_cid, sim in self.tg.tier2_index.search(qv, top_k=5, query_text=qtxt):
                    t2_key = f"T2:{t2_cid}"
                    if t2_key not in seen_ids and t2_cid in self.tg.chunks:
                        t2_chunk = self.tg.chunks[t2_cid]
                        t2_prefix = "Pedoman/Referensi ID" if is_native_id_t2 else "Textbook"
                        t2_text = f"{t2_prefix} ({t2_chunk.source_doc} — {t2_chunk.section_header}): {t2_chunk.text[:1000]}"
                        # Deterministic Tier-3 -> Tier-2 UMLS Multi-Hop Bridge bonus (0 LLM tokens)
                        t2_lower = t2_chunk.text.lower()
                        bridge_hits = sum(1 for bt in umls_bridge_targets if bt in t2_lower)
                        bridge_bonus = min(0.12, 0.04 * bridge_hits)
                        local_bonus = self.local_tier2_priority_bonus if (is_native_id_t2 and self.global_tier2_graph is not None) else 0.0
                        candidates.append(
                            EvidenceItem(
                                citation_id=t2_key,
                                tier=2,
                                level="high",
                                content=t2_text,
                                score=float(sim + bridge_bonus + local_bonus),
                                token_count=count_tokens(t2_text) + 8,
                            )
                        )
                        seen_ids.add(t2_key)

        # Dual-Tier2 Bilingual Retrieval (0 extra LLM calls!):
        # Combine Primary Indonesian Tier-2 (PNPK/FORNAS/Alodokter) with Global 551K English Tier-2
        # using Call-1's English clinical bridge query + UMLS expansion terms.
        if (
            self.global_tier2_graph is not None
            and self.global_tier2_graph.enable_tier2_textbooks
            and len(self.global_tier2_graph.tier2_index) > 0
        ):
            g_bridge = " ".join(sorted(umls_bridge_targets)[:4])
            g_query = f"{'; '.join(umls_expansion_terms)} {low_text} {retrieval_query[:320]} {g_bridge}".strip()
            g_vec = self.global_tier2_graph.embedder.encode_queries([g_query], phase="query_embed")[0]
            for g_cid, sim in self.global_tier2_graph.tier2_index.search(g_vec, top_k=5, query_text=g_query):
                g_key = f"T2:{g_cid}"
                if g_key not in seen_ids and g_cid in self.global_tier2_graph.chunks:
                    g_chunk = self.global_tier2_graph.chunks[g_cid]
                    g_text = f"Global Textbook ({g_chunk.source_doc} — {g_chunk.section_header}): {g_chunk.text[:900]}"
                    g_lower = g_chunk.text.lower()
                    bridge_hits = sum(1 for bt in umls_bridge_targets if bt in g_lower)
                    bridge_bonus = min(0.12, 0.04 * bridge_hits)
                    candidates.append(
                        EvidenceItem(
                            citation_id=g_key,
                            tier=2,
                            level="high",
                            content=g_text,
                            score=float(sim + bridge_bonus),
                            token_count=count_tokens(g_text) + 8,
                        )
                    )
                    seen_ids.add(g_key)

        # --------------------------------------------------------------
        # HPC NEURAL CROSS-ENCODER RERANKING (0 LLM Calls)
        # --------------------------------------------------------------
        use_neural_gate = (
            self.enable_reranker
            and self.enable_relevance_gating
            and not isinstance(self.reranker, LexicalFallbackReranker)
        )
        if self.enable_reranker and candidates:
            import math

            # Native multilingual reranker (bge-reranker-v2-m3) scores directly against the user's
            # Indonesian query across BOTH Indonesian & English passages; English-only MedCPT scores
            # against the Call-1 English clinical bridge query.
            rerank_q = query if (resolved_lang == "id" and isinstance(self.reranker, MultilingualClinicalReranker)) else retrieval_query
            rerank_scores = self.reranker.score_pairs(rerank_q, [c.content for c in candidates], phase="query_rerank")
            for cand, r_score in zip(candidates, rerank_scores):
                # MedCPT-Cross-Encoder outputs raw logits; map smoothly into (0, 1) via sigmoid
                sig_r = 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, float(r_score)))))
                cand.rerank_confidence = round(sig_r, 4)
                cand.score = 0.35 * cand.score + 0.65 * sig_r

        # Sort descending by combined graph + neural relevance score
        candidates.sort(key=lambda x: x.score, reverse=True)

        # --------------------------------------------------------------
        # ADAPTIVE RELEVANCE-GATED TOKEN-BUDGET CONTEXT PACKER (B_max)
        # --------------------------------------------------------------
        low_items: list[EvidenceItem] = []
        high_items: list[EvidenceItem] = []
        valid_ids: set[str] = set()
        alias_map: dict[str, str] = {}
        used_tokens = 0
        packed_count = 0
        has_tier1_packed = False

        for item in candidates:
            if used_tokens + item.token_count > budget:
                continue
            # CRAG-style Adaptive Relevance Gate: prune low-relevance supplementary Tier-2/3 distractors
            # while always preserving Tier-1 primary case/study passages and at least `min_keep_evidence` items.
            if (
                use_neural_gate
                and item.tier in (2, 3)
                and item.rerank_confidence < self.relevance_threshold
                and (packed_count >= self.min_keep_evidence or has_tier1_packed)
            ):
                continue

            packed_count += 1
            alias = f"E{packed_count}"
            item.alias = alias
            alias_map[alias] = item.citation_id
            if item.tier == 1:
                has_tier1_packed = True
            if item.level == "low":
                low_items.append(item)
            else:
                high_items.append(item)
            valid_ids.add(item.citation_id)
            used_tokens += item.token_count

        return RetrievedContext(
            dual_keywords=dual_kw,
            low_level_items=low_items,
            high_level_items=high_items,
            total_context_tokens=used_tokens,
            token_budget=budget,
            valid_citation_ids=valid_ids,
            alias_map=alias_map,
        )

    def query(
        self,
        user_query: str,
        task_type: str = "mcq",
        token_budget: int | None = None,
        language: LanguageMode | None = None,
    ) -> QueryResult:
        """Full Light-U-Retrieval + Single-Pass Synthesis (strictly 2 LLM calls total, EN or ID)."""
        t0 = time.perf_counter()
        cursor = self.tg.telemetry.snapshot_index()

        lang_mode: LanguageMode = language if language is not None else self.language
        resolved_lang = resolve_language(lang_mode, user_query)

        # Call 1 + Graph Navigation + Reranking + Relevance-Gated Token Packing
        ctx = self.retrieve(user_query, token_budget=token_budget, language=resolved_lang)

        if resolved_lang == "id":
            task_instructions = {
                "mcq": "Berikan penalaran klinis ringkas berbasis bukti dalam Bahasa Indonesia, lalu akhiri persis dengan `Jawaban Akhir: <HURUF>` (contoh: Jawaban Akhir: A).",
                "yes_no_maybe": "Berikan penalaran klinis ringkas berbasis bukti dalam Bahasa Indonesia, lalu akhiri persis dengan `Jawaban Akhir: Ya`, `Jawaban Akhir: Tidak`, atau `Jawaban Akhir: Mungkin`.",
                "fact_check": "Evaluasi klaim kesehatan secara kritis disertai sitasi dalam Bahasa Indonesia, lalu akhiri dengan `Jawaban Akhir: Benar`, `Jawaban Akhir: Salah`, `Jawaban Akhir: Campuran`, atau `Jawaban Akhir: Tidak Terbukti`.",
                "long_form": "Tuliskan penjelasan klinis yang komprehensif, terstruktur, dan bersitasi lengkap dalam Bahasa Indonesia mencakup jawaban langsung, bukti primer & mekanisme, serta implikasi klinis & peringatan keamanan.",
            }
            prompt_id = "P4_LONGFORM_SYNTH_ID" if task_type == "long_form" else "P4_EVIDENCE_SYNTH_ID"
        else:
            task_instructions = {
                "mcq": "Provide concise evidence-cited clinical reasoning, then end with exactly `Final Answer: <LETTER>` (e.g., Final Answer: A).",
                "yes_no_maybe": "Provide concise evidence-cited reasoning, then end with exactly `Final Answer: Yes`, `Final Answer: No`, or `Final Answer: Maybe`.",
                "fact_check": "Evaluate the health claim rigorously with citations, then end with `Final Answer: True`, `Final Answer: False`, `Final Answer: Mixture`, or `Final Answer: Unproven`.",
                "long_form": "Write a comprehensive, structured, evidence-cited clinical explanation covering direct answer, primary evidence & mechanism, and clinical implications & safety warnings.",
            }
            prompt_id = "P4_LONGFORM_SYNTH" if task_type == "long_form" else "P4_EVIDENCE_SYNTH"

        format_instr = task_instructions.get(task_type, task_instructions["long_form"])

        # Task-Adaptive Synthesis Prompt (still strictly Call 2 of 2!)
        max_gen_tokens = 1400 if task_type == "long_form" else 600
        use_aliases = self.enable_short_alias_citations and bool(ctx.alias_map)

        # Call 2: Single-Pass Evidence-Grounded Clinical Synthesis
        synth_prompt = self.tg.prompts.render(
            prompt_id,
            token_budget=ctx.token_budget,
            high_level_context=ctx.format_high_level(use_aliases=use_aliases),
            low_level_context=ctx.format_low_level(use_aliases=use_aliases),
            user_query=user_query,
            task_format_instruction=format_instr,
        )
        raw_answer = self.tg.llm.complete(synth_prompt, phase="query_synthesis", temperature=0.1, max_tokens=max_gen_tokens)

        # Deterministic Short-Alias -> Canonical 3-Tier Citation Expansion (0 LLM calls)
        answer = expand_citation_aliases(raw_answer, ctx.alias_map) if use_aliases else raw_answer

        # Deterministic Zero-Hallucination Citation Audit (0 LLM calls)
        audit = verify_citations(answer, ctx.valid_citation_ids)
        delta = self.tg.telemetry.delta_since(cursor)
        latency_ms = (time.perf_counter() - t0) * 1000.0

        return QueryResult(
            query=user_query,
            answer=answer,
            extracted_choice=extract_final_choice(answer),
            system_name="medlight_graphrag",
            retrieved_context=ctx,
            citation_audit=audit,
            query_prompt_tokens=int(delta["prompt_tokens"]),
            query_completion_tokens=int(delta["completion_tokens"]),
            query_llm_calls=int(delta["llm_calls"]),
            latency_ms=round(latency_ms, 2),
            metadata={
                "language": resolved_lang,
                "english_bridge_query": ctx.dual_keywords.english_query,
            },
        )
