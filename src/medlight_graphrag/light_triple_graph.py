"""
Light-TripleGraph: Best-of-Both-Worlds Medical Knowledge Graph Engine.

Combines:
- MedGraphRAG: 3-Tier Provenance (Tier-1 User/Case <-> Tier-2 Textbooks <-> Tier-3 Live UMLS)
               + Hierarchical Clinical Tag Super-Nodes (Meta-MedGraph taxonomy)
- LightRAG:    Key-Value (K, V) Entity/Relation Profiling
               + CUI-Anchored Deterministic Deduplication
               + Incremental Graph Union (G_user U ΔG_user) without rebuilding Static RepoGraph
"""

from __future__ import annotations

import hashlib
import json
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Literal

import networkx as nx
import numpy as np

from medlight_graphrag.chunking import ClinicalSemanticChunker
from medlight_graphrag.embeddings import BaseEmbedder
from medlight_graphrag.hybrid_index import HybridVectorIndex
from medlight_graphrag.language import (
    LanguageMode,
    lookup_indonesian_english_bridge,
    resolve_language,
)
from medlight_graphrag.llm_client import BaseLLMClient, parse_json_robust
from medlight_graphrag.prompt_loader import PromptRegistry
from medlight_graphrag.schemas import (
    ClinicalChunk,
    ClinicalEntity,
    ClinicalRelation,
    UMLSConcept,
)
from medlight_graphrag.telemetry import TokenTelemetryMiddleware
from medlight_graphrag.umls_client import UMLSClient


def _slugify(text: str) -> str:
    clean = re.sub(r"[^a-z0-9]+", "_", text.strip().lower()).strip("_")
    return clean or hashlib.md5(text.encode("utf-8")).hexdigest()[:8]


# Backward-compatible alias so baselines importing InMemoryVectorIndex also get Hybrid BM25+Dense RRF!
InMemoryVectorIndex = HybridVectorIndex


class LightTripleGraph:
    """
    Triple-Tier Key-Value Clinical Graph supporting:
    - Static Clinical RepoGraph (Tier-2 Textbooks + Tier-3 UMLS Concepts & Relations)
    - Incremental Tier-1 User/Case Graph Updates (G_user U ΔG_user)
    - Hierarchical Clinical Tag Super-Nodes (MedGraphRAG Meta-MedGraph organization)
    - Dual Vector Indices: Entity Keys (K_v), Relation Keys (K_e), Clinical Tags, Tier-2 Chunks
    """

    def __init__(
        self,
        llm: BaseLLMClient,
        embedder: BaseEmbedder,
        umls_client: UMLSClient | None = None,
        prompts: PromptRegistry | None = None,
        telemetry: TokenTelemetryMiddleware | None = None,
        enable_tier2_textbooks: bool = True,
        enable_tier3_umls: bool = True,
        enable_cui_dedup: bool = True,
        enable_tag_hierarchy: bool = True,
        high_conf_threshold: float = 0.85,
        ambiguous_lower_threshold: float = 0.65,
        language: LanguageMode = "en",
    ) -> None:
        self.llm = llm
        self.embedder = embedder
        self.umls = umls_client
        self.prompts = prompts or PromptRegistry()
        self.telemetry = telemetry or TokenTelemetryMiddleware()
        self.chunker = ClinicalSemanticChunker(embedder=embedder)

        self.enable_tier2_textbooks = enable_tier2_textbooks
        self.enable_tier3_umls = enable_tier3_umls
        self.enable_cui_dedup = enable_cui_dedup
        self.enable_tag_hierarchy = enable_tag_hierarchy
        self.high_conf_threshold = high_conf_threshold
        self.ambiguous_lower_threshold = ambiguous_lower_threshold
        self.language: LanguageMode = language

        # Unified Triple-Tier Directed Multigraph in HPC RAM
        self.graph = nx.DiGraph()

        # Stores
        self.chunks: dict[str, ClinicalChunk] = {}
        self.entities: dict[str, ClinicalEntity] = {}
        self.relations: dict[str, ClinicalRelation] = {}
        self.umls_concepts: dict[str, UMLSConcept] = {}

        # Fast deterministic deduplication maps
        self._norm_name_to_eid: dict[str, str] = {}
        self._cui_to_eid: dict[str, str] = {}

        # Dual-Level + Hierarchical + Tier-1 Chunk (LightRAG Mix Mode) Vector Indices
        dim = embedder.dimension
        self.entity_index = InMemoryVectorIndex(dim, language=self.language)
        self.relation_index = InMemoryVectorIndex(dim, language=self.language)
        self.tier1_index = InMemoryVectorIndex(dim, language=self.language)
        self.tier2_index = InMemoryVectorIndex(dim, language=self.language)
        self.tag_index = InMemoryVectorIndex(dim, language=self.language)

        # Track Static RepoGraph version to prove incremental updates NEVER touch RepoGraph
        self.repo_graph_build_count: int = 0
        self.ingested_doc_ids: set[str] = set()

        self._init_clinical_tag_supernodes()

    def _init_clinical_tag_supernodes(self) -> None:
        """Initialize MedGraphRAG's 9 hierarchical Clinical Tag Super-Nodes in the graph."""
        tags = self.prompts.clinical_tags
        if not tags:
            return
        tag_texts = [t.replace("_", " ") for t in tags]
        vecs = self.embedder.encode_documents(tag_texts, phase="indexing_embed")
        for tag, vec in zip(tags, vecs):
            node_id = f"TAG:{tag}"
            self.graph.add_node(node_id, kind="clinical_tag", tag=tag, tier=0)
            self.tag_index.upsert(tag, vec, text=tag.replace("_", " "))

    # ------------------------------------------------------------------
    # Static Clinical RepoGraph (Tier-2 Textbooks & Tier-3 UMLS)
    # ------------------------------------------------------------------
    def ingest_tier2_textbooks(self, documents: list[dict[str, str]]) -> int:
        """
        Populate Static Tier-2 Medical Literature / Textbook RepoGraph (e.g., MedC-K / StatPearls).
        Uses 0 LLM calls during Tier-2 indexing (semantic chunking + Hybrid Dense+BM25 indexing).
        """
        if not self.enable_tier2_textbooks:
            return 0

        added = 0
        new_chunks: list[ClinicalChunk] = []
        for doc in documents:
            doc_id = doc["doc_id"]
            if doc_id in self.ingested_doc_ids:
                continue
            chunks = self.chunker.chunk_document(text=doc["text"], source_doc=doc_id, tier=2)
            new_chunks.extend(chunks)
            self.ingested_doc_ids.add(doc_id)

        if not new_chunks:
            return 0

        vecs = self.embedder.encode_documents([c.text for c in new_chunks], phase="indexing_embed")
        for chunk, vec in zip(new_chunks, vecs):
            self.chunks[chunk.chunk_id] = chunk
            self.graph.add_node(
                chunk.chunk_id,
                kind="tier2_chunk",
                tier=2,
                source_doc=chunk.source_doc,
                section=chunk.section_header,
            )
            self.tier2_index.upsert(chunk.chunk_id, vec, text=f"{chunk.source_doc} {chunk.section_header} {chunk.text}")
            added += 1

        self.repo_graph_build_count += 1
        return added

    def save_tier2_cache(self, cache_dir: str | Path) -> None:
        """Persist 100% Full Tier-2 Medical Textbook RepoGraph (chunks + Dense+BM25 index) to disk."""
        out = Path(cache_dir)
        out.mkdir(parents=True, exist_ok=True)
        tier2_chunks = [c.model_dump() for c in self.chunks.values() if c.tier == 2]
        with (out / "tier2_chunks.jsonl").open("w", encoding="utf-8") as f:
            for item in tier2_chunks:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")
        self.tier2_index.save(out, prefix="tier2")

    def load_tier2_cache(self, cache_dir: str | Path) -> int:
        """Load pre-built 100% Full Tier-2 Textbook RepoGraph from disk in <1 second (0 GPU compute!)."""
        if not self.enable_tier2_textbooks:
            return 0
        src = Path(cache_dir)
        chunks_file = src / "tier2_chunks.jsonl"
        if not chunks_file.exists() or not (src / "tier2_vectors.npy").exists():
            return 0

        loaded = 0
        with chunks_file.open("r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                chunk = ClinicalChunk(**json.loads(line))
                self.chunks[chunk.chunk_id] = chunk
                self.ingested_doc_ids.add(chunk.source_doc)
                self.graph.add_node(
                    chunk.chunk_id,
                    kind="tier2_chunk",
                    tier=2,
                    source_doc=chunk.source_doc,
                    section=chunk.section_header,
                )
                loaded += 1

        self.tier2_index = HybridVectorIndex.load(src, prefix="tier2")
        self.repo_graph_build_count += 1
        return loaded

    def _upsert_tier3_umls_node(self, concept: UMLSConcept) -> str:
        """Register a grounded Tier-3 UMLS Concept node + its authoritative UMLS relations."""
        cui_node = f"UMLS:{concept.cui}"
        if concept.cui not in self.umls_concepts:
            self.umls_concepts[concept.cui] = concept
            self.graph.add_node(
                cui_node,
                kind="umls_concept",
                tier=3,
                cui=concept.cui,
                preferred_name=concept.preferred_name,
                semantic_types=concept.semantic_types,
            )
        return cui_node

    # ------------------------------------------------------------------
    # Incremental Tier-1 User / Clinical Graph Ingestion (G_user U ΔG_user)
    # ------------------------------------------------------------------
    def _resolve_and_deduplicate_entity(
        self,
        name: str,
        entity_type: str,
        key: str,
        value: str,
        clinical_tag: str,
        chunk_id: str,
        tier: Literal[1, 2, 3],
        english_name: str | None = None,
    ) -> ClinicalEntity:
        """
        CUI-Anchored Deterministic Deduplication + Triple-Tier Linking:
        1. Exact normalized name match (0 LLM calls).
        2. Live UMLS UTS API + SQLite cache lookup (with cross-lingual English bridge for Indonesian terms)
           -> CUI match merges synonyms ("Hipertensi" == "Tekanan Darah Tinggi" == "Hypertensive Disease")
           with 0 LLM calls!
        3. Dense vector similarity match:
           - sim >= 0.85 -> deterministic merge (0 LLM calls).
           - 0.65 <= sim < 0.85 -> P2_TRIPLE_LINK LLM fallback disambiguation.
        4. Triple-link entity to top matching Tier-2 textbook chunks & Tier-3 UMLS node.
        """
        norm_name = " ".join(name.strip().lower().split())
        bridge_en = (english_name or "").strip() or lookup_indonesian_english_bridge(name) or ""
        norm_en = " ".join(bridge_en.lower().split()) if bridge_en else ""

        # Step A: Resolve Tier-3 UMLS concept (try English UMLS bridge first if cross-lingual, then native term)
        umls_concept: UMLSConcept | None = None
        if self.enable_tier3_umls and self.umls is not None:
            if bridge_en:
                umls_concept = self.umls.lookup_term(bridge_en)
            if umls_concept is None:
                umls_concept = self.umls.lookup_term(name)
            if umls_concept is not None and norm_name and norm_name != self.umls._normalize_term(umls_concept.preferred_name):
                self.umls.register_term_alias(name, umls_concept)

        # Step B: Deterministic deduplication by CUI or normalized name (native or English bridge)
        matched_eid: str | None = None
        if self.enable_cui_dedup:
            if umls_concept and umls_concept.cui in self._cui_to_eid:
                matched_eid = self._cui_to_eid[umls_concept.cui]
            elif norm_name in self._norm_name_to_eid:
                matched_eid = self._norm_name_to_eid[norm_name]
            elif norm_en and norm_en in self._norm_name_to_eid:
                matched_eid = self._norm_name_to_eid[norm_en]

        # Step C: Vector similarity dedup + P2 ambiguous fallback
        embed_profile = f"{bridge_en}; {key}: {value}" if (bridge_en and bridge_en.lower() not in key.lower()) else f"{key}: {value}"
        entity_vec = self.embedder.encode_documents([embed_profile], phase="indexing_embed")[0]
        if matched_eid is None and self.enable_cui_dedup and len(self.entity_index) > 0:
            neighbors = self.entity_index.search(entity_vec, top_k=3)
            if neighbors:
                best_eid, best_sim = neighbors[0]
                if best_sim >= self.high_conf_threshold:
                    matched_eid = best_eid
                elif best_sim >= self.ambiguous_lower_threshold:
                    # Ambiguous zone -> call P2_TRIPLE_LINK fallback
                    cands = [
                        {
                            "id": cid,
                            "name": self.entities[cid].name,
                            "type": self.entities[cid].entity_type,
                            "value": self.entities[cid].value,
                        }
                        for cid, sim in neighbors
                        if sim >= self.ambiguous_lower_threshold and cid in self.entities
                    ]
                    if cands:
                        p2_prompt = self.prompts.render(
                            "P2_TRIPLE_LINK",
                            entity_name=name,
                            entity_type=entity_type,
                            entity_value=value,
                            candidates_json=json.dumps(cands, ensure_ascii=False),
                        )
                        raw_p2 = self.llm.complete(p2_prompt, phase="indexing_link", json_mode=True, max_tokens=128)
                        parsed_p2 = parse_json_robust(raw_p2)
                        cand_id = str(parsed_p2.get("matched_id", "NONE"))
                        if cand_id in self.entities and parsed_p2.get("relation_type") == "EXACT_MATCH":
                            matched_eid = cand_id

        # Step D: Merge into existing entity (Incremental Union) or create new entity
        if matched_eid is not None and matched_eid in self.entities:
            ent = self.entities[matched_eid]
            if chunk_id not in ent.source_chunk_ids:
                ent.source_chunk_ids.append(chunk_id)
            if name != ent.name and name not in ent.aliases:
                ent.aliases.append(name)
            if bridge_en and bridge_en != ent.name and bridge_en not in ent.aliases:
                ent.aliases.append(bridge_en)
            if value and value not in ent.value:
                ent.value = f"{ent.value} | {value}"[:800]
            if umls_concept and not ent.cui:
                ent.cui = umls_concept.cui
                self._cui_to_eid[umls_concept.cui] = ent.entity_id
            self._norm_name_to_eid[norm_name] = ent.entity_id
            if norm_en:
                self._norm_name_to_eid[norm_en] = ent.entity_id
            # Refresh hybrid Dense+BM25 profile
            ent_text = f"{ent.key} {' '.join(ent.aliases)}: {ent.value}"
            new_vec = self.embedder.encode_documents([ent_text], phase="indexing_embed")[0]
            self.entity_index.upsert(ent.entity_id, new_vec, text=ent_text)
        else:
            canonical_name = umls_concept.preferred_name if (umls_concept and self.enable_cui_dedup) else name
            eid = f"E:{umls_concept.cui}" if (umls_concept and self.enable_cui_dedup) else f"E:{_slugify(name)}_{len(self.entities)+1}"
            init_aliases = []
            if name != canonical_name:
                init_aliases.append(name)
            if bridge_en and bridge_en != canonical_name and bridge_en not in init_aliases:
                init_aliases.append(bridge_en)
            ent = ClinicalEntity(
                entity_id=eid,
                name=canonical_name,
                entity_type=entity_type,
                key=f"{canonical_name}; {key}" if canonical_name.lower() not in key.lower() else key,
                value=value,
                clinical_tag=clinical_tag,
                tier=tier,
                cui=umls_concept.cui if umls_concept else None,
                source_chunk_ids=[chunk_id],
                aliases=init_aliases,
            )
            self.entities[eid] = ent
            self._norm_name_to_eid[norm_name] = eid
            self._norm_name_to_eid[" ".join(canonical_name.lower().split())] = eid
            if norm_en:
                self._norm_name_to_eid[norm_en] = eid
            if umls_concept:
                self._cui_to_eid[umls_concept.cui] = eid
            self.graph.add_node(
                eid,
                kind="entity",
                tier=tier,
                name=ent.name,
                entity_type=ent.entity_type,
                cui=ent.cui,
                clinical_tag=ent.clinical_tag,
            )
            self.entity_index.upsert(eid, entity_vec, text=f"{ent.key} {' '.join(ent.aliases)}: {ent.value}")

        # Link Entity <-> Chunk (Tier-1 Provenance)
        self.graph.add_edge(ent.entity_id, chunk_id, relation="MENTIONED_IN", weight=1.0)
        self.graph.add_edge(chunk_id, ent.entity_id, relation="CONTAINS_ENTITY", weight=1.0)

        # Link Entity <-> Clinical Tag Super-Node (MedGraphRAG Tag Hierarchy)
        if self.enable_tag_hierarchy:
            tag_node = f"TAG:{clinical_tag}"
            if tag_node in self.graph:
                self.graph.add_edge(tag_node, ent.entity_id, relation="HAS_ENTITY", weight=1.0)
                self.graph.add_edge(ent.entity_id, tag_node, relation="TAGGED_AS", weight=1.0)

        # Link Entity <-> Tier-3 UMLS Concept
        if umls_concept is not None and self.enable_tier3_umls:
            cui_node = self._upsert_tier3_umls_node(umls_concept)
            self.graph.add_edge(ent.entity_id, cui_node, relation="GROUNDED_TO_UMLS", weight=1.0)
            self.graph.add_edge(cui_node, ent.entity_id, relation="UMLS_INSTANCE", weight=1.0)

        # Link Entity <-> Tier-2 Textbook Chunks (Triple-Tier Bridge, 0 LLM calls)
        if self.enable_tier2_textbooks and len(self.tier2_index) > 0:
            t2_matches = self.tier2_index.search(entity_vec, top_k=2)
            for t2_cid, sim in t2_matches:
                if sim >= 0.35:
                    if t2_cid not in ent.linked_tier2_ids:
                        ent.linked_tier2_ids.append(t2_cid)
                    self.graph.add_edge(ent.entity_id, t2_cid, relation="SUPPORTED_BY_TEXTBOOK", weight=float(sim))
                    self.graph.add_edge(t2_cid, ent.entity_id, relation="TEXTBOOK_MENTIONS", weight=float(sim))

        return ent

    def ingest_tier1_documents(
        self,
        documents: list[dict[str, str]],
        max_workers: int = 8,
        language: LanguageMode | None = None,
    ) -> dict[str, int]:
        """
        Incrementally ingest Tier-1 user/clinical documents (G_user U ΔG_user).
        Does NOT rebuild or modify Static Clinical RepoGraph (Tier-2/Tier-3).
        Uses parallel LLM extraction (vLLM continuous batching) + dense Tier-1 chunk indexing (LightRAG Mix Mode).
        """
        chunks_added = 0
        entities_touched = 0
        relations_added = 0

        pending_chunks: list[ClinicalChunk] = []
        new_doc_ids: list[str] = []
        for doc in documents:
            doc_id = doc["doc_id"]
            if doc_id in self.ingested_doc_ids:
                continue
            chunks = self.chunker.chunk_document(text=doc["text"], source_doc=doc_id, tier=1)
            pending_chunks.extend(chunks)
            new_doc_ids.append(doc_id)

        if not pending_chunks:
            return {
                "chunks_added": 0,
                "entities_touched": 0,
                "unique_entities": len(self.entities),
                "relations_added": 0,
                "total_relations": len(self.relations),
                "umls_nodes": len(self.umls_concepts),
            }

        # 1. Batch-embed all Tier-1 source chunks once on GPU (0 LLM tokens!)
        chunk_vecs = self.embedder.encode_documents([c.text for c in pending_chunks], phase="indexing_embed")
        for chunk, vec in zip(pending_chunks, chunk_vecs):
            self.chunks[chunk.chunk_id] = chunk
            self.graph.add_node(
                chunk.chunk_id,
                kind="tier1_chunk",
                tier=1,
                source_doc=chunk.source_doc,
                section=chunk.section_header,
            )
            self.tier1_index.upsert(chunk.chunk_id, vec, text=f"{chunk.source_doc} {chunk.section_header} {chunk.text}")
            chunks_added += 1

        # 2. Parallel P1_CLINICAL_EXTRACT (or P1_CLINICAL_EXTRACT_ID for Indonesian) across chunks
        lang_mode: LanguageMode = language if language is not None else self.language

        def _extract_chunk(chunk: ClinicalChunk) -> dict[str, Any]:
            resolved_lang = resolve_language(lang_mode, chunk.text)
            prompt_id = "P1_CLINICAL_EXTRACT_ID" if resolved_lang == "id" else "P1_CLINICAL_EXTRACT"
            prompt = self.prompts.render(
                prompt_id,
                chunk_id=chunk.chunk_id,
                tier=1,
                source_doc=chunk.source_doc,
                text_chunk=chunk.text,
            )
            raw = self.llm.complete(prompt, phase="indexing_extract", json_mode=True, max_tokens=1024)
            return parse_json_robust(raw)

        if max_workers > 1 and len(pending_chunks) > 1:
            with ThreadPoolExecutor(max_workers=min(max_workers, len(pending_chunks))) as pool:
                extracted_results = list(pool.map(_extract_chunk, pending_chunks))
        else:
            extracted_results = [_extract_chunk(c) for c in pending_chunks]

        # 3. Deterministically merge entities/relations into Light-TripleGraph (thread-safe sequential merge)
        for chunk, parsed in zip(pending_chunks, extracted_results):
            chunk_tags = parsed.get("chunk_clinical_tags", [])
            if isinstance(chunk_tags, list):
                chunk.clinical_tags = [str(t) for t in chunk_tags]
                if self.enable_tag_hierarchy:
                    for ct in chunk.clinical_tags:
                        tag_node = f"TAG:{ct}"
                        if tag_node in self.graph:
                            self.graph.add_edge(tag_node, chunk.chunk_id, relation="HAS_META_CHUNK", weight=1.0)

            local_name_map: dict[str, ClinicalEntity] = {}
            for raw_ent in parsed.get("entities", []):
                if not isinstance(raw_ent, dict) or not raw_ent.get("name"):
                    continue
                ent = self._resolve_and_deduplicate_entity(
                    name=str(raw_ent["name"]),
                    entity_type=str(raw_ent.get("type", "Disease_or_Syndrome")),
                    key=str(raw_ent.get("key", raw_ent["name"])),
                    value=str(raw_ent.get("value", "")),
                    clinical_tag=str(raw_ent.get("clinical_tag", "Pathophysiology_and_Etiology")),
                    chunk_id=chunk.chunk_id,
                    tier=1,
                    english_name=str(raw_ent.get("english_name", "")).strip() or None,
                )
                local_name_map[str(raw_ent["name"]).strip().lower()] = ent
                entities_touched += 1

            for raw_rel in parsed.get("relationships", []):
                if not isinstance(raw_rel, dict):
                    continue
                src_name = str(raw_rel.get("source", "")).strip().lower()
                tgt_name = str(raw_rel.get("target", "")).strip().lower()
                src_ent = local_name_map.get(src_name) or self.entities.get(self._norm_name_to_eid.get(src_name, ""))
                tgt_ent = local_name_map.get(tgt_name) or self.entities.get(self._norm_name_to_eid.get(tgt_name, ""))
                if not src_ent or not tgt_ent or src_ent.entity_id == tgt_ent.entity_id:
                    continue

                rel_label = str(raw_rel.get("relation_label", "related_to"))
                rel_key = str(raw_rel.get("key", f"{src_ent.name} {rel_label} {tgt_ent.name}"))
                rel_val = str(raw_rel.get("value", ""))
                rel_tag = str(raw_rel.get("clinical_tag", "Pathophysiology_and_Etiology"))
                weight = float(raw_rel.get("weight", 5.0))

                rid = f"R:{src_ent.entity_id}->{tgt_ent.entity_id}:{_slugify(rel_label)}"
                if rid in self.relations:
                    rel = self.relations[rid]
                    if chunk.chunk_id not in rel.source_chunk_ids:
                        rel.source_chunk_ids.append(chunk.chunk_id)
                    rel.weight = max(rel.weight, weight)
                    if rel_val and rel_val not in rel.value:
                        rel.value = f"{rel.value} | {rel_val}"[:600]
                else:
                    rel = ClinicalRelation(
                        relation_id=rid,
                        source_id=src_ent.entity_id,
                        target_id=tgt_ent.entity_id,
                        relation_label=rel_label,
                        key=rel_key,
                        value=rel_val,
                        clinical_tag=rel_tag,
                        weight=weight,
                        tier=1,
                        source_chunk_ids=[chunk.chunk_id],
                    )
                    self.relations[rid] = rel
                    relations_added += 1

                self.graph.add_edge(
                    src_ent.entity_id,
                    tgt_ent.entity_id,
                    relation=rel_label,
                    relation_id=rid,
                    weight=rel.weight / 10.0,
                    clinical_tag=rel_tag,
                )
                rel_text = f"{rel.key} ({src_ent.name} {rel_label} {tgt_ent.name}): {rel.value}"
                rel_vec = self.embedder.encode_documents([rel_text], phase="indexing_embed")[0]
                self.relation_index.upsert(rid, rel_vec, text=rel_text)

        for doc_id in new_doc_ids:
            self.ingested_doc_ids.add(doc_id)

        return {
            "chunks_added": chunks_added,
            "entities_touched": entities_touched,
            "unique_entities": len(self.entities),
            "relations_added": relations_added,
            "total_relations": len(self.relations),
            "umls_nodes": len(self.umls_concepts),
        }

    def save_snapshot(self, directory: str | Path, include_tier2: bool = False) -> None:
        """
        Persist complete Tier-1 graph + indices + UMLS nodes to disk so multiple retrieval
        methods and all 7 ablations evaluate on the EXACT same constructed graph in <1s!
        """
        out = Path(directory)
        out.mkdir(parents=True, exist_ok=True)
        tier1_chunks = {k: v.model_dump() for k, v in self.chunks.items() if (include_tier2 or v.tier != 2)}
        edges = [
            {"u": u, "v": v, "attrs": dict(data)}
            for u, v, data in self.graph.edges(data=True)
            if include_tier2 or (self.graph.nodes[u].get("tier") != 2 and self.graph.nodes[v].get("tier") != 2)
        ]
        state = {
            "chunks": tier1_chunks,
            "entities": {k: v.model_dump() for k, v in self.entities.items()},
            "relations": {k: v.model_dump() for k, v in self.relations.items()},
            "umls_concepts": {k: v.model_dump() for k, v in self.umls_concepts.items()},
            "norm_name_to_eid": self._norm_name_to_eid,
            "cui_to_eid": self._cui_to_eid,
            "ingested_doc_ids": sorted(self.ingested_doc_ids),
            "repo_graph_build_count": self.repo_graph_build_count,
            "edges": edges,
        }
        (out / "light_triple_graph.json").write_text(json.dumps(state, ensure_ascii=False), encoding="utf-8")
        self.entity_index.save(out, prefix="entity")
        self.relation_index.save(out, prefix="relation")
        self.tier1_index.save(out, prefix="tier1")
        if include_tier2:
            self.tier2_index.save(out, prefix="tier2")

    def load_snapshot(self, directory: str | Path, load_tier2: bool = False) -> bool:
        """Restore Tier-1 graph + UMLS nodes + Hybrid indices from disk snapshot in <1s."""
        src = Path(directory)
        state_file = src / "light_triple_graph.json"
        if not state_file.exists():
            return False

        state = json.loads(state_file.read_text(encoding="utf-8"))
        for cid, cdata in state.get("chunks", {}).items():
            chunk = ClinicalChunk(**cdata)
            if chunk.tier == 2 and not load_tier2:
                continue
            self.chunks[cid] = chunk
            self.graph.add_node(
                cid,
                kind="tier1_chunk" if chunk.tier == 1 else "tier2_chunk",
                tier=chunk.tier,
                source_doc=chunk.source_doc,
                section=chunk.section_header,
            )

        for cui, udata in state.get("umls_concepts", {}).items():
            uc = UMLSConcept(**udata)
            self._upsert_tier3_umls_node(uc)

        for eid, edata in state.get("entities", {}).items():
            ent = ClinicalEntity(**edata)
            self.entities[eid] = ent
            self.graph.add_node(
                eid,
                kind="entity",
                tier=ent.tier,
                name=ent.name,
                entity_type=ent.entity_type,
                cui=ent.cui,
                clinical_tag=ent.clinical_tag,
            )

        for rid, rdata in state.get("relations", {}).items():
            self.relations[rid] = ClinicalRelation(**rdata)

        self._norm_name_to_eid.update(state.get("norm_name_to_eid", {}))
        self._cui_to_eid.update(state.get("cui_to_eid", {}))
        self.ingested_doc_ids.update(state.get("ingested_doc_ids", []))

        for edge in state.get("edges", []):
            self.graph.add_edge(edge["u"], edge["v"], **edge.get("attrs", {}))

        if (src / "entity_vectors.npy").exists():
            self.entity_index = HybridVectorIndex.load(src, prefix="entity")
        if (src / "relation_vectors.npy").exists():
            self.relation_index = HybridVectorIndex.load(src, prefix="relation")
        if (src / "tier1_vectors.npy").exists():
            self.tier1_index = HybridVectorIndex.load(src, prefix="tier1")
        if load_tier2 and (src / "tier2_vectors.npy").exists():
            self.tier2_index = HybridVectorIndex.load(src, prefix="tier2")
            self.repo_graph_build_count = max(1, int(state.get("repo_graph_build_count", 1)))

        return True
