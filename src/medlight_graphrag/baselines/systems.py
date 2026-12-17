"""
Fair Apple-to-Apple Baseline Implementations:
1. NaiveDenseRAG: Standard flat vector RAG (MedCPT / Qwen3-Embedding).
2. VanillaLightRAGBaseline: Flat single-layer LightRAG (no Tier-2 textbooks, no Tier-3 UMLS, no CUI dedup).
3. MedGraphRAGBaseline: Triple-tier graph with MedGraphRAG's iterative Top-Down tag navigation
   & Bottom-Up multi-call response refinement (O(L+2) LLM calls per query).
"""

from __future__ import annotations

import time
from typing import Any

from medlight_graphrag.embeddings import BaseEmbedder
from medlight_graphrag.light_triple_graph import InMemoryVectorIndex, LightTripleGraph
from medlight_graphrag.light_u_retrieval import LightURetrieval, extract_final_choice, verify_citations
from medlight_graphrag.llm_client import BaseLLMClient
from medlight_graphrag.prompt_loader import PromptRegistry
from medlight_graphrag.schemas import QueryResult
from medlight_graphrag.telemetry import TokenTelemetryMiddleware, count_tokens


class NaiveDenseRAG:
    """Baseline 1: Flat fixed-size chunking + dense top-k vector retrieval."""

    def __init__(
        self,
        llm: BaseLLMClient,
        embedder: BaseEmbedder,
        telemetry: TokenTelemetryMiddleware | None = None,
        chunk_words: int = 250,
        top_k: int = 6,
    ) -> None:
        self.llm = llm
        self.embedder = embedder
        self.telemetry = telemetry or TokenTelemetryMiddleware()
        self.chunk_words = chunk_words
        self.top_k = top_k
        self.index = InMemoryVectorIndex(embedder.dimension)
        self.chunks: dict[str, str] = {}

    def ingest_documents(self, documents: list[dict[str, str]]) -> int:
        texts: list[str] = []
        ids: list[str] = []
        for doc in documents:
            words = doc["text"].split()
            for idx, start in enumerate(range(0, len(words), self.chunk_words)):
                cid = f"T1:{doc['doc_id']}_f{idx}"
                chunk_text = " ".join(words[start : start + self.chunk_words])
                self.chunks[cid] = chunk_text
                ids.append(cid)
                texts.append(chunk_text)
        if texts:
            vecs = self.embedder.encode_documents(texts, phase="indexing_embed")
            for cid, vec in zip(ids, vecs):
                self.index.upsert(cid, vec)
        return len(ids)

    def query(self, user_query: str, task_type: str = "mcq") -> QueryResult:
        t0 = time.perf_counter()
        cursor = self.telemetry.snapshot_index()
        q_vec = self.embedder.encode_queries([user_query], phase="query_embed")[0]
        hits = self.index.search(q_vec, top_k=self.top_k)
        valid_ids = {cid for cid, _ in hits}
        ctx = "\n".join(f"- [{cid}] {self.chunks[cid]}" for cid, _ in hits)

        task_instructions = {
            "mcq": "End with exactly `Final Answer: <LETTER>` (e.g., Final Answer: A).",
            "yes_no_maybe": "End with exactly `Final Answer: Yes`, `Final Answer: No`, or `Final Answer: Maybe`.",
            "fact_check": "End with `Final Answer: True`, `Final Answer: False`, `Final Answer: Mixture`, or `Final Answer: Unproven`.",
            "long_form": "Provide a clear, evidence-cited clinical explanation.",
        }
        fmt = task_instructions.get(task_type, task_instructions["long_form"])

        prompt = (
            "Answer the clinical question based ONLY on the passages below. "
            "Cite sources using the exact bracketed IDs (e.g., [T1:...]). "
            f"{fmt}\n\n"
            f"Passages:\n{ctx}\n\nQuestion: {user_query}"
        )
        ans = self.llm.complete(prompt, phase="query_synthesis", temperature=0.1, max_tokens=1024)
        delta = self.telemetry.delta_since(cursor)
        return QueryResult(
            query=user_query,
            answer=ans,
            extracted_choice=extract_final_choice(ans),
            system_name="naive_rag",
            citation_audit=verify_citations(ans, valid_ids),
            query_prompt_tokens=int(delta["prompt_tokens"]),
            query_completion_tokens=int(delta["completion_tokens"]),
            query_llm_calls=int(delta["llm_calls"]),
            latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
        )


class VanillaLightRAGBaseline:
    """
    Baseline 2: Domain-agnostic Vanilla LightRAG.
    Uses LightRAG dual-level retrieval on a flat Tier-1 graph WITHOUT Tier-2 textbooks,
    WITHOUT Tier-3 UMLS grounding, WITHOUT CUI deduplication, and WITHOUT clinical tag hierarchy.
    """

    def __init__(
        self,
        llm: BaseLLMClient,
        embedder: BaseEmbedder,
        prompts: PromptRegistry | None = None,
        telemetry: TokenTelemetryMiddleware | None = None,
        token_budget: int = 3000,
    ) -> None:
        self.tg = LightTripleGraph(
            llm=llm,
            embedder=embedder,
            umls_client=None,
            prompts=prompts,
            telemetry=telemetry,
            enable_tier2_textbooks=False,
            enable_tier3_umls=False,
            enable_cui_dedup=False,
            enable_tag_hierarchy=False,
        )
        self.retriever = LightURetrieval(
            triple_graph=self.tg,
            enable_reranker=False,
            retrieval_mode="hybrid",
            token_budget=token_budget,
        )

    def ingest_documents(self, documents: list[dict[str, str]]) -> dict[str, int]:
        return self.tg.ingest_tier1_documents(documents)

    def query(self, user_query: str, task_type: str = "mcq") -> QueryResult:
        res = self.retriever.query(user_query, task_type=task_type)
        res.system_name = "lightrag_vanilla"
        return res


class MedGraphRAGBaseline:
    """
    Baseline 3: Faithful reproduction of MedGraphRAG's multi-step iterative U-Retrieval
    on top of the 3-tier clinical graph:
      1. Top-Down LLM tag-summary selection (Call 1)
      2. Local initial clinical draft from bottom entities + UMLS definitions (Call 2)
      3. Bottom-Up iterative refinement with Tier-2 textbook evidence (Call 3)
      4. Final global Meta-MedGraph tag-summary refinement (Call 4)
    Demonstrates MedGraphRAG's strong clinical grounding alongside its O(L+2) LLM-call & token overhead.
    """

    def __init__(
        self,
        triple_graph: LightTripleGraph,
        token_budget: int = 6000,
    ) -> None:
        self.tg = triple_graph
        self.token_budget = token_budget

    def query(self, user_query: str, task_type: str = "mcq") -> QueryResult:
        t0 = time.perf_counter()
        cursor = self.tg.telemetry.snapshot_index()

        # Call 1: Top-Down LLM Tag Navigation
        tags_str = ", ".join(self.tg.prompts.clinical_tags)
        nav_prompt = (
            f"Select the top 2 clinical categories from [{tags_str}] most relevant to this query "
            f"and summarize what medical evidence is needed.\nQuery: {user_query}"
        )
        tag_nav = self.tg.llm.complete(nav_prompt, phase="query_topdown", temperature=0.0, max_tokens=200)

        # Retrieve local Tier-1 chunks + entities + Tier-3 + Tier-2 context using dense query
        q_vec = self.tg.embedder.encode_queries([f"{user_query} {tag_nav}"], phase="query_embed")[0]
        t1_hits = self.tg.tier1_index.search(q_vec, top_k=5) if len(self.tg.tier1_index) > 0 else []
        ent_hits = self.tg.entity_index.search(q_vec, top_k=10)
        t2_hits = self.tg.tier2_index.search(q_vec, top_k=5)

        valid_ids: set[str] = set()
        t1_t3_lines: list[str] = []
        for t1_cid, _ in t1_hits:
            if t1_cid in self.tg.chunks:
                k = f"T1:{t1_cid}"
                valid_ids.add(k)
                t1_t3_lines.append(f"- [{k}] {self.tg.chunks[t1_cid].text}")
        for eid, _ in ent_hits:
            ent = self.tg.entities[eid]
            cid = f"T1:{ent.source_chunk_ids[0]}" if ent.source_chunk_ids else f"T1:{eid}"
            valid_ids.add(cid)
            t1_t3_lines.append(f"- [{cid}] {ent.name}: {ent.value}")
            if ent.cui and ent.cui in self.tg.umls_concepts:
                uc = self.tg.umls_concepts[ent.cui]
                u_id = f"T3:{uc.cui}"
                valid_ids.add(u_id)
                t1_t3_lines.append(f"- [{u_id}] UMLS {uc.preferred_name}: {uc.definition}")

        t2_lines: list[str] = []
        for t2_cid, _ in t2_hits:
            if t2_cid in self.tg.chunks:
                k = f"T2:{t2_cid}"
                valid_ids.add(k)
                t2_lines.append(f"- [{k}] {self.tg.chunks[t2_cid].text[:600]}")

        task_instructions = {
            "mcq": "End with exactly `Final Answer: <LETTER>` (e.g., Final Answer: A).",
            "yes_no_maybe": "End with exactly `Final Answer: Yes`, `Final Answer: No`, or `Final Answer: Maybe`.",
            "fact_check": "End with `Final Answer: True`, `Final Answer: False`, `Final Answer: Mixture`, or `Final Answer: Unproven`.",
            "long_form": "Provide a clear, evidence-cited clinical explanation.",
        }
        fmt = task_instructions.get(task_type, task_instructions["long_form"])

        # Call 2: Initial Bottom-Level Response from Entities, Tier-1 Chunks & UMLS
        draft1_prompt = (
            "Generate an initial clinical answer using the primary evidence, entities & UMLS definitions below with exact [T1/T3] citations.\n\n"
            f"Evidence:\n" + "\n".join(t1_t3_lines) + f"\n\nQuestion: {user_query}"
        )
        draft1 = self.tg.llm.complete(draft1_prompt, phase="query_bottomup_l1", temperature=0.1, max_tokens=600)

        # Call 3: Bottom-Up Refinement with Tier-2 Medical Literature/Textbooks
        draft2_prompt = (
            "Refine and verify the initial clinical answer using the authoritative medical textbook evidence below. "
            "Preserve and add exact [T1/T2/T3] citations.\n\n"
            f"Initial Answer:\n{draft1}\n\nTextbook Evidence:\n" + "\n".join(t2_lines) + f"\n\nQuestion: {user_query}"
        )
        draft2 = self.tg.llm.complete(draft2_prompt, phase="query_bottomup_l2", temperature=0.1, max_tokens=800)

        # Call 4: Global Clinical Consistency & Final Formatting Refinement
        final_prompt = (
            "Perform a final clinical safety and global consistency refinement of the answer below. "
            "Ensure all claims are cited with exact [T1/T2/T3] IDs. "
            f"{fmt}\n\n"
            f"Global Clinical Focus:\n{tag_nav}\n\nRefined Draft:\n{draft2}\n\nQuestion: {user_query}"
        )
        final_answer = self.tg.llm.complete(final_prompt, phase="query_synthesis", temperature=0.1, max_tokens=1024)

        delta = self.tg.telemetry.delta_since(cursor)
        return QueryResult(
            query=user_query,
            answer=final_answer,
            extracted_choice=extract_final_choice(final_answer),
            system_name="medgraphrag_repro",
            citation_audit=verify_citations(final_answer, valid_ids),
            query_prompt_tokens=int(delta["prompt_tokens"]),
            query_completion_tokens=int(delta["completion_tokens"]),
            query_llm_calls=int(delta["llm_calls"]),
            latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
        )
