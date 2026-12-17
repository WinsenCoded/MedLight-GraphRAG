"""Unit tests for MedLight-GraphRAG v1.5.0 upgrades:
1. Short-Alias Citation Mapping ([E1], [E1, E2]) -> Canonical [T1/T2/T3:ID] + strict hallucination check.
2. Adaptive Neural Relevance Gating (CRAG-style distractor pruning).
3. Task-Adaptive Long-Form Synthesis (P4_LONGFORM_SYNTH) in strictly 2 LLM calls.
4. Query-Time UMLS Multi-Hop Bridge boosting Tier-2 chunks matching UMLS relation targets.
"""

from __future__ import annotations

import json
from pathlib import Path

from medlight_graphrag.embeddings import BaseReranker, DeterministicHashEmbedder
from medlight_graphrag.light_triple_graph import LightTripleGraph
from medlight_graphrag.light_u_retrieval import (
    LightURetrieval,
    expand_citation_aliases,
    verify_citations,
)
from medlight_graphrag.schemas import UMLSConcept
from medlight_graphrag.telemetry import TokenTelemetryMiddleware
from medlight_graphrag.umls_client import UMLSClient


class MockNeuralReranker(BaseReranker):
    """Returns high logit (+3.0 -> sig=0.95) for relevant cardiology text, low logit (-4.0 -> sig=0.018) for distractors."""

    def score_pairs(self, query: str, passages: list[str], phase: str = "rerank") -> list[float]:
        scores: list[float] = []
        for p in passages:
            low = p.lower()
            if "clopidogrel" in low or "myocardial infarction" in low or "aspirin" in low:
                scores.append(3.0)
            else:
                scores.append(-4.0)
        return scores


class MockV15LLM:
    model_id = "mock-v15-llm"

    def __init__(self, telemetry: TokenTelemetryMiddleware) -> None:
        self.telemetry = telemetry
        self.last_prompt: str = ""
        self.last_max_tokens: int = 0

    def complete(self, prompt: str, phase: str, **kwargs) -> str:
        self.last_prompt = prompt
        self.last_max_tokens = int(kwargs.get("max_tokens", 0))
        if phase == "query_keywords":
            out = json.dumps(
                {
                    "low_level_keywords": ["myocardial infarction", "clopidogrel"],
                    "high_level_keywords": ["dual antiplatelet therapy"],
                    "clinical_tags": ["Pharmacotherapy_and_Dosage"],
                }
            )
            self.telemetry.record_llm_call(phase, self.model_id, 90, 35, 3.0)
            return out
        # Emit short aliases [E1] and [E1, E2] just like Qwen3-32B-AWQ will in v1.5.0
        out = (
            "Patients with acute MI after PCI require dual antiplatelet therapy with aspirin and clopidogrel [E1, E2]. "
            "Final Answer: C"
        )
        self.telemetry.record_llm_call(phase, self.model_id, 250, 40, 6.0)
        return out

    async def acomplete(self, prompt: str, phase: str, **kwargs) -> str:
        return self.complete(prompt, phase=phase, **kwargs)


def test_short_alias_expansion_and_hallucination_guard() -> None:
    alias_map = {
        "E1": "T2:T2_fa4b7afd_c0001",
        "E2": "T3:C0027051",
    }
    raw = "Clopidogrel is indicated after PCI [E1, E2] and confirmed by [E1]."
    expanded = expand_citation_aliases(raw, alias_map)
    assert "[T2:T2_fa4b7afd_c0001][T3:C0027051]" in expanded
    assert expanded.count("[T2:T2_fa4b7afd_c0001]") == 2

    audit_clean = verify_citations(expanded, set(alias_map.values()))
    assert audit_clean.citation_precision == 1.0
    assert audit_clean.tiers_covered == [2, 3]
    assert audit_clean.hallucinated_cited_ids == []

    # Fabricated out-of-range alias [E99] MUST be caught as hallucinated!
    raw_bad = "Valid claim [E1] and fabricated claim [E99]."
    expanded_bad = expand_citation_aliases(raw_bad, alias_map)
    audit_bad = verify_citations(expanded_bad, set(alias_map.values()))
    assert audit_bad.hallucinated_cited_ids == ["E99"]
    assert audit_bad.citation_precision == 0.5


def test_adaptive_relevance_gating_prunes_distractors_and_expands_aliases(tmp_path: Path) -> None:
    telemetry = TokenTelemetryMiddleware(run_name="test_v15_gating")
    embedder = DeterministicHashEmbedder(dimension=128, telemetry=telemetry)
    reranker = MockNeuralReranker()
    llm = MockV15LLM(telemetry=telemetry)

    umls = UMLSClient(cache_db_path=tmp_path / "umls.sqlite", offline_mode=True, telemetry=telemetry)
    umls.seed_local_concept(
        UMLSConcept(
            cui="C0027051",
            preferred_name="Myocardial Infarction",
            semantic_types=["Disease or Syndrome"],
            definition="Necrosis of myocardium due to coronary artery occlusion.",
            relations=[{"relation": "may_be_treated_by", "target": "Clopidogrel"}],
        )
    )

    tg = LightTripleGraph(llm=llm, embedder=embedder, umls_client=umls, telemetry=telemetry)
    tg.ingest_tier2_textbooks(
        [
            {
                "doc_id": "FirstAid_Cardio",
                "text": "Management\nPost-PCI myocardial infarction requires aspirin plus clopidogrel DAPT.",
            },
            {
                "doc_id": "Distractor_Derm_1",
                "text": "Dermatology\nTopical hydrocortisone cream is applied for mild contact dermatitis.",
            },
            {
                "doc_id": "Distractor_Ortho_2",
                "text": "Orthopedics\nAnkle sprains are managed with rest, ice, compression, and elevation.",
            },
            {
                "doc_id": "Distractor_Ophth_3",
                "text": "Ophthalmology\nPresbyopia develops due to age-related loss of lens accommodation.",
            },
        ]
    )

    retriever = LightURetrieval(
        triple_graph=tg,
        reranker=reranker,
        enable_reranker=True,
        enable_relevance_gating=True,
        relevance_threshold=0.50,
        min_keep_evidence=2,
        token_budget=2000,
    )
    res = retriever.query("Post-PCI myocardial infarction therapy besides aspirin? C. Clopidogrel", task_type="mcq")

    assert res.query_llm_calls == 2
    assert res.retrieved_context is not None
    # All 3 low-relevance distractors (sigmoid=0.018 < 0.50) must be pruned!
    all_packed = res.retrieved_context.high_level_items + res.retrieved_context.low_level_items
    assert len(all_packed) == 2
    assert all("Dermatology" not in it.content and "Orthopedics" not in it.content for it in all_packed)
    # Short aliases [E1, E2] expanded to 100% valid canonical 3-tier citations!
    assert res.citation_audit is not None
    assert res.citation_audit.citation_precision == 1.0
    assert res.citation_audit.hallucinated_cited_ids == []
    assert llm.last_max_tokens == 600


def test_task_adaptive_longform_synthesis_uses_longform_prompt_in_two_calls(tmp_path: Path) -> None:
    telemetry = TokenTelemetryMiddleware(run_name="test_v15_longform")
    embedder = DeterministicHashEmbedder(dimension=128, telemetry=telemetry)
    reranker = MockNeuralReranker()
    llm = MockV15LLM(telemetry=telemetry)

    umls = UMLSClient(cache_db_path=tmp_path / "umls.sqlite", offline_mode=True, telemetry=telemetry)
    umls.seed_local_concept(
        UMLSConcept(
            cui="C0027051",
            preferred_name="Myocardial Infarction",
            semantic_types=["Disease or Syndrome"],
            definition="Necrosis of myocardium.",
        )
    )
    tg = LightTripleGraph(llm=llm, embedder=embedder, umls_client=umls, telemetry=telemetry)
    tg.ingest_tier2_textbooks([{"doc_id": "FirstAid", "text": "Management\nAspirin and clopidogrel for MI."}])

    retriever = LightURetrieval(triple_graph=tg, reranker=reranker, token_budget=2000)
    res = retriever.query("Explain the mechanism of dual antiplatelet therapy in MI.", task_type="long_form")

    assert res.query_llm_calls == 2
    assert "Direct Clinical Answer" in llm.last_prompt
    assert llm.last_max_tokens == 1400
    assert res.citation_audit is not None
    assert res.citation_audit.citation_precision == 1.0
