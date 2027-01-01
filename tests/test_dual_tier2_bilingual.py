"""Unit tests for Dual-Tier2 Bilingual Retrieval (Indonesian Tier-2 + Global 551K Tier-2) & P5_CLINICAL_JUDGE_ID."""

from __future__ import annotations

import json
from pathlib import Path

from medlight_graphrag.embeddings import DeterministicHashEmbedder
from medlight_graphrag.light_triple_graph import LightTripleGraph
from medlight_graphrag.light_u_retrieval import LightURetrieval
from medlight_graphrag.prompt_loader import PromptRegistry
from medlight_graphrag.schemas import UMLSConcept
from medlight_graphrag.telemetry import TokenTelemetryMiddleware
from medlight_graphrag.umls_client import UMLSClient


class _DualTier2MockLLM:
    model_id = "mock-qwen3-dual-t2"

    def __init__(self, telemetry: TokenTelemetryMiddleware) -> None:
        self.telemetry = telemetry

    def complete(
        self,
        prompt: str,
        phase: str = "query",
        json_mode: bool = False,
        max_tokens: int = 512,
        temperature: float = 0.0,
    ) -> str:
        if phase == "query_keywords":
            self.telemetry.record_llm_call(phase, self.model_id, 130, 70, 2.0)
            return json.dumps(
                {
                    "low_level_keywords": ["Dengue Hemorrhagic Fever", "Isotonic Crystalloid"],
                    "high_level_keywords": ["dengue warning signs fluid resuscitation"],
                    "native_keywords": ["DBD", "tanda bahaya", "kristaloid"],
                    "english_query": "What is the pathophysiology and fluid resuscitation protocol for severe dengue hemorrhagic fever?",
                    "clinical_tags": ["Pharmacotherapy_and_Dosage", "Symptoms_and_Signs"],
                },
                ensure_ascii=False,
            )

        self.telemetry.record_llm_call(phase, self.model_id, 380, 140, 4.0)
        return (
            "Berdasarkan PNPK Kemenkes RI [E1] dan buku teks kedokteran global [E2], "
            "DBD dengan tanda bahaya memerlukan resusitasi cairan kristaloid isotonik segera "
            "karena kebocoran plasma vaskular [E3]."
        )


def test_dual_tier2_bilingual_combines_local_id_and_global_en_in_two_calls(tmp_path: Path) -> None:
    telemetry = TokenTelemetryMiddleware(run_name="test_dual_t2")
    llm = _DualTier2MockLLM(telemetry=telemetry)
    emb_id = DeterministicHashEmbedder(dimension=64, telemetry=telemetry)
    emb_en = DeterministicHashEmbedder(dimension=96, telemetry=telemetry)  # Different dim from ID index (e.g. 1024 vs 1536)!

    umls = UMLSClient(cache_db_path=tmp_path / "umls_dual.sqlite", offline_mode=True, telemetry=telemetry)
    umls.seed_local_concept(
        UMLSConcept(
            cui="C0011311",
            preferred_name="Dengue Hemorrhagic Fever",
            semantic_types=["Disease or Syndrome"],
            definition="Severe dengue infection characterized by plasma leakage and thrombocytopenia.",
        )
    )

    # Primary graph: Indonesian Tier-2 (PNPK Kemenkes) with BGE-M3-style dimension (64) & language="id"
    tg_id = LightTripleGraph(llm=llm, embedder=emb_id, umls_client=umls, telemetry=telemetry, language="id")
    tg_id.ingest_tier2_textbooks(
        [
            {
                "doc_id": "PNPK_Kemenkes_DBD_2024",
                "text": "PNPK Kemenkes DBD: pasien dengan tanda bahaya wajib diberikan terapi cairan kristaloid isotonik.",
            }
        ]
    )

    # Secondary global graph: English Tier-2 (MedRAG/StatPearls) with MedCPT+SapBERT-style dimension (96) & language="en"
    tg_global = LightTripleGraph(llm=llm, embedder=emb_en, umls_client=umls, telemetry=telemetry, language="en")
    tg_global.ingest_tier2_textbooks(
        [
            {
                "doc_id": "StatPearls_Dengue_Pathophysiology",
                "text": "Dengue hemorrhagic fever pathophysiology involves endothelial plasma leakage and hemoconcentration requiring isotonic crystalloid resuscitation.",
            }
        ]
    )

    retriever = LightURetrieval(
        triple_graph=tg_id,
        global_tier2_graph=tg_global,
        enable_reranker=False,
        token_budget=2000,
        language="id",
    )
    res = retriever.query("Bagaimana tata laksana dan patofisiologi DBD dengan tanda bahaya?", task_type="long_form")

    # Strictly 2 LLM calls even across BOTH Tier-2 indexes (different embedding dims!) + Live UMLS
    assert res.query_llm_calls == 2
    assert res.citation_audit is not None
    assert res.citation_audit.citation_precision == 1.0

    # Verify BOTH Indonesian Tier-2 AND Global English Tier-2 AND Tier-3 UMLS were retrieved into context!
    all_evidence_texts = [it.content for it in res.retrieved_context.high_level_items + res.retrieved_context.low_level_items]
    assert any("Pedoman/Referensi ID (PNPK_Kemenkes_DBD_2024" in txt for txt in all_evidence_texts)
    assert any("Global Textbook (StatPearls_Dengue_Pathophysiology" in txt for txt in all_evidence_texts)
    assert any("UMLS Dengue Hemorrhagic Fever" in txt for txt in all_evidence_texts)


def test_indonesian_clinical_judge_prompt_renders_all_five_rubric_metrics() -> None:
    prompts = PromptRegistry()
    rendered = prompts.render(
        "P5_CLINICAL_JUDGE_ID",
        query="Apa tata laksana DBD?",
        gold_answer="Berikan cairan kristaloid isotonik.",
        response_a="Jawaban A [T2:pnpk]",
        response_b="Jawaban B",
    )
    for metric in (
        "clinical_accuracy",
        "citation_faithfulness",
        "comprehensiveness",
        "clinical_safety",
        "indonesian_medical_clarity",
    ):
        assert metric in rendered
