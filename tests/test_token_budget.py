"""Unit tests verifying Constant 2 LLM Calls, Token Budget Enforcement, and Citation Verifier."""

from __future__ import annotations

import json
from pathlib import Path

from medlight_graphrag.baselines.systems import MedGraphRAGBaseline
from medlight_graphrag.embeddings import DeterministicHashEmbedder, LexicalFallbackReranker
from medlight_graphrag.light_triple_graph import LightTripleGraph
from medlight_graphrag.light_u_retrieval import LightURetrieval, verify_citations
from medlight_graphrag.schemas import UMLSConcept
from medlight_graphrag.telemetry import TokenTelemetryMiddleware
from medlight_graphrag.umls_client import UMLSClient


class MockPipelineLLM:
    model_id = "mock-baichuan-235b"

    def __init__(self, telemetry: TokenTelemetryMiddleware) -> None:
        self.telemetry = telemetry

    def complete(self, prompt: str, phase: str, **kwargs) -> str:
        if phase == "indexing_extract":
            out = json.dumps(
                {
                    "chunk_clinical_tags": ["Contraindications_and_Adverse_Effects"],
                    "entities": [
                        {
                            "name": "Myocardial Infarction",
                            "type": "Disease_or_Syndrome",
                            "key": "myocardial infarction MI",
                            "value": "Inferior STEMI after sildenafil ingestion.",
                            "clinical_tag": "Differential_Diagnosis",
                        },
                        {
                            "name": "Nitroglycerin",
                            "type": "Pharmacologic_Substance",
                            "key": "nitroglycerin nitrates",
                            "value": "Strictly contraindicated with sildenafil.",
                            "clinical_tag": "Contraindications_and_Adverse_Effects",
                        },
                    ],
                    "relationships": [
                        {
                            "source": "Nitroglycerin",
                            "target": "Myocardial Infarction",
                            "relation_label": "contraindicated_after_sildenafil_in",
                            "key": "nitrate contraindication sildenafil STEMI",
                            "value": "Nitroglycerin is contraindicated in MI patients who took sildenafil.",
                            "clinical_tag": "Contraindications_and_Adverse_Effects",
                            "weight": 10,
                        }
                    ],
                }
            )
            self.telemetry.record_llm_call(phase, self.model_id, 180, 90, 5.0)
            return out

        if phase == "query_keywords":
            out = json.dumps(
                {
                    "low_level_keywords": ["myocardial infarction", "nitroglycerin", "sildenafil"],
                    "high_level_keywords": ["nitrate contraindication", "inferior STEMI management"],
                    "clinical_tags": ["Contraindications_and_Adverse_Effects"],
                }
            )
            self.telemetry.record_llm_call(phase, self.model_id, 120, 42, 4.0)
            return out

        # Synthesis / baseline phases: cite grounded UMLS CUI C0027051
        out = "Nitroglycerin is strictly contraindicated after sildenafil in MI [T3:C0027051]. Final Answer: B"
        self.telemetry.record_llm_call(phase, self.model_id, 350, 30, 8.0)
        return out

    async def acomplete(self, prompt: str, phase: str, **kwargs) -> str:
        return self.complete(prompt, phase=phase, **kwargs)


def test_light_u_retrieval_constant_two_calls_and_beats_medgraphrag_calls(tmp_path: Path) -> None:
    telemetry = TokenTelemetryMiddleware(run_name="test_retrieval")
    embedder = DeterministicHashEmbedder(dimension=128, telemetry=telemetry)
    reranker = LexicalFallbackReranker(telemetry=telemetry)
    llm = MockPipelineLLM(telemetry=telemetry)

    umls = UMLSClient(cache_db_path=tmp_path / "umls.sqlite", offline_mode=True, telemetry=telemetry)
    umls.seed_local_concept(
        UMLSConcept(
            cui="C0027051",
            preferred_name="Myocardial Infarction",
            semantic_types=["Disease or Syndrome"],
            definition="Necrosis of myocardium due to ischemia.",
        )
    )

    tg = LightTripleGraph(llm=llm, embedder=embedder, umls_client=umls, telemetry=telemetry)
    tg.ingest_tier2_textbooks([{"doc_id": "StatPearls_ACS", "text": "Contraindications\nAvoid nitroglycerin with sildenafil."}])
    tg.ingest_tier1_documents([{"doc_id": "Case_ACS", "text": "Inferior MI patient took sildenafil; nitroglycerin contraindicated."}])

    # 1. Proposed Light-U-Retrieval with strict token budget B_max = 350
    retriever = LightURetrieval(triple_graph=tg, reranker=reranker, token_budget=350)
    res_ours = retriever.query("Which drug is contraindicated after sildenafil in MI? A. Aspirin B. Nitroglycerin", task_type="mcq")

    assert res_ours.query_llm_calls == 2
    assert res_ours.extracted_choice == "B"
    assert res_ours.retrieved_context is not None
    assert res_ours.retrieved_context.total_context_tokens <= 350
    assert res_ours.citation_audit is not None
    assert res_ours.citation_audit.citation_precision == 1.0
    assert 3 in res_ours.citation_audit.tiers_covered

    # 2. MedGraphRAG iterative baseline requires 4 LLM calls (> 2)
    medgraph_base = MedGraphRAGBaseline(triple_graph=tg)
    res_base = medgraph_base.query("Which drug is contraindicated after sildenafil in MI? A. Aspirin B. Nitroglycerin", task_type="mcq")
    assert res_base.query_llm_calls == 4
    assert res_ours.query_llm_calls < res_base.query_llm_calls


def test_zero_hallucination_citation_verifier_catches_fabricated_ids() -> None:
    valid = {"T1:chunk_01", "T2:tb_05", "T3:C0027051"}
    ans = "Claim A [T1:chunk_01] supported by textbook [T2:tb_05] and fake source [T3:C9999999]."
    audit = verify_citations(ans, valid)
    assert audit.valid_cited_ids == ["T1:chunk_01", "T2:tb_05"]
    assert audit.hallucinated_cited_ids == ["T3:C9999999"]
    assert abs(audit.citation_precision - (2.0 / 3.0)) < 1e-3
    assert audit.tiers_covered == [1, 2]
