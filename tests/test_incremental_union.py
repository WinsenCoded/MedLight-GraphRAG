"""Unit tests verifying CUI-Anchored Deterministic Deduplication & Incremental Graph Union."""

from __future__ import annotations

import json
from pathlib import Path

from medlight_graphrag.embeddings import DeterministicHashEmbedder
from medlight_graphrag.light_triple_graph import LightTripleGraph
from medlight_graphrag.schemas import UMLSConcept
from medlight_graphrag.telemetry import TokenTelemetryMiddleware
from medlight_graphrag.umls_client import UMLSClient


class MockExtractionLLM:
    model_id = "mock-flagship-llm"

    def __init__(self, telemetry: TokenTelemetryMiddleware) -> None:
        self.telemetry = telemetry

    def complete(self, prompt: str, phase: str, **kwargs) -> str:
        if "Case_1" in prompt:
            out = json.dumps(
                {
                    "chunk_clinical_tags": ["Symptoms_and_Signs", "Pharmacotherapy_and_Dosage"],
                    "entities": [
                        {
                            "name": "MI",
                            "type": "Disease_or_Syndrome",
                            "key": "MI acute coronary syndrome",
                            "value": "Acute myocardial infarction presenting with ST elevation.",
                            "clinical_tag": "Differential_Diagnosis",
                        },
                        {
                            "name": "Sildenafil",
                            "type": "Pharmacologic_Substance",
                            "key": "sildenafil PDE5 inhibitor",
                            "value": "Taken 6 hours prior to admission.",
                            "clinical_tag": "Contraindications_and_Adverse_Effects",
                        },
                    ],
                    "relationships": [
                        {
                            "source": "MI",
                            "target": "Sildenafil",
                            "relation_label": "contraindicates_nitrates_with",
                            "key": "nitrate contraindication acute coronary syndrome",
                            "value": "Recent sildenafil use contraindicates nitroglycerin in MI.",
                            "clinical_tag": "Contraindications_and_Adverse_Effects",
                            "weight": 10,
                        }
                    ],
                }
            )
        else:
            out = json.dumps(
                {
                    "chunk_clinical_tags": ["Differential_Diagnosis"],
                    "entities": [
                        {
                            "name": "Myocardial Infarction",
                            "type": "Disease_or_Syndrome",
                            "key": "Myocardial Infarction heart attack",
                            "value": "Confirmed by elevated cardiac troponin I.",
                            "clinical_tag": "Diagnostic_Workup_and_Labs",
                        }
                    ],
                    "relationships": [],
                }
            )
        self.telemetry.record_llm_call(phase=phase, model_id=self.model_id, prompt_tokens=150, completion_tokens=80, latency_ms=5.0)
        return out

    async def acomplete(self, prompt: str, phase: str, **kwargs) -> str:
        return self.complete(prompt, phase=phase, **kwargs)


def test_cui_deduplication_and_incremental_union_preserves_repograph(tmp_path: Path) -> None:
    telemetry = TokenTelemetryMiddleware(run_name="test_incremental")
    embedder = DeterministicHashEmbedder(dimension=128, telemetry=telemetry)
    llm = MockExtractionLLM(telemetry=telemetry)

    umls = UMLSClient(cache_db_path=tmp_path / "umls.sqlite", offline_mode=True, telemetry=telemetry)
    umls.seed_local_concept(
        UMLSConcept(
            cui="C0027051",
            preferred_name="Myocardial Infarction",
            semantic_types=["Disease or Syndrome"],
            definition="Necrosis of the myocardium caused by obstruction of coronary blood supply.",
            synonyms=["MI", "Heart Attack"],
            relations=[{"relation": "may_be_treated_by", "target": "Aspirin"}],
        )
    )

    tg = LightTripleGraph(llm=llm, embedder=embedder, umls_client=umls, telemetry=telemetry)

    # 1. Build Static Tier-2 RepoGraph ONCE
    t2_added = tg.ingest_tier2_textbooks(
        [
            {
                "doc_id": "StatPearls_MI",
                "text": "Management\nMyocardial Infarction requires aspirin and PCI; avoid nitrates with sildenafil.",
            }
        ]
    )
    assert t2_added >= 1
    assert tg.repo_graph_build_count == 1

    # 2. Ingest Case_1 mentioning "MI"
    tg.ingest_tier1_documents([{"doc_id": "Case_1", "text": "Patient has acute MI and took sildenafil."}])
    assert "E:C0027051" in tg.entities
    assert "C0027051" in tg.umls_concepts
    assert len(tg.entities["E:C0027051"].source_chunk_ids) == 1

    # 3. Incrementally ingest Case_2 mentioning "Myocardial Infarction" (synonym of MI!)
    tg.ingest_tier1_documents([{"doc_id": "Case_2", "text": "Confirmed Myocardial Infarction with high troponin."}])

    # Must merge deterministically into the SAME CUI node E:C0027051 with 0 P2 LLM calls!
    assert len(tg.entities["E:C0027051"].source_chunk_ids) == 2
    assert tg.repo_graph_build_count == 1  # Static RepoGraph was NEVER rebuilt!
    by_phase = telemetry.summarize()["by_phase"]
    assert by_phase.get("indexing_link", {}).get("llm_calls", 0) == 0
