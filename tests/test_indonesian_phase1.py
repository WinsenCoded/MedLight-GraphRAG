"""Unit tests for Phase 1 Indonesian Cross-Lingual Support in MedLight-GraphRAG."""

from __future__ import annotations

import json
from pathlib import Path

from medlight_graphrag.embeddings import DeterministicHashEmbedder
from medlight_graphrag.language import (
    detect_language,
    expand_indonesian_terms,
    lookup_indonesian_english_bridge,
    resolve_language,
)
from medlight_graphrag.light_triple_graph import LightTripleGraph
from medlight_graphrag.light_u_retrieval import LightURetrieval, extract_final_choice
from medlight_graphrag.schemas import UMLSConcept
from medlight_graphrag.telemetry import TokenTelemetryMiddleware
from medlight_graphrag.umls_client import UMLSClient


class _IndonesianCrossLingualMockLLM:
    """Simulates Qwen3 bilingual Call-1/Call-2 behavior for unit testing."""

    model_id = "mock-qwen3-32b-id"

    def __init__(self, telemetry: TokenTelemetryMiddleware) -> None:
        self.telemetry = telemetry
        self.seen_prompts: list[tuple[str, str]] = []

    def complete(
        self,
        prompt: str,
        phase: str = "query",
        json_mode: bool = False,
        max_tokens: int = 512,
        temperature: float = 0.0,
    ) -> str:
        self.seen_prompts.append((phase, prompt))
        if phase == "indexing_extract":
            if "tekanan darah tinggi" in prompt.lower():
                payload = {
                    "chunk_clinical_tags": ["Patient_History_and_Risk_Factors"],
                    "entities": [
                        {
                            "name": "Tekanan Darah Tinggi",
                            "english_name": "Hypertensive Disease",
                            "type": "Disease_or_Syndrome",
                            "key": "Tekanan Darah Tinggi; Hipertensi; Hypertensive Disease",
                            "value": "Riwayat tekanan darah tinggi pada pasien lansia.",
                            "clinical_tag": "Patient_History_and_Risk_Factors",
                        }
                    ],
                    "relationships": [],
                }
            else:
                payload = {
                    "chunk_clinical_tags": ["Patient_History_and_Risk_Factors", "Pharmacotherapy_and_Dosage"],
                    "entities": [
                        {
                            "name": "Hipertensi",
                            "english_name": "Hypertensive Disease",
                            "type": "Disease_or_Syndrome",
                            "key": "Hipertensi; Hypertensive Disease",
                            "value": "Hipertensi ditangani dengan penghambat kanal kalsium.",
                            "clinical_tag": "Patient_History_and_Risk_Factors",
                        }
                    ],
                    "relationships": [],
                }
            self.telemetry.record_llm_call(phase, self.model_id, 150, 90, 2.0)
            return json.dumps(payload, ensure_ascii=False)

        if phase == "query_keywords":
            payload = {
                "low_level_keywords": ["Hypertensive Disease"],
                "high_level_keywords": ["antihypertensive pharmacotherapy"],
                "native_keywords": ["Hipertensi", "DBD"],
                "english_query": "What is the clinical management of hypertensive disease and dengue hemorrhagic fever?",
                "clinical_tags": ["Pharmacotherapy_and_Dosage"],
            }
            self.telemetry.record_llm_call(phase, self.model_id, 120, 65, 2.0)
            return json.dumps(payload, ensure_ascii=False)

        self.telemetry.record_llm_call(phase, self.model_id, 300, 110, 4.0)
        return (
            "Berdasarkan bukti klinis [E1] dan referensi buku teks [E2], tata laksana hipertensi "
            "memerlukan terapi antihipertensi lini pertama yang aman [E3].\n\nJawaban Akhir: B"
        )


def test_indonesian_language_detection_and_abbreviation_expansion() -> None:
    assert detect_language("Pasien laki-laki 45 tahun mengalami demam berdarah dan sesak napas.") == "id"
    assert detect_language("A 45-year-old male presents with acute chest pain and ST elevation.") == "en"
    assert resolve_language("auto", "Apakah pengobatan lini pertama untuk DBD dan HT?") == "id"
    assert resolve_language("en", "Apakah pengobatan lini pertama untuk DBD?") == "en"

    assert lookup_indonesian_english_bridge("DBD") == "Dengue Hemorrhagic Fever"
    assert lookup_indonesian_english_bridge("GGK") == "Chronic Kidney Disease"
    assert lookup_indonesian_english_bridge("tekanan darah tinggi") == "Hypertensive Disease"

    expanded = expand_indonesian_terms("Pasien dengan riwayat HT, DM tipe 2, dan gejala DBD serta sesak napas.")
    assert "Hypertensive Disease" in expanded
    assert "Dengue Hemorrhagic Fever" in expanded
    assert "Type 2 Diabetes Mellitus" in expanded
    assert "Dyspnea" in expanded


def test_cross_lingual_cui_dedup_merges_indonesian_and_english_aliases(tmp_path: Path) -> None:
    telemetry = TokenTelemetryMiddleware(run_name="test_id_cui")
    llm = _IndonesianCrossLingualMockLLM(telemetry=telemetry)
    embedder = DeterministicHashEmbedder(dimension=64, telemetry=telemetry)
    umls = UMLSClient(cache_db_path=tmp_path / "umls_id.sqlite", offline_mode=True, telemetry=telemetry)
    umls.seed_local_concept(
        UMLSConcept(
            cui="C0020538",
            preferred_name="Hypertensive disease",
            semantic_types=["Disease or Syndrome"],
            definition="Persistently elevated systemic arterial blood pressure.",
            synonyms=["Hypertension", "Hypertensive Disease"],
        )
    )

    tg = LightTripleGraph(llm=llm, embedder=embedder, umls_client=umls, telemetry=telemetry, language="id")
    tg.ingest_tier2_textbooks(
        [
            {
                "doc_id": "Textbook_HTN",
                "text": "Hypertensive disease is managed with calcium channel blockers or ACE inhibitors.",
            }
        ]
    )

    # Ingest two Indonesian docs using two different Indonesian terms for hypertension
    tg.ingest_tier1_documents(
        [
            {"doc_id": "id_doc_1", "text": "Pasien mengeluh riwayat hipertensi sejak 5 tahun lalu."},
            {"doc_id": "id_doc_2", "text": "Pemeriksaan menunjukkan tekanan darah tinggi berulang."},
        ],
        max_workers=1,
    )

    # Both Indonesian synonyms MUST merge into a SINGLE CUI-anchored node E:C0020538!
    assert "E:C0020538" in tg.entities
    assert len(tg.entities) == 1
    ent = tg.entities["E:C0020538"]
    assert "Hipertensi" in ent.aliases
    assert "Tekanan Darah Tinggi" in ent.aliases

    # Persisted Indonesian aliases must resolve directly from SQLite cache in 0 API calls
    assert umls.lookup_term("hipertensi") is not None
    assert umls.lookup_term("hipertensi").cui == "C0020538"
    assert umls.lookup_term("tekanan darah tinggi").cui == "C0020538"


def test_indonesian_query_strictly_2_llm_calls_and_verified_citations(tmp_path: Path) -> None:
    telemetry = TokenTelemetryMiddleware(run_name="test_id_query")
    llm = _IndonesianCrossLingualMockLLM(telemetry=telemetry)
    embedder = DeterministicHashEmbedder(dimension=64, telemetry=telemetry)
    umls = UMLSClient(cache_db_path=tmp_path / "umls_id_q.sqlite", offline_mode=True, telemetry=telemetry)
    umls.seed_local_concept(
        UMLSConcept(
            cui="C0020538",
            preferred_name="Hypertensive disease",
            semantic_types=["Disease or Syndrome"],
            definition="Persistently elevated systemic arterial blood pressure.",
        )
    )
    umls.seed_local_concept(
        UMLSConcept(
            cui="C0011311",
            preferred_name="Dengue Hemorrhagic Fever",
            semantic_types=["Disease or Syndrome"],
            definition="Severe acute febrile illness caused by dengue virus.",
        )
    )

    tg = LightTripleGraph(llm=llm, embedder=embedder, umls_client=umls, telemetry=telemetry, language="id")
    tg.ingest_tier2_textbooks(
        [
            {
                "doc_id": "Textbook_Cardio",
                "text": "Hypertensive disease first-line therapy includes amlodipine and ACE inhibitors.",
            }
        ]
    )
    tg.ingest_tier1_documents(
        [{"doc_id": "case_id_1", "text": "Pasien mengalami hipertensi dan DBD dengan trombositopenia."}],
        max_workers=1,
    )

    retriever = LightURetrieval(triple_graph=tg, enable_reranker=False, token_budget=2000, language="auto")
    res = retriever.query(
        "Bagaimana tata laksana pasien dengan riwayat hipertensi dan DBD?",
        task_type="mcq",
    )

    # Strictly 2 LLM calls (P3_DUAL_KEYWORDS_ID + P4_EVIDENCE_SYNTH_ID)
    assert res.query_llm_calls == 2
    assert res.metadata["language"] == "id"
    assert "hypertensive disease" in res.metadata["english_bridge_query"].lower()
    # Deterministic abbreviation expansion added "Dengue Hemorrhagic Fever" into low-level keywords
    assert "Dengue Hemorrhagic Fever" in res.retrieved_context.dual_keywords.low_level_keywords
    # Indonesian final answer parsing works seamlessly
    assert res.extracted_choice == "B"
    # Short aliases [E1][E2][E3] expanded cleanly with 100% precision
    assert res.citation_audit is not None
    assert res.citation_audit.citation_precision == 1.0
    assert len(res.citation_audit.valid_cited_ids) >= 2

    # Verify Indonesian choice normalizations
    assert extract_final_choice("Penalaran klinis...\nJawaban Akhir: Ya") == "YES"
    assert extract_final_choice("Penalaran klinis...\nJawaban Akhir: Tidak") == "NO"
    assert extract_final_choice("Penalaran klinis...\nJawaban Akhir: Benar") == "TRUE"
    assert extract_final_choice("Final Answer: C") == "C"


def test_parenthesized_indonesian_citation_alias_expansion_and_safety() -> None:
    from medlight_graphrag.light_u_retrieval import expand_citation_aliases, verify_citations

    alias_map = {"E1": "T2:T2_pnpk_tb", "E3": "T3:C0034283", "E4": "T3:C0035608"}
    raw = (
        "Pirazinamid (E3) dan Rifampisin (E4) adalah komponen utama OAT (E1, E3). "
        "Namun alel APOE (E4) tidak boleh diubah, dan sitasi palsu [E99] harus tetap tertangkap."
    )
    expanded = expand_citation_aliases(raw, alias_map)
    assert "Pirazinamid [T3:C0034283]" in expanded
    assert "Rifampisin [T3:C0035608]" in expanded
    assert "[T2:T2_pnpk_tb][T3:C0034283]" in expanded
    assert "APOE (E4)" in expanded  # biochemical prefix preserved!
    audit = verify_citations(expanded, set(alias_map.values()))
    assert "E99" in audit.hallucinated_cited_ids
    assert set(audit.valid_cited_ids) == {"T2:T2_pnpk_tb", "T3:C0034283", "T3:C0035608"}
