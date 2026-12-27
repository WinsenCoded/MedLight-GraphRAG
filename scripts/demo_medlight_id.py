"""
Interactive / CLI Demo for MedLight-GraphRAG Bahasa Indonesia (Phase 1 Cross-Lingual Bridge).

Supports:
1. Live mode against vLLM (`Qwen/Qwen3-32B-AWQ`) + Full 551,349 Tier-2 Textbooks + Live UMLS:
     OPENAI_BASE_URL=http://127.0.0.1:8000/v1 OPENAI_API_KEY=EMPTY \
     python scripts/demo_medlight_id.py --query "Pasien laki-laki 55 tahun dengan riwayat HT dan nyeri dada..."
2. Instant offline smoke test (`--mock`) using built-in Indonesian clinical examples to verify
   cross-lingual CUI deduplication, 2-LLM-call constraint, and verified [T1/T2/T3] citations.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from medlight_graphrag.embeddings import DeterministicHashEmbedder, EnsembleClinicalEmbedder, NeuralClinicalReranker
from medlight_graphrag.light_triple_graph import LightTripleGraph
from medlight_graphrag.light_u_retrieval import LightURetrieval
from medlight_graphrag.llm_client import OpenAICompatibleLLMClient
from medlight_graphrag.schemas import UMLSConcept
from medlight_graphrag.telemetry import TokenTelemetryMiddleware
from medlight_graphrag.umls_client import UMLSClient


class MockIndonesianClinicalLLM:
    """Deterministic mock LLM demonstrating Phase-1 Indonesian cross-lingual flow offline."""

    model_id = "mock-qwen3-32b-id"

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
        if phase == "indexing_extract":
            out = json.dumps(
                {
                    "chunk_clinical_tags": ["Symptoms_and_Signs", "Pharmacotherapy_and_Dosage"],
                    "entities": [
                        {
                            "name": "Hipertensi",
                            "english_name": "Hypertensive Disease",
                            "type": "Disease_or_Syndrome",
                            "key": "Hipertensi; tekanan darah tinggi; Hypertensive Disease",
                            "value": "Peningkatan tekanan darah kronis yang meningkatkan risiko penyakit kardiovaskular.",
                            "clinical_tag": "Patient_History_and_Risk_Factors",
                        },
                        {
                            "name": "Amlodipin",
                            "english_name": "Amlodipine",
                            "type": "Pharmacologic_Substance",
                            "key": "Amlodipin; Amlodipine; calcium channel blocker",
                            "value": "Obat antihipertensi lini pertama golongan penghambat kanal kalsium.",
                            "clinical_tag": "Pharmacotherapy_and_Dosage",
                        },
                    ],
                    "relationships": [
                        {
                            "source": "Amlodipin",
                            "target": "Hipertensi",
                            "relation_label": "mengobati",
                            "key": "terapi lini pertama hipertensi, first-line hypertension therapy",
                            "value": "Amlodipin digunakan sebagai terapi lini pertama pada pasien hipertensi.",
                            "clinical_tag": "Pharmacotherapy_and_Dosage",
                            "weight": 9,
                        }
                    ],
                },
                ensure_ascii=False,
            )
            self.telemetry.record_llm_call(phase, self.model_id, 180, 120, 5.0)
            return out

        if phase == "query_keywords":
            out = json.dumps(
                {
                    "low_level_keywords": ["Hypertensive Disease", "Amlodipine", "Dengue Hemorrhagic Fever"],
                    "high_level_keywords": ["first-line hypertension therapy", "clinical safety"],
                    "native_keywords": ["Hipertensi", "Amlodipin", "tekanan darah tinggi"],
                    "english_query": "What is the first-line pharmacotherapy and clinical safety profile for hypertensive disease?",
                    "clinical_tags": ["Pharmacotherapy_and_Dosage", "Contraindications_and_Adverse_Effects"],
                },
                ensure_ascii=False,
            )
            self.telemetry.record_llm_call(phase, self.model_id, 150, 75, 4.0)
            return out

        out = (
            "**Jawaban Klinis Langsung:** Amlodipin merupakan salah satu pilihan terapi lini pertama yang efektif "
            "untuk tata laksana hipertensi pada pasien dewasa [E1][E2].\n\n"
            "**Bukti Primer & Mekanisme Patofisiologi:** Berdasarkan catatan klinis [E1] dan buku teks kedokteran [E2], "
            "amlodipin bekerja sebagai penghambat kanal kalsium (*calcium channel blocker*) yang menurunkan resistensi "
            "vaskular perifer, selaras dengan konsep standar UMLS untuk *Hypertensive Disease* [E3].\n\n"
            "**Implikasi Klinis, Diagnosis Banding & Keamanan:** Pemantauan tekanan darah berkala dan evaluasi efek samping "
            "seperti edema perifer diperlukan untuk memastikan keamanan terapi jangka panjang [E2]."
        )
        self.telemetry.record_llm_call(phase, self.model_id, 420, 140, 8.0)
        return out


def main() -> None:
    parser = argparse.ArgumentParser(description="MedLight-GraphRAG Bahasa Indonesia Demo (Phase 1)")
    parser.add_argument(
        "--query",
        type=str,
        default="Bagaimana tata laksana lini pertama dan keamanan obat untuk pasien dengan HT (tekanan darah tinggi)?",
    )
    parser.add_argument("--task-type", type=str, default="long_form", choices=["long_form", "mcq", "yes_no_maybe", "fact_check"])
    parser.add_argument("--lang", type=str, default="auto", choices=["id", "en", "auto"])
    parser.add_argument("--model", type=str, default="Qwen/Qwen3-32B-AWQ")
    parser.add_argument("--tier2-cache", type=str, default="data/cache/tier2_expanded")
    parser.add_argument("--budget", type=int, default=2000)
    parser.add_argument("--mock", action="store_true", help="Run offline smoke demo without vLLM/GPU")
    args = parser.parse_args()

    telemetry = TokenTelemetryMiddleware(run_name="demo_medlight_id")

    if args.mock:
        llm = MockIndonesianClinicalLLM(telemetry=telemetry)
        embedder = DeterministicHashEmbedder(dimension=128, telemetry=telemetry)
        umls = UMLSClient(cache_db_path="/tmp/medlight_id_demo_umls.sqlite", offline_mode=True, telemetry=telemetry)
        umls.seed_local_concept(
            UMLSConcept(
                cui="C0020538",
                preferred_name="Hypertensive disease",
                semantic_types=["Disease or Syndrome"],
                definition="Persistently high systemic arterial blood pressure.",
                synonyms=["Hypertension", "High blood pressure"],
                relations=[{"relation": "may_be_treated_by", "target": "Amlodipine"}],
            )
        )
        tg = LightTripleGraph(llm=llm, embedder=embedder, umls_client=umls, telemetry=telemetry, language="id")
        tg.ingest_tier2_textbooks(
            [
                {
                    "doc_id": "Harrison_Hypertension",
                    "text": "First-line pharmacotherapy for uncomplicated hypertensive disease includes calcium channel blockers such as amlodipine, thiazide diuretics, ACE inhibitors, or ARBs.",
                }
            ]
        )
        tg.ingest_tier1_documents(
            [
                {
                    "doc_id": "RekamMedis_ID_001",
                    "text": "Pasien laki-laki 58 tahun datang dengan riwayat tekanan darah tinggi (HT) 160/100 mmHg. Dokter meresepkan Amlodipin 5 mg sekali sehari sebagai terapi lini pertama hipertensi.",
                }
            ],
            language="id",
        )
        retriever = LightURetrieval(triple_graph=tg, enable_reranker=False, token_budget=args.budget, language=args.lang)
    else:
        llm = OpenAICompatibleLLMClient(model_id=args.model, telemetry=telemetry)
        embedder = EnsembleClinicalEmbedder(telemetry=telemetry)
        reranker = NeuralClinicalReranker(telemetry=telemetry)
        umls = UMLSClient(cache_db_path="data/cache/umls_cache.sqlite", telemetry=telemetry)
        tg = LightTripleGraph(llm=llm, embedder=embedder, umls_client=umls, telemetry=telemetry, language=args.lang)
        loaded_t2 = tg.load_tier2_cache(Path(args.tier2_cache))
        print(f"[INFO] Loaded {loaded_t2:,} Tier-2 medical textbook/StatPearls chunks.", file=sys.stderr)
        retriever = LightURetrieval(
            triple_graph=tg,
            reranker=reranker,
            enable_reranker=True,
            relevance_threshold=0.50,
            token_budget=args.budget,
            language=args.lang,
        )

    res = retriever.query(args.query, task_type=args.task_type, language=args.lang)
    print("=== MEDLIGHT-GRAPHRAG BAHASA INDONESIA (PHASE 1) ===")
    print(f"Bahasa Terdeteksi    : {res.metadata.get('language')}")
    print(f"Jembatan Kueri EN    : {res.metadata.get('english_bridge_query')}")
    print(f"LLM Calls            : {res.query_llm_calls} (Konstan 2)")
    print(f"Presisi Sitasi       : {res.citation_audit.citation_precision * 100:.1f}% | Valid: {res.citation_audit.valid_cited_ids}")
    print(f"Tier Tercakup        : {res.citation_audit.tiers_covered}")
    print("\n--- JAWABAN ---")
    print(res.answer)


if __name__ == "__main__":
    main()
