"""Unit tests for Phase 3 Indonesian Clinical Corpus Ingestion & Bilingual UMLS Seeder."""

from __future__ import annotations

import json
from pathlib import Path

from medlight_graphrag.embeddings import DeterministicHashEmbedder
from medlight_graphrag.id_corpus import load_indonesian_documents, seed_indonesian_umls_aliases
from medlight_graphrag.light_triple_graph import LightTripleGraph
from medlight_graphrag.schemas import UMLSConcept
from medlight_graphrag.telemetry import TokenTelemetryMiddleware
from medlight_graphrag.umls_client import UMLSClient


class _ZeroLLM:
    model_id = "zero-llm"

    def complete(self, *args, **kwargs) -> str:
        raise AssertionError("Tier-2 Indonesian indexing must use 0 LLM calls")


def test_load_indonesian_documents_and_build_persistent_tier2_id_cache(tmp_path: Path) -> None:
    corpus_dir = tmp_path / "pnpk_id"
    corpus_dir.mkdir()

    (corpus_dir / "pnpk_dbd.txt").write_text(
        "Pedoman Nasional Tata Laksana DBD: berikan cairan kristaloid isotonik pada pasien dengan tanda bahaya.",
        encoding="utf-8",
    )
    (corpus_dir / "fornas_ht.md").write_text(
        "# FORNAS Hipertensi\nAmlodipin dan kaptopril merupakan terapi lini pertama hipertensi di FKTP.",
        encoding="utf-8",
    )
    (corpus_dir / "jurnal_tb.jsonl").write_text(
        json.dumps({"doc_id": "mki_tb_01", "text": "Regimen OAT kategori 1 terdiri dari RHZE selama 2 bulan."}) + "\n",
        encoding="utf-8",
    )

    docs = load_indonesian_documents(corpus_dir)
    assert len(docs) == 3
    doc_ids = {d["doc_id"] for d in docs}
    assert doc_ids == {"pnpk_dbd", "fornas_ht", "mki_tb_01"}

    telemetry = TokenTelemetryMiddleware(run_name="test_p3_t2")
    embedder = DeterministicHashEmbedder(dimension=64, telemetry=telemetry)
    tg = LightTripleGraph(llm=_ZeroLLM(), embedder=embedder, telemetry=telemetry, language="id")
    added = tg.ingest_tier2_textbooks(docs)
    assert added >= 3

    cache_dir = tmp_path / "tier2_id_cache"
    tg.save_tier2_cache(cache_dir)

    tg2 = LightTripleGraph(llm=_ZeroLLM(), embedder=embedder, telemetry=telemetry, language="id")
    loaded = tg2.load_tier2_cache(cache_dir)
    assert loaded == added
    assert tg2.tier2_index.language == "id"
    hits = tg2.tier2_index.search_bm25("terapi DBD", top_k=1)
    assert hits and tg2.chunks[hits[0][0]].source_doc == "pnpk_dbd"


def test_seed_indonesian_umls_aliases_offline_from_cached_english_cuis(tmp_path: Path) -> None:
    telemetry = TokenTelemetryMiddleware(run_name="test_p3_umls")
    umls = UMLSClient(cache_db_path=tmp_path / "umls_p3.sqlite", offline_mode=True, telemetry=telemetry)
    umls.seed_local_concept(
        UMLSConcept(
            cui="C0020538",
            preferred_name="Hypertensive Disease",
            semantic_types=["Disease or Syndrome"],
            definition="Persistently high arterial blood pressure.",
        )
    )
    umls.seed_local_concept(
        UMLSConcept(
            cui="C0011311",
            preferred_name="Dengue Hemorrhagic Fever",
            semantic_types=["Disease or Syndrome"],
            definition="Severe dengue infection with plasma leakage.",
        )
    )

    stats = seed_indonesian_umls_aliases(umls, allow_live_api=False)
    assert stats["linked_aliases"] >= 6

    # All Indonesian variants now resolve deterministically to the same verified UMLS CUIs (<3ms)
    assert umls.lookup_term("HT").cui == "C0020538"
    assert umls.lookup_term("Hipertensi").cui == "C0020538"
    assert umls.lookup_term("tekanan darah tinggi").cui == "C0020538"
    assert umls.lookup_term("DBD").cui == "C0011311"
    assert umls.lookup_term("Demam Berdarah Dengue").cui == "C0011311"
