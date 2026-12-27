"""Unit tests for Phase 2 Native Multilingual Retrieval (BGE-M3, bge-reranker-v2-m3, BM25-ID)."""

from __future__ import annotations

from pathlib import Path
import numpy as np

from medlight_graphrag.embeddings import (
    MultilingualClinicalEmbedder,
    MultilingualClinicalReranker,
    create_embedder_for_language,
    create_reranker_for_language,
)
from medlight_graphrag.hybrid_index import HybridVectorIndex, tokenize_biomedical


def test_indonesian_bm25_tokenization_and_acronym_expansion() -> None:
    toks_id = tokenize_biomedical(
        "Pasien dengan riwayat HT dan DBD yang mengalami sesak napas berat.",
        language="id",
    )
    # Indonesian stopwords stripped
    assert "dengan" not in toks_id
    assert "yang" not in toks_id
    # Acronyms and bilingual expansions preserved
    assert "ht" in toks_id
    assert "hipertensi" in toks_id
    assert "hypertensive" in toks_id
    assert "dbd" in toks_id
    assert "dengue" in toks_id
    assert "hemorrhagic" in toks_id

    # English mode remains 100% untouched (does NOT expand 'ht' or strip Indonesian words)
    toks_en = tokenize_biomedical("Patient with JAK2 mutation and C0020538.", language="en")
    assert "jak2" in toks_en
    assert "c0020538" in toks_en
    assert "with" not in toks_en


def test_hybrid_index_indonesian_cross_lingual_bm25_matching_and_persistence(tmp_path: Path) -> None:
    idx = HybridVectorIndex(dimension=16, language="id")
    # Uniform dense vectors so BM25-ID decides the ranking cleanly
    v = np.ones(16, dtype=np.float32)
    idx.upsert("doc_dbd_id", v, text="Panduan Kemenkes tata laksana Demam Berdarah Dengue dengan terapi cairan kristaloid.")
    idx.upsert("doc_ckd_en", v, text="Chronic Kidney Disease management requires ACE inhibitors and GFR monitoring.")
    idx.upsert("doc_copd_id", v, text="Pasien PPOK eksaserbasi akut diberikan bronkodilator inhalasi.")

    # Querying Indonesian acronym "DBD" retrieves Indonesian full-phrase doc #1
    hits_dbd = idx.search_bm25("Tata laksana DBD pada dewasa", top_k=3)
    assert hits_dbd[0][0] == "doc_dbd_id"

    # Querying Indonesian acronym "GGK" retrieves English "Chronic Kidney Disease" doc #1 via bilingual BM25 expansion!
    hits_ggk = idx.search_bm25("Evaluasi GFR pada GGK", top_k=3)
    assert hits_ggk[0][0] == "doc_ckd_en"

    # Save & reload preserves language="id" and BM25-ID ranks exact PPOK doc #1
    idx.save(tmp_path, prefix="id_test")
    reloaded = HybridVectorIndex.load(tmp_path, prefix="id_test")
    assert reloaded.language == "id"
    assert reloaded.search_bm25("bronkodilator untuk PPOK", top_k=1)[0][0] == "doc_copd_id"
    assert reloaded.search(v, top_k=1, query_text="bronkodilator untuk PPOK", dense_weight=0.2, bm25_weight=0.8)[0][0] == "doc_copd_id"


def test_multilingual_embedder_and_reranker_interfaces_exist() -> None:
    assert hasattr(MultilingualClinicalEmbedder, "encode_documents")
    assert hasattr(MultilingualClinicalEmbedder, "encode_queries")
    assert hasattr(MultilingualClinicalReranker, "score_pairs")
    assert callable(create_embedder_for_language)
    assert callable(create_reranker_for_language)
