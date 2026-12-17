"""Unit tests verifying Hybrid BM25+Dense RRF Index, Tier-2 Disk Cache, and Tier-1 Graph Snapshot."""

from __future__ import annotations

import json
from pathlib import Path

from medlight_graphrag.embeddings import DeterministicHashEmbedder
from medlight_graphrag.hybrid_index import HybridVectorIndex
from medlight_graphrag.light_triple_graph import LightTripleGraph
from medlight_graphrag.schemas import UMLSConcept
from medlight_graphrag.telemetry import TokenTelemetryMiddleware
from medlight_graphrag.umls_client import UMLSClient


def test_hybrid_bm25_dense_rrf_ranks_exact_gene_code_first(tmp_path: Path) -> None:
    embedder = DeterministicHashEmbedder(dimension=128)
    idx = HybridVectorIndex(dimension=128)

    docs = [
        ("doc_general", "General oncology overview discussing blood cell lineages and marrow biopsy."),
        ("doc_jak2", "Myelofibrosis with positive JAK2 V617F mutation responds to ruxolitinib therapy."),
        ("doc_brca", "Hereditary breast cancer linked to BRCA1 and BRCA2 pathogenic variants."),
    ]
    vecs = embedder.encode_documents([d[1] for d in docs])
    idx.add_batch([d[0] for d in docs], vecs, texts=[d[1] for d in docs])

    q = "What therapy targets JAK2 V617F mutation in myelofibrosis?"
    q_vec = embedder.encode_queries([q])[0]
    hits = idx.search(q_vec, top_k=3, query_text=q)
    assert hits[0][0] == "doc_jak2"

    # Verify save() and load() preserve exact Hybrid BM25+Dense retrieval
    idx.save(tmp_path, prefix="test_idx")
    reloaded = HybridVectorIndex.load(tmp_path, prefix="test_idx")
    hits2 = reloaded.search(q_vec, top_k=3, query_text=q)
    assert hits2[0][0] == "doc_jak2"
    assert len(reloaded) == 3


class _TinyMockLLM:
    model_id = "mock-llm"

    def complete(self, prompt: str, phase: str, **kwargs) -> str:
        return json.dumps(
            {
                "chunk_clinical_tags": ["Pharmacotherapy_and_Dosage"],
                "entities": [
                    {
                        "name": "Ruxolitinib",
                        "type": "Pharmacologic_Substance",
                        "key": "ruxolitinib JAK1/2 inhibitor",
                        "value": "First-line JAK1/2 inhibitor for myelofibrosis.",
                        "clinical_tag": "Pharmacotherapy_and_Dosage",
                    }
                ],
                "relationships": [],
            }
        )

    async def acomplete(self, prompt: str, phase: str, **kwargs) -> str:
        return self.complete(prompt, phase=phase, **kwargs)


def test_tier2_cache_and_tier1_snapshot_roundtrip(tmp_path: Path) -> None:
    telemetry = TokenTelemetryMiddleware(run_name="test_cache")
    embedder = DeterministicHashEmbedder(dimension=128, telemetry=telemetry)
    llm = _TinyMockLLM()

    umls = UMLSClient(cache_db_path=tmp_path / "umls.sqlite", offline_mode=True, telemetry=telemetry)
    umls.seed_local_concept(
        UMLSConcept(
            cui="C2986432",
            preferred_name="Ruxolitinib",
            semantic_types=["Pharmacologic Substance"],
            definition="An oral JAK1 and JAK2 inhibitor used to treat myelofibrosis.",
        )
    )

    tg1 = LightTripleGraph(llm=llm, embedder=embedder, umls_client=umls, telemetry=telemetry)
    tg1.ingest_tier2_textbooks([{"doc_id": "Harrison_Heme", "text": "Management\nRuxolitinib reduces splenomegaly in JAK2 myelofibrosis."}])
    tg1.ingest_tier1_documents([{"doc_id": "Case_Heme", "text": "Patient with JAK2 positive myelofibrosis started on Ruxolitinib."}])

    t2_dir = tmp_path / "t2_cache"
    snap_dir = tmp_path / "t1_snap"
    tg1.save_tier2_cache(t2_dir)
    tg1.save_snapshot(snap_dir, include_tier2=False)

    # Restore into a brand-new LightTripleGraph with 0 LLM calls and 0 embedding calls!
    tg2 = LightTripleGraph(llm=llm, embedder=embedder, umls_client=umls, telemetry=telemetry)
    n_t2 = tg2.load_tier2_cache(t2_dir)
    ok = tg2.load_snapshot(snap_dir, load_tier2=False)

    assert n_t2 == 1
    assert ok is True
    assert "E:C2986432" in tg2.entities
    assert "C2986432" in tg2.umls_concepts
    assert len(tg2.tier2_index) == 1
    assert len(tg2.tier1_index) == 1
