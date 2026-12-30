"""
Phase-3 CLI: Build Persistent Tier-2 Indonesian Clinical Corpus Cache (PNPK/PPK Kemenkes, FORNAS, Jurnal ID)
using Native Multilingual `BAAI/bge-m3` + `BM25-ID` and seed Indonesian aliases into `umls_cache.sqlite`.

Example usage:
  python scripts/build_tier2_id_corpus.py \
      --input-dir data/corpora_id/pnpk_fornas \
      --out-dir data/cache/tier2_id \
      --umls-cache /home/winsen/medlight-graphrag/data/cache/umls_cache.sqlite
"""

from __future__ import annotations

import argparse
from pathlib import Path

from medlight_graphrag.embeddings import DeterministicHashEmbedder, MultilingualClinicalEmbedder
from medlight_graphrag.id_corpus import load_indonesian_documents, seed_indonesian_umls_aliases
from medlight_graphrag.light_triple_graph import LightTripleGraph
from medlight_graphrag.telemetry import TokenTelemetryMiddleware
from medlight_graphrag.umls_client import UMLSClient


class _NoOpLLM:
    model_id = "tier2-indexing-zero-llm"

    def complete(self, *args, **kwargs) -> str:
        raise RuntimeError("Tier-2 indexing uses strictly 0 LLM calls.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Tier-2 Indonesian Clinical Corpus Cache (BGE-M3 + BM25-ID)")
    parser.add_argument("--input-dir", type=str, required=True, help="Directory or file (.pdf/.txt/.md/.jsonl)")
    parser.add_argument("--out-dir", type=str, default="data/cache/tier2_id")
    parser.add_argument("--model-id", type=str, default="BAAI/bge-m3")
    parser.add_argument("--umls-cache", type=str, default="/home/winsen/medlight-graphrag/data/cache/umls_cache.sqlite")
    parser.add_argument("--seed-umls-live", action="store_true", help="Allow live UTS API calls for uncached English UMLS terms")
    parser.add_argument("--hash-embedder", action="store_true", help="Use CPU hash embedder for quick dry-run testing")
    args = parser.parse_args()

    telemetry = TokenTelemetryMiddleware(run_name="build_tier2_id_corpus")
    docs = load_indonesian_documents(args.input_dir)
    print(f"[1/3] Loaded {len(docs)} Indonesian clinical documents from {args.input_dir}")

    embedder = (
        DeterministicHashEmbedder(dimension=128, telemetry=telemetry)
        if args.hash_embedder
        else MultilingualClinicalEmbedder(model_id=args.model_id, telemetry=telemetry)
    )
    umls = UMLSClient(cache_db_path=args.umls_cache, offline_mode=not args.seed_umls_live, telemetry=telemetry)

    print("[2/3] Seeding Indonesian clinical acronyms & phrases into local UMLS SQLite cache...")
    seed_stats = seed_indonesian_umls_aliases(umls, allow_live_api=args.seed_umls_live)
    print(f"      UMLS ID alias stats: {seed_stats}")

    tg = LightTripleGraph(llm=_NoOpLLM(), embedder=embedder, umls_client=umls, telemetry=telemetry, language="id")
    n_chunks = tg.ingest_tier2_textbooks(docs)
    out_dir = Path(args.out_dir)
    tg.save_tier2_cache(out_dir)
    print(f"[3/3] Saved {n_chunks} Indonesian Tier-2 chunks (BGE-M3 + BM25-ID) -> {out_dir}")


if __name__ == "__main__":
    main()
