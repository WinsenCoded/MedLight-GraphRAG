"""
Phase-3 CLI: Build Persistent Tier-2 Indonesian Clinical Corpus Cache (Alodokter Doctor Q&A +
IndoHealth NCD + PNPK/PPK Kemenkes + custom PDFs/TXTs/MDs) using fast GPU-batched
Native Multilingual `BAAI/bge-m3` + `BM25-ID`, and seed Indonesian aliases into `umls_cache.sqlite`.

Saves the exact format loaded by `LightTripleGraph.load_tier2_cache(...)`:
  - `tier2_chunks.jsonl`
  - `tier2_vectors.npy`
  - `tier2_meta.json` (with `language="id"`)
  - `tier2_bm25.pkl`
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

from medlight_graphrag.embeddings import DeterministicHashEmbedder, MultilingualClinicalEmbedder
from medlight_graphrag.hybrid_index import HybridVectorIndex
from medlight_graphrag.id_corpus import load_indonesian_documents, seed_indonesian_umls_aliases
from medlight_graphrag.schemas import ClinicalChunk
from medlight_graphrag.telemetry import TokenTelemetryMiddleware, count_tokens
from medlight_graphrag.umls_client import UMLSClient


def _split_indonesian_passage(text: str, max_chars: int = 1600) -> list[str]:
    """Paragraph-preserving fast splitter (~250-350 words per chunk) for large Tier-2 Indonesian corpora."""
    if len(text) <= max_chars:
        return [text]
    parts: list[str] = []
    buf: list[str] = []
    cur_len = 0
    for para in text.split("\n"):
        p = para.strip()
        if not p:
            continue
        if cur_len + len(p) > max_chars and buf:
            parts.append("\n".join(buf))
            buf = [p]
            cur_len = len(p)
        else:
            buf.append(p)
            cur_len += len(p) + 1
    if buf:
        parts.append("\n".join(buf))
    return parts or [text[:max_chars]]


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Persistent Tier-2 Indonesian Clinical Corpus Cache (BGE-M3 + BM25-ID)")
    parser.add_argument("--input-dir", type=str, required=True, help="Directory or file (.pdf/.txt/.md/.jsonl)")
    parser.add_argument("--out-dir", type=str, default="data_id/cache/tier2_id")
    parser.add_argument("--model-id", type=str, default="BAAI/bge-m3")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--umls-cache", type=str, default="/home/winsen/medlight-graphrag/data/cache/umls_cache.sqlite")
    parser.add_argument("--seed-umls-live", action="store_true", help="Allow live UTS API calls for uncached English UMLS terms")
    parser.add_argument("--hash-embedder", action="store_true", help="Use CPU hash embedder for quick dry-run testing")
    args = parser.parse_args()

    t0 = time.perf_counter()
    telemetry = TokenTelemetryMiddleware(run_name="build_tier2_id_corpus")
    docs = load_indonesian_documents(args.input_dir)
    print(f"[1/4] Loaded {len(docs):,} Indonesian clinical documents from {args.input_dir}", flush=True)

    umls = UMLSClient(cache_db_path=args.umls_cache, offline_mode=not args.seed_umls_live, telemetry=telemetry)
    print("[2/4] Seeding Indonesian clinical acronyms & phrases into local UMLS SQLite cache...", flush=True)
    seed_stats = seed_indonesian_umls_aliases(umls, allow_live_api=args.seed_umls_live)
    print(f"      UMLS ID alias stats: {seed_stats}", flush=True)

    # Split all documents into clean ClinicalChunk records (0 LLM calls)
    chunks: list[ClinicalChunk] = []
    seen_ids: set[str] = set()
    for doc in docs:
        doc_id = doc["doc_id"]
        parts = _split_indonesian_passage(doc["text"], max_chars=1600)
        for p_idx, p_text in enumerate(parts, start=1):
            h = hashlib.md5(f"{doc_id}|{p_idx}|{p_text[:120]}".encode("utf-8")).hexdigest()[:10]
            cid = f"T2_ID_{h}"
            if cid in seen_ids:
                continue
            seen_ids.add(cid)
            chunks.append(
                ClinicalChunk(
                    chunk_id=cid,
                    source_doc=doc_id,
                    tier=2,
                    section_header=f"Bagian {p_idx}" if len(parts) > 1 else "Ringkasan Klinis",
                    text=p_text,
                    token_count=count_tokens(p_text),
                )
            )
    print(f"[3/4] Prepared {len(chunks):,} Indonesian Tier-2 chunks; encoding with {args.model_id}...", flush=True)

    embedder = (
        DeterministicHashEmbedder(dimension=128, telemetry=telemetry)
        if args.hash_embedder
        else MultilingualClinicalEmbedder(model_id=args.model_id, batch_size=args.batch_size, telemetry=telemetry)
    )
    index = HybridVectorIndex(dimension=embedder.dimension, language="id")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    chunks_file = out_dir / "tier2_chunks.jsonl"

    encode_block = 2048
    with chunks_file.open("w", encoding="utf-8") as f_out:
        for start in range(0, len(chunks), encode_block):
            batch = chunks[start : start + encode_block]
            texts = [c.text for c in batch]
            vecs = embedder.encode_documents(texts, phase="indexing_embed")
            bm25_texts = [f"{c.source_doc} {c.section_header} {c.text}" for c in batch]
            index.add_batch([c.chunk_id for c in batch], vecs, texts=bm25_texts)
            for c in batch:
                f_out.write(c.model_dump_json() + "\n")
            done = min(start + encode_block, len(chunks))
            dt = time.perf_counter() - t0
            print(f"      Encoded & indexed {done:,}/{len(chunks):,} chunks ({done/max(dt,1e-3):.1f} chunk/s)", flush=True)

    index.save(out_dir, prefix="tier2")
    elapsed = time.perf_counter() - t0
    print(f"[4/4] Saved {len(chunks):,} Indonesian Tier-2 chunks (BGE-M3 + BM25-ID) -> {out_dir} in {elapsed:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
