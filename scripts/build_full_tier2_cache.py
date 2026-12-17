"""
Build 100% FULL Expanded Tier-2 Medical RepoGraph Disk Cache:
  - MedRAG/textbooks       : 125,847 chunks (100% of 18 authoritative USMLE medical textbooks; REUSED if present)
  - HanyangMed/statpearls  : ~301,202 Parquet chunks (100% NCBI Bookshelf StatPearls clinical monographs)
    [Automatic fallback -> epfl-llm/guidelines (WHO/CDC/NICE/CMA/WikiDoc Clinical Practice Guidelines)]
  - TOTAL                  : ~427,049 authoritative clinical passages (~2.6 GB float32 vectors, loads in ~3-5s!)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path
from typing import Any

from datasets import load_dataset

from medlight_graphrag.embeddings import EnsembleClinicalEmbedder
from medlight_graphrag.hybrid_index import HybridVectorIndex
from medlight_graphrag.schemas import ClinicalChunk
from medlight_graphrag.telemetry import TokenTelemetryMiddleware, count_tokens

CORPUS_CANDIDATES: dict[str, list[tuple[str, str, str]]] = {
    "textbooks": [("MedRAG/textbooks", "train", "TB")],
    "statpearls": [
        ("HanyangMed/statpearls", "train", "SP"),
        ("epfl-llm/guidelines", "train", "GL"),
    ],
    "guidelines": [("epfl-llm/guidelines", "train", "GL")],
}


def _extract_row_fields(row: dict[str, Any], prefix: str, idx: int) -> tuple[str, str, str]:
    doc_id = str(row.get("id") or row.get("doc_id") or f"MedRAG_{prefix}_{idx}")
    title = str(row.get("title") or row.get("source") or f"Medical_{prefix}")
    content = ""
    for col in ("content", "contents", "clean_text", "text", "raw_text"):
        val = row.get(col)
        if val and str(val).strip():
            content = str(val).strip()
            break
    return doc_id, title, content


def _split_long_passage(text: str, max_chars: int = 1600) -> list[str]:
    """Split long clinical guideline articles into ~250-350 word passages while preserving paragraphs."""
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


def _load_first_working_dataset(candidates: list[tuple[str, str, str]]) -> tuple[Any, str, str]:
    last_err: Exception | None = None
    for hf_id, split, prefix in candidates:
        try:
            print(f"[LOAD] Trying {hf_id} (split={split})...", flush=True)
            ds = load_dataset(hf_id, split=split)
            if len(ds) > 0:
                print(f"       Loaded {hf_id}: {len(ds):,} raw records!", flush=True)
                return ds, hf_id, prefix
        except Exception as exc:
            print(f"[WARN] Could not load {hf_id}: {exc}", flush=True)
            last_err = exc
    raise RuntimeError(f"All dataset candidates failed: {candidates}. Last error: {last_err}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build 100% Full Expanded Tier-2 Medical Corpus Cache")
    parser.add_argument("--out-dir", type=str, default="data/cache/tier2_expanded")
    parser.add_argument(
        "--corpora",
        nargs="+",
        default=["textbooks", "statpearls"],
        choices=list(CORPUS_CANDIDATES.keys()),
        help="Tier-2 medical corpora to combine (default: textbooks + statpearls/guidelines)",
    )
    parser.add_argument(
        "--reuse-textbooks-dir",
        type=str,
        default="data/cache/tier2_full",
        help="Optional existing textbooks cache dir to reuse vectors without re-embedding",
    )
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--max-chunks-per-corpus", type=int, default=0, help="0 = ALL 100% chunks")
    args = parser.parse_args()

    t0 = time.perf_counter()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    telemetry = TokenTelemetryMiddleware(run_name="build_expanded_tier2_cache")
    embedder = EnsembleClinicalEmbedder(batch_size=args.batch_size, telemetry=telemetry)
    index = HybridVectorIndex(dimension=embedder.dimension)

    chunks_out = out_dir / "tier2_chunks.jsonl"
    seen_cids: set[str] = set()
    counts_by_corpus: dict[str, int] = {}
    sources_used: dict[str, str] = {}

    with chunks_out.open("w", encoding="utf-8") as f_chunks:
        for corpus_key in args.corpora:
            # Fast path: reuse already-embedded 125,847 MedRAG/textbooks vectors from data/cache/tier2_full!
            reuse_dir = Path(args.reuse_textbooks_dir) if (corpus_key == "textbooks" and args.reuse_textbooks_dir) else None
            if (
                reuse_dir is not None
                and args.max_chunks_per_corpus <= 0
                and (reuse_dir / "tier2_vectors.npy").exists()
                and (reuse_dir / "tier2_chunks.jsonl").exists()
                and (reuse_dir / "tier2_meta.json").exists()
            ):
                print(f"[REUSE] Loading pre-embedded MedRAG/textbooks directly from {reuse_dir} (0 GPU time)...", flush=True)
                old_idx = HybridVectorIndex.load(reuse_dir, prefix="tier2")
                reused_n = 0
                chunk_map: dict[str, ClinicalChunk] = {}
                with (reuse_dir / "tier2_chunks.jsonl").open("r", encoding="utf-8") as f_old:
                    for line in f_old:
                        if line.strip():
                            c = ClinicalChunk(**json.loads(line))
                            chunk_map[c.chunk_id] = c
                if old_idx._matrix is not None:
                    for pos, cid in enumerate(old_idx.ids):
                        c = chunk_map.get(cid)
                        if c is None or cid in seen_cids:
                            continue
                        seen_cids.add(cid)
                        f_chunks.write(c.model_dump_json() + "\n")
                        index.upsert(cid, old_idx._matrix[pos], text=f"{c.section_header} {c.text}")
                        reused_n += 1
                counts_by_corpus[corpus_key] = reused_n
                sources_used[corpus_key] = "MedRAG/textbooks (reused)"
                print(f"        Reused {reused_n:,} textbook chunks in {time.perf_counter() - t0:.1f}s!", flush=True)
                continue

            ds, hf_id, prefix = _load_first_working_dataset(CORPUS_CANDIDATES[corpus_key])
            sources_used[corpus_key] = hf_id
            total_rows = len(ds)
            chunk_limit = args.max_chunks_per_corpus if args.max_chunks_per_corpus > 0 else 10**9

            chunk_step = 4096
            added_this = 0
            for start in range(0, total_rows, chunk_step):
                if added_this >= chunk_limit:
                    break
                end = min(start + chunk_step, total_rows)
                sub = ds.select(range(start, end))

                batch_ids: list[str] = []
                batch_texts: list[str] = []
                batch_bm25_texts: list[str] = []

                for offset, row in enumerate(sub):
                    if added_this >= chunk_limit:
                        break
                    idx = start + offset
                    doc_id, title, content = _extract_row_fields(row, prefix, idx)
                    if not content:
                        continue
                    for sub_i, passage in enumerate(_split_long_passage(content)):
                        if added_this >= chunk_limit:
                            break
                        h = hashlib.md5(f"2:{prefix}:{doc_id}:{idx}:{sub_i}".encode("utf-8")).hexdigest()[:12]
                        cid = f"T2_{prefix}_{h}"
                        if cid in seen_cids:
                            continue
                        seen_cids.add(cid)
                        chunk = ClinicalChunk(
                            chunk_id=cid,
                            source_doc=doc_id,
                            tier=2,
                            section_header=title,
                            text=passage,
                            token_count=count_tokens(passage),
                        )
                        f_chunks.write(chunk.model_dump_json() + "\n")
                        batch_ids.append(cid)
                        batch_texts.append(passage)
                        batch_bm25_texts.append(f"{title} {passage}")
                        added_this += 1

                if batch_ids:
                    # Embed in safe sub-batches of 4096 to keep peak RAM smooth
                    for b0 in range(0, len(batch_ids), 4096):
                        b1 = min(b0 + 4096, len(batch_ids))
                        vecs = embedder.encode_documents(batch_texts[b0:b1], phase="indexing_embed")
                        index.add_batch(batch_ids[b0:b1], vecs, texts=batch_bm25_texts[b0:b1])

                elapsed = time.perf_counter() - t0
                print(
                    f"       [{corpus_key}:{hf_id}] Rows {end:,}/{total_rows:,} | chunks={added_this:,} | elapsed={elapsed:.1f}s",
                    flush=True,
                )
            counts_by_corpus[corpus_key] = added_this

    print(f"[SAVE] Persisting Hybrid FAISS+BM25 index ({len(index):,} chunks) to {out_dir}...", flush=True)
    index.save(out_dir, prefix="tier2")
    meta = {
        "total_chunks": len(index),
        "corpora": counts_by_corpus,
        "sources": sources_used,
        "dimension": embedder.dimension,
        "embedder": embedder.model_label,
        "build_seconds": round(time.perf_counter() - t0, 2),
    }
    (out_dir / "cache_info.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"DONE! 100% Full Expanded Tier-2 Medical Corpus Cache ready: {json.dumps(meta)}", flush=True)


if __name__ == "__main__":
    main()
