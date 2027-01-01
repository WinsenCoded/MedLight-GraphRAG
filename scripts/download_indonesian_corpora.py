"""
Download and Curate Open-Access Indonesian Medical Benchmarks & Tier-2 Knowledge Corpora
into isolated `data_id/` (zero impact on English `data/`).

Outputs:
  1. `data_id/benchmarks/global_mmlu_med_id.jsonl`
     Exact Indonesian counterpart of MMLU-Med (6 medical subjects from CohereForAI/Global-MMLU `id`:
     anatomy, clinical_knowledge, college_biology, college_medicine, medical_genetics, professional_medicine).
  2. `data_id/corpora/pnpk_ppk_seed_id.jsonl`
     Curated Indonesian clinical guideline seed summaries (PNPK/PPK Kemenkes).
  3. `data_id/corpora/alodokter_doctor_corpus.jsonl`
     Up to `--max-alodokter-corpus` curated Indonesian doctor-answered clinical articles from
     `agufsamudra/alodokter-qna` (strictly disjoint from the held-out evaluation split!).
  4. `data_id/benchmarks/alodokter_longform_200_id.jsonl`
     200 strictly held-out Indonesian long-form clinical QA items with doctor gold reference answers
     for `P5_CLINICAL_JUDGE_ID` evaluation.
  5. `data_id/corpora/ncd_indonesian_qa.jsonl`
     Indonesian Non-Communicable Disease medical QA from `IndoHealth-NLP/NCD_Instruct-Tuning_Medical_QA_Indonesian`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

from datasets import load_dataset

MMLU_MED_SUBJECTS = frozenset(
    {
        "anatomy",
        "clinical_knowledge",
        "college_biology",
        "college_medicine",
        "medical_genetics",
        "professional_medicine",
    }
)


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def download_global_mmlu_med_id(out_path: Path) -> int:
    print("[1/3] Downloading CohereForAI/Global-MMLU (id) — 6 medical subjects...", flush=True)
    ds = load_dataset("CohereForAI/Global-MMLU", name="id", split="test")
    rows: list[dict[str, Any]] = []
    for idx, item in enumerate(ds):
        subj = str(item.get("subject", "")).strip().lower()
        if subj not in MMLU_MED_SUBJECTS:
            continue
        q = str(item.get("question", "")).strip()
        opt_a = str(item.get("option_a", "")).strip()
        opt_b = str(item.get("option_b", "")).strip()
        opt_c = str(item.get("option_c", "")).strip()
        opt_d = str(item.get("option_d", "")).strip()
        ans = str(item.get("answer", "")).strip().upper()
        if not q or ans not in {"A", "B", "C", "D"}:
            continue
        full_q = f"{q}\nA. {opt_a}\nB. {opt_b}\nC. {opt_c}\nD. {opt_d}"
        rows.append(
            {
                "item_id": f"global_mmlu_med_id_{idx:05d}",
                "subject": subj,
                "task_type": "mcq",
                "question": full_q,
                "options": {"A": opt_a, "B": opt_b, "C": opt_c, "D": opt_d},
                "gold_answer": ans,
                "language": "id",
            }
        )
    _write_jsonl(out_path, rows)
    print(f"      Saved {len(rows)} Global-MMLU-Med (ID) questions -> {out_path}", flush=True)
    return len(rows)


def download_alodokter_corpus_and_eval(
    corpus_out: Path,
    eval_out: Path,
    max_corpus: int = 25000,
    n_eval: int = 200,
) -> tuple[int, int]:
    print(f"[2/3] Streaming agufsamudra/alodokter-qna (corpus={max_corpus:,}, held-out eval={n_eval})...", flush=True)
    ds = load_dataset("agufsamudra/alodokter-qna", split="train", streaming=True)
    corpus_rows: list[dict[str, Any]] = []
    eval_rows: list[dict[str, Any]] = []
    seen_hashes: set[str] = set()

    for idx, item in enumerate(ds):
        title = str(item.get("title") or item.get("judul") or "").strip()
        question = str(item.get("question") or item.get("pertanyaan") or "").strip()
        answer = str(item.get("answer") or item.get("jawaban") or "").strip()
        doctor = str(item.get("doctor") or item.get("dokter") or "Dokter Alodokter").strip()
        topic = str(item.get("topic") or item.get("kategori") or item.get("tag") or "Umum").strip()

        if len(question) < 40 or len(answer) < 180:
            continue
        sig = hashlib.md5(f"{title}|{question[:120]}".encode("utf-8")).hexdigest()
        if sig in seen_hashes:
            continue
        seen_hashes.add(sig)

        # Deterministic 0-leakage split: first `n_eval` rich clinical QAs go to held-out benchmark,
        # subsequent unique doctor-verified QAs go to Tier-2 Indonesian reference corpus.
        if len(eval_rows) < n_eval and len(answer) >= 350 and len(question) <= 900:
            eval_rows.append(
                {
                    "item_id": f"alodokter_eval_id_{len(eval_rows)+1:04d}",
                    "task_type": "long_form",
                    "topic": topic,
                    "title": title,
                    "question": f"{title}: {question}" if title and title.lower() not in question.lower() else question,
                    "gold_answer": answer,
                    "doctor": doctor,
                    "language": "id",
                }
            )
            continue

        if len(corpus_rows) < max_corpus:
            doc_text = (
                f"Topik Klinis ({topic}) — {title}\n"
                f"Keluhan/Pertanyaan Pasien: {question[:600]}\n"
                f"Penjelasan Medis ({doctor}): {answer[:2200]}"
            )
            corpus_rows.append(
                {
                    "doc_id": f"Alodokter_{topic[:24].replace(' ', '_')}_{len(corpus_rows)+1:05d}",
                    "topic": topic,
                    "doctor": doctor,
                    "text": doc_text,
                }
            )

        if len(eval_rows) >= n_eval and len(corpus_rows) >= max_corpus:
            break

    _write_jsonl(eval_out, eval_rows)
    _write_jsonl(corpus_out, corpus_rows)
    print(f"      Saved {len(corpus_rows):,} Alodokter doctor corpus docs -> {corpus_out}", flush=True)
    print(f"      Saved {len(eval_rows):,} held-out Alodokter Long-Form QA items -> {eval_out}", flush=True)
    return len(corpus_rows), len(eval_rows)


def download_ncd_indonesian_corpus(out_path: Path) -> int:
    print("[3/3] Downloading IndoHealth-NLP/NCD_Instruct-Tuning_Medical_QA_Indonesian...", flush=True)
    ds = load_dataset("IndoHealth-NLP/NCD_Instruct-Tuning_Medical_QA_Indonesian", split="train")
    rows: list[dict[str, Any]] = []
    for idx, item in enumerate(ds):
        q = str(item.get("instruction") or item.get("question") or item.get("input") or "").strip()
        inp = str(item.get("input") or "").strip()
        ans = str(item.get("output") or item.get("answer") or "").strip()
        if not ans or len(ans) < 60:
            continue
        q_full = f"{q} {inp}".strip() if inp and inp != q else q
        rows.append(
            {
                "doc_id": f"IndoHealth_NCD_{idx+1:05d}",
                "text": f"Penyakit Tidak Menular (PTM) — {q_full}\nPenjelasan Klinis: {ans}",
            }
        )
    _write_jsonl(out_path, rows)
    print(f"      Saved {len(rows):,} IndoHealth NCD corpus docs -> {out_path}", flush=True)
    return len(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Download open-access Indonesian medical corpora & benchmarks")
    parser.add_argument("--out-root", type=str, default="data_id")
    parser.add_argument("--max-alodokter-corpus", type=int, default=20000)
    parser.add_argument("--n-alodokter-eval", type=int, default=200)
    args = parser.parse_args()

    root = Path(args.out_root)
    n_mmlu = download_global_mmlu_med_id(root / "benchmarks" / "global_mmlu_med_id.jsonl")
    n_alo_c, n_alo_e = download_alodokter_corpus_and_eval(
        root / "corpora" / "alodokter_doctor_corpus.jsonl",
        root / "benchmarks" / "alodokter_longform_200_id.jsonl",
        max_corpus=args.max_alodokter_corpus,
        n_eval=args.n_alodokter_eval,
    )
    n_ncd = download_ncd_indonesian_corpus(root / "corpora" / "ncd_indonesian_qa.jsonl")

    # Also copy curated PNPK/PPK guideline summaries so Tier-2 ID always includes Kemenkes guidance
    from scripts.eval_indonesian_live import INDONESIAN_CLINICAL_GUIDELINES_TIER2

    _write_jsonl(root / "corpora" / "pnpk_ppk_kemenkes_seed.jsonl", INDONESIAN_CLINICAL_GUIDELINES_TIER2)

    manifest = {
        "global_mmlu_med_id_questions": n_mmlu,
        "alodokter_longform_eval_questions": n_alo_e,
        "alodokter_doctor_corpus_docs": n_alo_c,
        "ncd_indonesian_corpus_docs": n_ncd,
        "pnpk_ppk_seed_docs": len(INDONESIAN_CLINICAL_GUIDELINES_TIER2),
    }
    (root / "manifest_id.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nDONE! Indonesian data manifest -> {root / 'manifest_id.json'}:\n{json.dumps(manifest, indent=2)}")


if __name__ == "__main__":
    main()
