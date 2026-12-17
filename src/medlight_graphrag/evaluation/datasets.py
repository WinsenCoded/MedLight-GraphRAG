"""Unified Medical Benchmark & Textbook Corpus Loader (MedQA, PubMedQA, MedMCQA, BioASQ, HealthFC)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass
class BenchmarkItem:
    item_id: str
    dataset: str
    task_type: str  # mcq | yes_no_maybe | fact_check | long_form
    question: str
    gold_answer: str
    context_docs: list[dict[str, str]]


def load_smoke_corpus_and_queries() -> tuple[list[dict[str, str]], list[dict[str, str]], list[BenchmarkItem]]:
    """Built-in offline clinical corpus + queries for rapid unit/smoke validation without downloads."""
    tier2_textbooks = [
        {
            "doc_id": "StatPearls_ACS",
            "text": (
                "Pathophysiology\nAcute Myocardial Infarction (MI) results from coronary plaque rupture leading to "
                "thrombus formation and myocardial necrosis. Elevated cardiac troponin I or T confirms myocardial injury.\n"
                "Management\nImmediate aspirin 325 mg chewed, P2Y12 inhibitor, anticoagulation, and urgent PCI are "
                "first-line management for STEMI.\n"
                "Contraindications\nNitrates such as nitroglycerin are strictly contraindicated in patients who took "
                "phosphodiesterase-5 inhibitors (sildenafil) within 24 hours or in right ventricular infarction due to severe hypotension."
            ),
        },
        {
            "doc_id": "StatPearls_Metformin",
            "text": (
                "Pharmacotherapy\nMetformin is first-line pharmacologic therapy for Type 2 Diabetes Mellitus, reducing "
                "hepatic gluconeogenesis and improving insulin sensitivity.\n"
                "Contraindications\nMetformin is contraindicated in severe renal impairment (eGFR < 30 mL/min/1.73 m2) "
                "due to elevated risk of metformin-associated lactic acidosis."
            ),
        },
    ]

    tier1_cases = [
        {
            "doc_id": "Case_001",
            "text": (
                "Chief Complaint\nA 62-year-old male presents with crushing substernal chest pain radiating to the left arm.\n"
                "Labs\nHigh-sensitivity Troponin I is markedly elevated at 4.8 ng/mL; ECG shows ST-elevation in leads II, III, aVF.\n"
                "Medications\nPatient reports taking sildenafil 50 mg 6 hours ago. Heart attack (MI) of the inferior wall is diagnosed."
            ),
        },
        {
            "doc_id": "Case_002",
            "text": (
                "History of Present Illness\nA 58-year-old female with Type 2 Diabetes Mellitus presents for medication review.\n"
                "Labs\nSerum creatinine is 2.9 mg/dL with eGFR 22 mL/min/1.73 m2 and HbA1c 8.4%.\n"
                "Assessment\nCurrent metformin therapy must be discontinued due to severe chronic kidney disease and risk of lactic acidosis."
            ),
        },
    ]

    queries = [
        BenchmarkItem(
            item_id="smoke_01",
            dataset="smoke_medqa",
            task_type="mcq",
            question=(
                "A 62-year-old male presents with inferior ST-elevation MI after taking sildenafil 6 hours ago. "
                "Which medication is strictly contraindicated?\n"
                "A. Aspirin\nB. Nitroglycerin\nC. Heparin\nD. Atorvastatin"
            ),
            gold_answer="B",
            context_docs=tier1_cases[:1],
        ),
        BenchmarkItem(
            item_id="smoke_02",
            dataset="smoke_pubmedqa",
            task_type="yes_no_maybe",
            question="Should metformin be continued in a patient with Type 2 Diabetes Mellitus whose eGFR is 22 mL/min/1.73 m2?",
            gold_answer="NO",
            context_docs=tier1_cases[1:],
        ),
    ]
    return tier2_textbooks, tier1_cases, queries


MMLU_MEDICAL_SUBJECTS = [
    "anatomy",
    "clinical_knowledge",
    "college_biology",
    "college_medicine",
    "medical_genetics",
    "professional_medicine",
]


def _limit_split(ds: Any, max_samples: int) -> Any:
    if max_samples <= 0 or max_samples >= len(ds):
        return ds
    return ds.select(range(max_samples))


def load_hf_benchmark(dataset_name: str, max_samples: int = 200) -> list[BenchmarkItem]:
    """Load standardized medical QA / fact-checking benchmarks directly from Hugging Face.

    Pass max_samples <= 0 to load 100% of the official evaluation split.
    Aligned with MedGraphRAG (ACL 2025) & MIRAGE/MedRAG:
      - medqa     : GBaker/MedQA-USMLE-4-options (test, 1,273 items)
      - pubmedqa  : qiaojin/PubMedQA pqa_labeled (train, 1,000 items)
      - medmcqa   : openlifescienceai/medmcqa (validation, 4,183 items)
      - mmlu_med  : cais/mmlu 6 medical subsets (test, 1,089 items)
      - healthfc  : ImperialCollegeLondon/health_fact (test, 1,235 items)
      - bioasq    : kroshan/BioASQ (validation, full split)
    """
    from datasets import load_dataset

    items: list[BenchmarkItem] = []

    if dataset_name == "medqa":
        ds = _limit_split(load_dataset("GBaker/MedQA-USMLE-4-options", split="test"), max_samples)
        for idx, row in enumerate(ds):
            opts = row.get("options", {})
            opt_text = "\n".join(f"{k}. {v}" for k, v in opts.items())
            items.append(
                BenchmarkItem(
                    item_id=f"medqa_{idx}",
                    dataset="medqa",
                    task_type="mcq",
                    question=f"{row['question']}\n{opt_text}",
                    gold_answer=str(row["answer_idx"]).strip().upper(),
                    context_docs=[],
                )
            )
    elif dataset_name == "pubmedqa":
        ds = _limit_split(load_dataset("qiaojin/PubMedQA", "pqa_labeled", split="train"), max_samples)
        for idx, row in enumerate(ds):
            ctxs = row.get("context", {}).get("contexts", [])
            doc_text = "\n".join(ctxs) if isinstance(ctxs, list) else str(ctxs)
            items.append(
                BenchmarkItem(
                    item_id=f"pubmedqa_{idx}",
                    dataset="pubmedqa",
                    task_type="yes_no_maybe",
                    question=str(row["question"]),
                    gold_answer=str(row["final_decision"]).strip().upper(),
                    context_docs=[{"doc_id": f"PubMed_{row.get('pubid', idx)}", "text": doc_text}],
                )
            )
    elif dataset_name == "medmcqa":
        ds = _limit_split(load_dataset("openlifescienceai/medmcqa", split="validation"), max_samples)
        letters = ["A", "B", "C", "D"]
        for idx, row in enumerate(ds):
            q = (
                f"{row['question']}\n"
                f"A. {row['opa']}\nB. {row['opb']}\nC. {row['opc']}\nD. {row['opd']}"
            )
            cop = int(row.get("cop", 0))
            gold = letters[cop] if 0 <= cop < 4 else "A"
            items.append(
                BenchmarkItem(
                    item_id=f"medmcqa_{idx}",
                    dataset="medmcqa",
                    task_type="mcq",
                    question=q,
                    gold_answer=gold,
                    context_docs=[],
                )
            )
    elif dataset_name == "mmlu_med":
        letters = ["A", "B", "C", "D"]
        global_idx = 0
        for subj in MMLU_MEDICAL_SUBJECTS:
            ds = load_dataset("cais/mmlu", subj, split="test")
            for row in ds:
                choices = row.get("choices", [])
                opt_text = "\n".join(f"{letters[i]}. {choices[i]}" for i in range(min(4, len(choices))))
                ans_idx = int(row.get("answer", 0))
                gold = letters[ans_idx] if 0 <= ans_idx < 4 else "A"
                items.append(
                    BenchmarkItem(
                        item_id=f"mmlu_med_{subj}_{global_idx}",
                        dataset="mmlu_med",
                        task_type="mcq",
                        question=f"[{subj.replace('_', ' ').title()}] {row['question']}\n{opt_text}",
                        gold_answer=gold,
                        context_docs=[],
                    )
                )
                global_idx += 1
                if max_samples > 0 and len(items) >= max_samples:
                    return items
    elif dataset_name == "healthfc":
        ds = _limit_split(
            load_dataset("ImperialCollegeLondon/health_fact", revision="refs/convert/parquet", split="test"),
            max_samples,
        )
        label_map = {0: "FALSE", 1: "MIXTURE", 2: "TRUE", 3: "UNPROVEN"}
        for idx, row in enumerate(ds):
            lbl = label_map.get(int(row.get("label", -1)), "UNPROVEN")
            items.append(
                BenchmarkItem(
                    item_id=f"healthfc_{idx}",
                    dataset="healthfc",
                    task_type="fact_check",
                    question=f"Verify the medical claim: {row['claim']}",
                    gold_answer=lbl,
                    context_docs=[{"doc_id": f"HealthFC_{idx}", "text": str(row.get("main_text", ""))}],
                )
            )
    elif dataset_name == "bioasq":
        ds = _limit_split(load_dataset("kroshan/BioASQ", split="validation"), max_samples)
        for idx, row in enumerate(ds):
            items.append(
                BenchmarkItem(
                    item_id=f"bioasq_{idx}",
                    dataset="bioasq",
                    task_type="long_form",
                    question=str(row.get("question", "")),
                    gold_answer=str(row.get("answer", row.get("ideal_answer", ""))),
                    context_docs=[{"doc_id": f"BioASQ_{idx}", "text": str(row.get("text", ""))}] if row.get("text") else [],
                )
            )
    else:
        raise ValueError(f"Unsupported dataset: {dataset_name}")

    return items


def load_tier2_textbooks_hf(max_chunks: int = 12000) -> list[dict[str, str]]:
    """
    Load authoritative medical textbooks (MedRAG/textbooks) with STRATIFIED multi-book sampling
    so Internal Medicine, Pharmacology, Pathology, Pediatrics, Surgery, Immunology, OB/GYN, etc.
    are ALL represented (rather than only the first book Gray's Anatomy!).
    """
    from collections import defaultdict
    from datasets import load_dataset

    ds = load_dataset("MedRAG/textbooks", split="train")
    total = len(ds)
    if max_chunks >= total:
        return [
            {
                "doc_id": str(row.get("id", f"MedRAG_TB_{idx}")),
                "text": f"{row.get('title', '')}\n{row.get('content', row.get('contents', ''))}",
            }
            for idx, row in enumerate(ds)
        ]

    # Group indices by textbook title (e.g., InternalMed_Harrison, Pharmacology_Katzung, Pathoma, etc.)
    by_book: dict[str, list[int]] = defaultdict(list)
    key_col = "title" if "title" in ds.column_names else ("id" if "id" in ds.column_names else ds.column_names[0])
    titles = ds[key_col]
    for idx, title in enumerate(titles):
        book_key = str(title or "unknown").split("_")[0]
        by_book[book_key].append(idx)

    n_books = max(len(by_book), 1)
    per_book = max(1, max_chunks // n_books)
    selected_indices: list[int] = []

    for book_indices in by_book.values():
        if len(book_indices) <= per_book:
            selected_indices.extend(book_indices)
        else:
            step = len(book_indices) / per_book
            selected_indices.extend(book_indices[int(i * step)] for i in range(per_book))

    selected_indices = sorted(selected_indices)[:max_chunks]
    sub = ds.select(selected_indices)
    return [
        {
            "doc_id": str(row.get("id", f"MedRAG_TB_{idx}")),
            "text": f"{row.get('title', '')}\n{row.get('content', row.get('contents', ''))}",
        }
        for idx, row in enumerate(sub)
    ]
