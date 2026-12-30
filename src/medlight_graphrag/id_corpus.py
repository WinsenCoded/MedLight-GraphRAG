"""
Phase-3 Indonesian Clinical Corpus Ingestion & Bilingual UMLS Cache Seeder.

Supports ingesting Indonesian medical guidelines & drug formularies (e.g., PNPK/PPK Kemenkes RI,
FORNAS/PIONAS BPOM, Indonesian medical journals) from `.pdf`, `.txt`, `.md`, and `.jsonl` files
into a persistent Tier-2 Multilingual Hybrid Index (`BAAI/bge-m3` + `BM25-ID`) and seeding
80+ Indonesian clinical terms & abbreviations into the local SQLite UMLS cache.
"""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path
from typing import Any

from medlight_graphrag.language import (
    INDONESIAN_CLINICAL_ABBREVIATIONS,
    INDONESIAN_CLINICAL_PHRASES,
)
from medlight_graphrag.umls_client import UMLSClient


def extract_text_from_pdf(pdf_path: Path) -> str:
    """Extract clean text from an Indonesian clinical guideline PDF (pypdf -> fitz -> pdftotext)."""
    try:
        from pypdf import PdfReader  # type: ignore

        reader = PdfReader(str(pdf_path))
        pages = [page.extract_text() or "" for page in reader.pages]
        text = "\n\n".join(p.strip() for p in pages if p.strip())
        if text:
            return text
    except Exception:
        pass

    try:
        import fitz  # type: ignore

        with fitz.open(str(pdf_path)) as doc:
            pages = [page.get_text("text") for page in doc]
        text = "\n\n".join(p.strip() for p in pages if p.strip())
        if text:
            return text
    except Exception:
        pass

    if shutil.which("pdftotext"):
        proc = subprocess.run(
            ["pdftotext", "-layout", str(pdf_path), "-"],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            return proc.stdout.strip()

    raise RuntimeError(
        f"Cannot extract text from PDF {pdf_path}. Install `pypdf` (`uv pip install pypdf`) or `pdftotext`."
    )


def load_indonesian_documents(input_path: str | Path) -> list[dict[str, str]]:
    """
    Recursively load Indonesian clinical documents from a file or directory.
    Supported formats: `.txt`, `.md`, `.pdf`, `.jsonl` (expects `text` and optional `doc_id`/`title`).
    """
    root = Path(input_path)
    if not root.exists():
        raise FileNotFoundError(f"Input path does not exist: {root}")

    files = [root] if root.is_file() else sorted(p for p in root.rglob("*") if p.is_file())
    docs: list[dict[str, str]] = []

    for fp in files:
        ext = fp.suffix.lower()
        if ext in (".txt", ".md"):
            text = fp.read_text(encoding="utf-8", errors="ignore").strip()
            if text:
                docs.append({"doc_id": fp.stem, "text": text})
        elif ext == ".pdf":
            text = extract_text_from_pdf(fp).strip()
            if text:
                docs.append({"doc_id": fp.stem, "text": text})
        elif ext == ".jsonl":
            with fp.open("r", encoding="utf-8") as f:
                for idx, line in enumerate(f, start=1):
                    if not line.strip():
                        continue
                    row: dict[str, Any] = json.loads(line)
                    text = str(row.get("text") or row.get("content") or "").strip()
                    if not text:
                        continue
                    doc_id = str(row.get("doc_id") or row.get("id") or row.get("title") or f"{fp.stem}_{idx}")
                    docs.append({"doc_id": doc_id, "text": text})

    return docs


def seed_indonesian_umls_aliases(umls: UMLSClient, allow_live_api: bool = False) -> dict[str, int]:
    """
    Populate `term_cache` in `umls_cache.sqlite` with Indonesian clinical acronyms & phrases
    by linking each Indonesian term to the UMLSConcept of its canonical English term.
    When `allow_live_api=False`, operates 100% offline against already-cached English CUIs!
    """
    prev_offline = umls.offline_mode
    if not allow_live_api:
        umls.offline_mode = True

    linked = 0
    missed = 0
    try:
        pairs: list[tuple[str, str]] = []
        for abbr, (id_full, en_term) in INDONESIAN_CLINICAL_ABBREVIATIONS.items():
            pairs.append((abbr, en_term))
            pairs.append((id_full, en_term))
        for id_phrase, en_term in INDONESIAN_CLINICAL_PHRASES.items():
            pairs.append((id_phrase, en_term))

        seen_norm: set[str] = set()
        for id_term, en_term in pairs:
            norm_id = umls._normalize_term(id_term)
            if not norm_id or norm_id in seen_norm:
                continue
            seen_norm.add(norm_id)
            concept = umls.lookup_term(en_term, fetch_relations=False)
            if concept is not None:
                umls.register_term_alias(id_term, concept)
                linked += 1
            else:
                missed += 1
    finally:
        umls.offline_mode = prev_offline

    return {"linked_aliases": linked, "unmatched_en_terms": missed, "total_checked": linked + missed}
