"""Zero-LLM Embedding-Based Clinical Semantic Chunker (replaces MedGraphRAG's costly LLM chunking)."""

from __future__ import annotations

import hashlib
import re
from typing import Literal

import numpy as np

from medlight_graphrag.embeddings import BaseEmbedder
from medlight_graphrag.schemas import ClinicalChunk
from medlight_graphrag.telemetry import count_tokens

CLINICAL_SECTION_PATTERN = re.compile(
    r"^(?:#{1,4}\s*)?"
    r"(Chief Complaint|History of Present Illness|HPI|Past Medical History|PMH|Medications|"
    r"Allergies|Physical Examination|Physical Exam|Laboratory Findings|Labs|Imaging|"
    r"Pathophysiology|Etiology|Epidemiology|Clinical Presentation|Symptoms|"
    r"Differential Diagnosis|Diagnosis|Diagnostic Evaluation|Assessment(?: and Plan)?|"
    r"Treatment|Management|Pharmacotherapy|Contraindications|Adverse Effects|"
    r"Complications|Prognosis|Follow-up|Conclusion|Summary)\s*:?\s*$",
    flags=re.IGNORECASE,
)

SENTENCE_SPLIT_PATTERN = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9])")


class ClinicalSemanticChunker:
    """
    Hybrid Static-Semantic Clinical Chunker requiring ZERO LLM calls:
    1. Respects clinical section headers (HPI, Diagnosis, Treatment, Contraindications, etc.).
    2. Splits long sections at semantic cosine-similarity valleys computed via EnsembleClinicalEmbedder.
    3. Enforces [min_tokens, max_tokens] bounds so downstream LightRAG extraction stays token-efficient.
    """

    def __init__(
        self,
        embedder: BaseEmbedder,
        min_tokens: int = 80,
        max_tokens: int = 512,
        similarity_drop_percentile: float = 20.0,
    ) -> None:
        self.embedder = embedder
        self.min_tokens = min_tokens
        self.max_tokens = max_tokens
        self.similarity_drop_percentile = similarity_drop_percentile

    def _split_into_sections(self, text: str) -> list[tuple[str, str]]:
        sections: list[tuple[str, str]] = []
        current_header = "General"
        buffer: list[str] = []

        for raw_line in text.splitlines():
            line = raw_line.strip()
            if not line:
                continue
            match = CLINICAL_SECTION_PATTERN.match(line)
            if match:
                if buffer:
                    sections.append((current_header, " ".join(buffer)))
                    buffer = []
                current_header = match.group(1).strip()
            else:
                buffer.append(line)

        if buffer:
            sections.append((current_header, " ".join(buffer)))
        return sections or [("General", text.strip())]

    def _split_sentences(self, text: str) -> list[str]:
        parts = [s.strip() for s in SENTENCE_SPLIT_PATTERN.split(text.strip()) if s.strip()]
        return parts or [text.strip()]

    def chunk_document(
        self,
        text: str,
        source_doc: str,
        tier: Literal[1, 2, 3] = 1,
        doc_prefix: str | None = None,
    ) -> list[ClinicalChunk]:
        if not text.strip():
            return []

        prefix = doc_prefix or hashlib.md5(f"{tier}:{source_doc}".encode("utf-8")).hexdigest()[:8]
        sections = self._split_into_sections(text)
        chunks: list[ClinicalChunk] = []
        chunk_counter = 0

        for header, sec_text in sections:
            sec_tokens = count_tokens(sec_text)
            if sec_tokens <= self.max_tokens:
                chunk_counter += 1
                chunks.append(
                    ClinicalChunk(
                        chunk_id=f"T{tier}_{prefix}_c{chunk_counter:04d}",
                        source_doc=source_doc,
                        tier=tier,
                        section_header=header,
                        text=sec_text,
                        token_count=sec_tokens,
                    )
                )
                continue

            sentences = self._split_sentences(sec_text)
            if len(sentences) <= 1:
                # Hard token window fallback for unpunctuated wall of text
                words = sec_text.split()
                step = max(40, int(self.max_tokens * 0.75))
                for i in range(0, len(words), step):
                    sub = " ".join(words[i : i + step])
                    chunk_counter += 1
                    chunks.append(
                        ClinicalChunk(
                            chunk_id=f"T{tier}_{prefix}_c{chunk_counter:04d}",
                            source_doc=source_doc,
                            tier=tier,
                            section_header=header,
                            text=sub,
                            token_count=count_tokens(sub),
                        )
                    )
                continue

            # Compute sentence embeddings (0 LLM tokens!) and cosine similarities between neighbors
            embs = self.embedder.encode_documents(sentences, phase="chunking")
            sims = np.sum(embs[:-1] * embs[1:], axis=1)
            threshold = float(np.percentile(sims, self.similarity_drop_percentile)) if len(sims) > 0 else -1.0

            cur_sents: list[str] = [sentences[0]]
            cur_toks = count_tokens(sentences[0])

            for idx in range(1, len(sentences)):
                sent = sentences[idx]
                sent_toks = count_tokens(sent)
                is_semantic_drop = float(sims[idx - 1]) <= threshold
                would_overflow = (cur_toks + sent_toks) > self.max_tokens

                if (is_semantic_drop and cur_toks >= self.min_tokens) or would_overflow:
                    chunk_text = " ".join(cur_sents)
                    chunk_counter += 1
                    chunks.append(
                        ClinicalChunk(
                            chunk_id=f"T{tier}_{prefix}_c{chunk_counter:04d}",
                            source_doc=source_doc,
                            tier=tier,
                            section_header=header,
                            text=chunk_text,
                            token_count=count_tokens(chunk_text),
                        )
                    )
                    cur_sents = [sent]
                    cur_toks = sent_toks
                else:
                    cur_sents.append(sent)
                    cur_toks += sent_toks

            if cur_sents:
                chunk_text = " ".join(cur_sents)
                chunk_counter += 1
                chunks.append(
                    ClinicalChunk(
                        chunk_id=f"T{tier}_{prefix}_c{chunk_counter:04d}",
                        source_doc=source_doc,
                        tier=tier,
                        section_header=header,
                        text=chunk_text,
                        token_count=count_tokens(chunk_text),
                    )
                )

        return chunks
