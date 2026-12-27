"""
Zero-Dependency Hybrid Dense + BM25 (Reciprocal Rank Fusion) Index with Disk Persistence.

Designed for biomedical & clinical retrieval on HPC:
- Preserves exact biomedical tokens (gene symbols like JAK2/BRCA1, drug names, lab codes, CUIs) via BM25.
- Combines BM25 lexical ranking with L2-normalized Dense embeddings (MedCPT + SapBERT) via RRF (k=60).
- Supports fast FAISS IndexFlatIP acceleration when available + zero-copy NumPy save/load to disk.
"""

from __future__ import annotations

import heapq
import json
import math
import pickle
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np

try:
    import faiss  # type: ignore
except ImportError:  # pragma: no cover
    faiss = None

_BIOMED_TOKEN_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9\-/]*")
_STOPWORDS = frozenset(
    {
        "the", "a", "an", "and", "or", "of", "to", "in", "on", "for", "with", "by", "at", "from",
        "is", "are", "was", "were", "be", "been", "being", "that", "this", "these", "those",
        "as", "it", "its", "which", "who", "whom", "can", "may", "not", "but", "if", "into",
    }
)
_ID_STOPWORDS = frozenset(
    {
        "yang", "dan", "di", "ke", "dari", "pada", "untuk", "dengan", "adalah", "merupakan",
        "ini", "itu", "atau", "sebagai", "tersebut", "oleh", "dalam", "akan", "telah", "dapat",
        "bisa", "juga", "sudah", "belum", "karena", "namun", "tetapi", "sehingga", "agar",
        "bahwa", "antara", "saat", "bila", "jika", "apa", "apakah", "bagaimana", "mengapa",
        "serta", "secara", "lebih", "paling", "sangat", "hanya", "masih", "harus", "perlu",
    }
)


def tokenize_biomedical(text: str, language: str = "en") -> list[str]:
    """
    Tokenize preserving clinical codes (e.g. JAK2, IL-4, CYP2C19, ST-elevation, C0027051).
    When `language` is 'id' or 'auto', also filters Indonesian stopwords and deterministically
    appends bilingual expansions for Indonesian clinical acronyms (DBD, HT, GGK, PPOK, TBC, etc.)
    so BM25 matches both Indonesian and English clinical terminology with 0 LLM calls.
    """
    tokens = [t.lower() for t in _BIOMED_TOKEN_RE.findall(text)]
    if language in ("id", "auto"):
        from medlight_graphrag.language import INDONESIAN_CLINICAL_ABBREVIATIONS, expand_indonesian_terms

        stop = _STOPWORDS | _ID_STOPWORDS
        filtered = [t for t in tokens if len(t) > 1 and t not in stop]
        # Deterministic bilingual acronym expansion for Indonesian clinical BM25 (deduplicated so
        # generic words like "disease" or "chronic" never overpower exact clinical terms)
        extra_phrases: list[str] = []
        for tok in list(filtered):
            if tok in INDONESIAN_CLINICAL_ABBREVIATIONS:
                id_full, en_full = INDONESIAN_CLINICAL_ABBREVIATIONS[tok]
                extra_phrases.append(id_full)
                extra_phrases.append(en_full)
        extra_phrases.extend(expand_indonesian_terms(text))
        seen_extra: set[str] = set(filtered)
        for phrase in extra_phrases:
            for et in _BIOMED_TOKEN_RE.findall(phrase.lower()):
                if len(et) > 1 and et not in stop and et not in seen_extra:
                    filtered.append(et)
                    seen_extra.add(et)
        return filtered

    return [t for t in tokens if len(t) > 1 and t not in _STOPWORDS]


class HybridVectorIndex:
    """
    Drop-in upgrade over InMemoryVectorIndex supporting:
    1. Pure Dense cosine search (FAISS IndexFlatIP or NumPy BLAS)
    2. Pure BM25 lexical search (Okapi BM25, k1=1.5, b=0.75)
    3. Hybrid Reciprocal Rank Fusion (RRF): fuses Dense + BM25 with 0 LLM tokens!
    4. Full save() / load() persistence for 125K+ Tier-2 textbooks & Tier-1 graph snapshots.
    """

    def __init__(self, dimension: int, k1: float = 1.5, b: float = 0.75, language: str = "en") -> None:
        self.dimension = dimension
        self.k1 = k1
        self.b = b
        self.language = language

        self.ids: list[str] = []
        self._id_to_pos: dict[str, int] = {}
        self._vectors: list[np.ndarray] = []
        self._matrix: np.ndarray | None = None
        self._faiss_index: Any = None
        self._dirty: bool = False

        # Lightweight inverted index for Okapi BM25
        self._doc_lens: list[int] = []
        self._postings: dict[str, dict[int, int]] = defaultdict(dict)
        self._total_len: int = 0

    def upsert(self, item_id: str, vector: np.ndarray, text: str | None = None) -> None:
        vec = np.asarray(vector, dtype=np.float32).reshape(-1)
        norm = float(np.linalg.norm(vec))
        if norm > 0:
            vec = vec / norm

        if item_id in self._id_to_pos:
            pos = self._id_to_pos[item_id]
            self._vectors[pos] = vec
            if text is not None:
                self._update_bm25_doc(pos, text, is_replace=True)
        else:
            pos = len(self.ids)
            self._id_to_pos[item_id] = pos
            self.ids.append(item_id)
            self._vectors.append(vec)
            self._doc_lens.append(0)
            if text is not None:
                self._update_bm25_doc(pos, text, is_replace=False)
        self._dirty = True

    def add_batch(self, item_ids: list[str], vectors: np.ndarray, texts: list[str] | None = None) -> None:
        """Fast vectorized batch insertion for 125K+ Tier-2 medical textbook chunks."""
        if not item_ids:
            return
        mat = np.asarray(vectors, dtype=np.float32)
        norms = np.linalg.norm(mat, axis=1, keepdims=True)
        norms = np.where(norms == 0.0, 1.0, norms)
        mat = mat / norms
        for i, item_id in enumerate(item_ids):
            txt = texts[i] if texts is not None else None
            self.upsert(item_id, mat[i], text=txt)

    def _update_bm25_doc(self, pos: int, text: str, is_replace: bool) -> None:
        if is_replace and self._doc_lens[pos] > 0:
            self._total_len -= self._doc_lens[pos]
            # Remove stale postings lazily only when replacing an existing doc
            for term_map in self._postings.values():
                term_map.pop(pos, None)
        toks = tokenize_biomedical(text, language=self.language)
        tf = Counter(toks)
        self._doc_lens[pos] = len(toks)
        self._total_len += len(toks)
        for term, freq in tf.items():
            self._postings[term][pos] = freq

    def _rebuild_dense(self) -> None:
        if not self._dirty:
            return
        if self._vectors:
            self._matrix = np.stack(self._vectors, axis=0).astype(np.float32)
            if faiss is not None and len(self.ids) >= 256:
                idx = faiss.IndexFlatIP(self.dimension)
                idx.add(self._matrix)
                self._faiss_index = idx
            else:
                self._faiss_index = None
        else:
            self._matrix = np.zeros((0, self.dimension), dtype=np.float32)
            self._faiss_index = None
        self._dirty = False

    def search_dense(self, query_vec: np.ndarray, top_k: int = 10) -> list[tuple[str, float]]:
        self._rebuild_dense()
        if self._matrix is None or self._matrix.shape[0] == 0:
            return []
        q = np.asarray(query_vec, dtype=np.float32).reshape(-1)
        norm = float(np.linalg.norm(q))
        if norm > 0:
            q = q / norm
        k = min(top_k, len(self.ids))
        if self._faiss_index is not None:
            scores, indices = self._faiss_index.search(q.reshape(1, -1), k)
            return [
                (self.ids[int(idx)], float(sc))
                for idx, sc in zip(indices[0], scores[0])
                if 0 <= int(idx) < len(self.ids)
            ]
        scores = self._matrix @ q
        top_idx = np.argpartition(-scores, k - 1)[:k]
        top_idx = top_idx[np.argsort(-scores[top_idx])]
        return [(self.ids[int(i)], float(scores[int(i)])) for i in top_idx]

    def search_bm25(self, query_text: str, top_k: int = 10) -> list[tuple[str, float]]:
        n_docs = len(self.ids)
        if n_docs == 0 or self._total_len == 0 or not query_text.strip():
            return []
        q_terms = tokenize_biomedical(query_text, language=self.language)
        if not q_terms:
            return []
        avgdl = max(self._total_len / max(n_docs, 1), 1.0)
        doc_scores: dict[int, float] = defaultdict(float)

        for term in q_terms:
            postings = self._postings.get(term)
            if not postings:
                continue
            df = len(postings)
            # Skip ultra-high-frequency terms (>35% of corpus on 10K+ indexes) for <15ms BM25 over 427K chunks
            if n_docs >= 10000 and df > 0.35 * n_docs:
                continue
            idf = math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))
            for pos, tf in postings.items():
                dl = self._doc_lens[pos]
                denom = tf + self.k1 * (1.0 - self.b + self.b * (dl / avgdl))
                doc_scores[pos] += idf * (tf * (self.k1 + 1.0)) / max(denom, 1e-6)

        if not doc_scores:
            return []
        ranked = heapq.nlargest(top_k, doc_scores.items(), key=lambda kv: kv[1])
        return [(self.ids[pos], float(sc)) for pos, sc in ranked]

    def search(
        self,
        query_vec: np.ndarray,
        top_k: int = 10,
        query_text: str | None = None,
        rrf_k: int = 60,
        dense_weight: float = 0.65,
        bm25_weight: float = 0.35,
    ) -> list[tuple[str, float]]:
        """
        Backward-compatible search():
        - If query_text is None or BM25 index is empty -> pure Dense cosine search.
        - If query_text is provided AND BM25 index has texts -> Hybrid Dense + BM25 Reciprocal Rank Fusion!
        """
        if not query_text or self._total_len == 0:
            return self.search_dense(query_vec, top_k=top_k)

        pool_k = min(max(top_k * 3, 25), len(self.ids))
        dense_hits = self.search_dense(query_vec, top_k=pool_k)
        bm25_hits = self.search_bm25(query_text, top_k=pool_k)
        if not bm25_hits:
            return dense_hits[:top_k]

        fused: dict[str, float] = defaultdict(float)
        # Scale RRF into intuitive [0, 1] range while preserving exact rank order
        max_rrf = (dense_weight + bm25_weight) / (rrf_k + 1.0)
        for rank, (item_id, _) in enumerate(dense_hits, start=1):
            fused[item_id] += dense_weight / (rrf_k + rank)
        for rank, (item_id, _) in enumerate(bm25_hits, start=1):
            fused[item_id] += bm25_weight / (rrf_k + rank)

        ranked = sorted(fused.items(), key=lambda kv: kv[1], reverse=True)[:top_k]
        return [(item_id, round(score / max_rrf, 6)) for item_id, score in ranked]

    def save(self, directory: str | Path, prefix: str) -> None:
        out = Path(directory)
        out.mkdir(parents=True, exist_ok=True)
        self._rebuild_dense()
        mat = self._matrix if self._matrix is not None else np.zeros((0, self.dimension), dtype=np.float32)
        np.save(out / f"{prefix}_vectors.npy", mat)
        meta = {
            "dimension": self.dimension,
            "k1": self.k1,
            "b": self.b,
            "language": self.language,
            "ids": self.ids,
            "doc_lens": self._doc_lens,
            "total_len": self._total_len,
        }
        (out / f"{prefix}_meta.json").write_text(json.dumps(meta), encoding="utf-8")
        with (out / f"{prefix}_bm25.pkl").open("wb") as f:
            pickle.dump(dict(self._postings), f, protocol=pickle.HIGHEST_PROTOCOL)

    @classmethod
    def load(cls, directory: str | Path, prefix: str) -> "HybridVectorIndex":
        src = Path(directory)
        meta = json.loads((src / f"{prefix}_meta.json").read_text(encoding="utf-8"))
        inst = cls(
            dimension=int(meta["dimension"]),
            k1=float(meta["k1"]),
            b=float(meta["b"]),
            language=str(meta.get("language", "en")),
        )
        mat = np.ascontiguousarray(np.load(src / f"{prefix}_vectors.npy"), dtype=np.float32)
        inst.ids = list(meta["ids"])
        inst._id_to_pos = {item_id: i for i, item_id in enumerate(inst.ids)}
        inst._matrix = mat if mat.shape[0] > 0 else np.zeros((0, inst.dimension), dtype=np.float32)
        # Keep lightweight row views only if incremental upserts occur later; build FAISS directly from mat (half RAM!)
        inst._vectors = [mat[i] for i in range(mat.shape[0])] if mat.shape[0] > 0 else []
        inst._doc_lens = list(meta.get("doc_lens", [0] * len(inst.ids)))
        inst._total_len = int(meta.get("total_len", 0))
        bm25_path = src / f"{prefix}_bm25.pkl"
        if bm25_path.exists():
            with bm25_path.open("rb") as f:
                inst._postings = defaultdict(dict, pickle.load(f))
        if faiss is not None and len(inst.ids) >= 256 and inst._matrix.shape[0] > 0:
            idx = faiss.IndexFlatIP(inst.dimension)
            idx.add(inst._matrix)
            inst._faiss_index = idx
        else:
            inst._faiss_index = None
        inst._dirty = False
        return inst

    def __len__(self) -> int:
        return len(self.ids)
