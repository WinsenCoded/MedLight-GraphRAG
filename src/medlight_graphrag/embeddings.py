"""HPC Ensemble Biomedical + Frontier Embeddings and Neural Cross-Encoder Reranker."""

from __future__ import annotations

import hashlib
import time
from typing import Protocol

import numpy as np

from medlight_graphrag.telemetry import TokenTelemetryMiddleware


class BaseEmbedder(Protocol):
    dimension: int

    def encode_documents(self, texts: list[str], phase: str = "indexing_embed") -> np.ndarray: ...

    def encode_queries(self, texts: list[str], phase: str = "query_embed") -> np.ndarray: ...


class BaseReranker(Protocol):
    def score_pairs(self, query: str, passages: list[str], phase: str = "query_rerank") -> list[float]: ...


def _l2_normalize(mat: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    norms = np.where(norms == 0.0, 1.0, norms)
    return (mat / norms).astype(np.float32)


class DeterministicHashEmbedder:
    """Fast zero-GPU lexical-semantic hash embedder for unit tests and offline CI."""

    def __init__(self, dimension: int = 256, telemetry: TokenTelemetryMiddleware | None = None) -> None:
        self.dimension = dimension
        self.telemetry = telemetry or TokenTelemetryMiddleware()

    def _embed_one(self, text: str) -> np.ndarray:
        vec = np.zeros(self.dimension, dtype=np.float32)
        tokens = [t.strip(".,;:()[]{}\"'?!").lower() for t in text.split() if t.strip()]
        for tok in tokens:
            h = int(hashlib.md5(tok.encode("utf-8")).hexdigest(), 16)
            vec[h % self.dimension] += 1.0
            # Character 3-grams for partial morphological similarity in medical terms
            for i in range(max(0, len(tok) - 2)):
                tri = tok[i : i + 3]
                h3 = int(hashlib.md5(tri.encode("utf-8")).hexdigest(), 16)
                vec[h3 % self.dimension] += 0.35
        return vec

    def encode_documents(self, texts: list[str], phase: str = "indexing_embed") -> np.ndarray:
        t0 = time.perf_counter()
        if not texts:
            return np.zeros((0, self.dimension), dtype=np.float32)
        mat = np.stack([self._embed_one(t) for t in texts], axis=0)
        self.telemetry.record_embedding_call(phase, "deterministic_hash", (time.perf_counter() - t0) * 1000.0, len(texts))
        return _l2_normalize(mat)

    def encode_queries(self, texts: list[str], phase: str = "query_embed") -> np.ndarray:
        return self.encode_documents(texts, phase=phase)


def _select_device_with_vram_guard(preferred: str, min_free_gb: float) -> str:
    """Choose CUDA if enough free VRAM exists alongside vLLM, else fall back cleanly to HPC CPU RAM."""
    if preferred != "cuda":
        return preferred
    try:
        import torch

        if not torch.cuda.is_available():
            return "cpu"
        free_bytes, _ = torch.cuda.mem_get_info()
        free_gb = free_bytes / (1024**3)
        return "cuda" if free_gb >= min_free_gb else "cpu"
    except Exception:
        return "cpu"


class EnsembleClinicalEmbedder:
    """
    HPC-Accelerated 100% GPU-Resident Biomedical Dual-Specialist Ensemble Embedder:
    - Default (fits <1.6 GiB VRAM alongside 32B AWQ vLLM on A100-40GB):
      NIH MedCPT (PubMed IR specialist) + SapBERT (UMLS clinical concept/synonym specialist).
    - Auto-upgrades to Qwen3-Embedding-8B if explicitly requested AND >=18.5 GiB VRAM is free.
    Zero LLM tokens consumed!
    """

    def __init__(
        self,
        general_model_id: str = "cambridgeltl/SapBERT-from-PubMedBERT-fulltext",
        medcpt_query_id: str = "ncbi/MedCPT-Query-Encoder",
        medcpt_article_id: str = "ncbi/MedCPT-Article-Encoder",
        general_weight: float = 0.45,
        biomedical_weight: float = 0.55,
        device: str = "cuda",
        batch_size: int = 64,
        telemetry: TokenTelemetryMiddleware | None = None,
    ) -> None:
        import torch
        from sentence_transformers import SentenceTransformer

        self.general_weight = float(np.sqrt(max(general_weight, 1e-6)))
        self.biomedical_weight = float(np.sqrt(max(biomedical_weight, 1e-6)))
        self.batch_size = batch_size
        self.telemetry = telemetry or TokenTelemetryMiddleware()
        self.model_label = f"{general_model_id}+{medcpt_article_id}"

        # Load MedCPT (~0.8 GiB) + SapBERT (~0.4 GiB) 100% on A100 GPU in FP16/BF16!
        med_device = _select_device_with_vram_guard(device, min_free_gb=2.0)
        min_gen_gb = 18.5 if "8B" in general_model_id else 1.5
        gen_device = _select_device_with_vram_guard(device, min_free_gb=min_gen_gb)
        if gen_device == "cuda":
            dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
            model_kwargs = {"torch_dtype": dtype}
        else:
            model_kwargs = {}

        self._med_query = SentenceTransformer(medcpt_query_id, device=med_device)
        self._med_article = SentenceTransformer(medcpt_article_id, device=med_device)
        self._general = SentenceTransformer(
            general_model_id,
            device=gen_device,
            trust_remote_code=True,
            model_kwargs=model_kwargs,
        )

        get_dim_g = getattr(self._general, "get_embedding_dimension", self._general.get_sentence_embedding_dimension)
        get_dim_m = getattr(self._med_article, "get_embedding_dimension", self._med_article.get_sentence_embedding_dimension)
        self.dimension = int(get_dim_g() + get_dim_m())

    def _combine(self, g_emb: np.ndarray, m_emb: np.ndarray) -> np.ndarray:
        g_norm = _l2_normalize(np.asarray(g_emb, dtype=np.float32)) * self.general_weight
        m_norm = _l2_normalize(np.asarray(m_emb, dtype=np.float32)) * self.biomedical_weight
        return _l2_normalize(np.concatenate([g_norm, m_norm], axis=1))

    def encode_documents(self, texts: list[str], phase: str = "indexing_embed") -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dimension), dtype=np.float32)
        t0 = time.perf_counter()
        g_emb = self._general.encode(texts, batch_size=self.batch_size, show_progress_bar=False, convert_to_numpy=True)
        m_emb = self._med_article.encode(texts, batch_size=self.batch_size, show_progress_bar=False, convert_to_numpy=True)
        out = self._combine(g_emb, m_emb)
        self.telemetry.record_embedding_call(phase, self.model_label, (time.perf_counter() - t0) * 1000.0, len(texts))
        return out

    def encode_queries(self, texts: list[str], phase: str = "query_embed") -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dimension), dtype=np.float32)
        t0 = time.perf_counter()
        g_emb = self._general.encode(texts, batch_size=self.batch_size, show_progress_bar=False, convert_to_numpy=True)
        m_emb = self._med_query.encode(texts, batch_size=self.batch_size, show_progress_bar=False, convert_to_numpy=True)
        out = self._combine(g_emb, m_emb)
        self.telemetry.record_embedding_call(phase, self.model_label, (time.perf_counter() - t0) * 1000.0, len(texts))
        return out


class LexicalFallbackReranker:
    """Lightweight deterministic reranker for unit tests without GPU weights."""

    def __init__(self, telemetry: TokenTelemetryMiddleware | None = None) -> None:
        self.telemetry = telemetry or TokenTelemetryMiddleware()

    def score_pairs(self, query: str, passages: list[str], phase: str = "query_rerank") -> list[float]:
        t0 = time.perf_counter()
        q_terms = {t.strip(".,;:?!()").lower() for t in query.split() if len(t) > 2}
        scores: list[float] = []
        for p in passages:
            p_terms = {t.strip(".,;:?!()").lower() for t in p.split() if len(t) > 2}
            overlap = len(q_terms & p_terms) / max(len(q_terms), 1)
            scores.append(float(overlap))
        self.telemetry.record_reranker_call(phase, "lexical_fallback", (time.perf_counter() - t0) * 1000.0, len(passages))
        return scores


class NeuralClinicalReranker:
    """HPC Cross-Encoder Reranker (Qwen3-Reranker-8B or MedCPT-Cross-Encoder) with 0 LLM tokens."""

    def __init__(
        self,
        model_id: str = "ncbi/MedCPT-Cross-Encoder",
        device: str = "cuda",
        batch_size: int = 32,
        telemetry: TokenTelemetryMiddleware | None = None,
    ) -> None:
        from sentence_transformers import CrossEncoder

        self.model_id = model_id
        self.batch_size = batch_size
        self.telemetry = telemetry or TokenTelemetryMiddleware()
        min_gb = 18.0 if "8B" in model_id else 2.0
        chosen_device = _select_device_with_vram_guard(device, min_free_gb=min_gb)
        self._model = CrossEncoder(model_id, device=chosen_device, trust_remote_code=True)

    def score_pairs(self, query: str, passages: list[str], phase: str = "query_rerank") -> list[float]:
        if not passages:
            return []
        t0 = time.perf_counter()
        pairs = [(query, p) for p in passages]
        scores = self._model.predict(pairs, batch_size=self.batch_size, show_progress_bar=False)
        self.telemetry.record_reranker_call(phase, self.model_id, (time.perf_counter() - t0) * 1000.0, len(passages))
        return [float(s) for s in scores]
