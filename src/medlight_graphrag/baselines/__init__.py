"""Baseline RAG systems for fair apple-to-apple comparison in the paper."""

from medlight_graphrag.baselines.systems import (
    MedGraphRAGBaseline,
    NaiveDenseRAG,
    VanillaLightRAGBaseline,
)

__all__ = ["NaiveDenseRAG", "VanillaLightRAGBaseline", "MedGraphRAGBaseline"]
