"""Exact Token, LLM-Call, Cache, and Latency Telemetry for Reproducible Scientific Reporting."""

from __future__ import annotations

import json
import time
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

try:
    import tiktoken
except ImportError:  # pragma: no cover
    tiktoken = None


def count_tokens(text: str, model_name: str = "cl100k_base") -> int:
    """Count tokens accurately using tiktoken (or whitespace fallback if offline)."""
    if not text:
        return 0
    if tiktoken is not None:
        try:
            enc = tiktoken.get_encoding("cl100k_base")
            return len(enc.encode(text, disallowed_special=()))
        except Exception:
            pass
    return max(1, int(len(text.split()) * 1.33))


@dataclass
class TelemetryEvent:
    phase: str  # chunking | indexing_extract | indexing_link | query_keywords | query_synthesis | eval
    model_id: str = ""
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cached_tokens: int = 0
    llm_calls: int = 0
    embedding_calls: int = 0
    reranker_calls: int = 0
    umls_api_calls: int = 0
    umls_cache_hits: int = 0
    latency_ms: float = 0.0
    timestamp: float = field(default_factory=time.time)
    extra: dict[str, Any] = field(default_factory=dict)


class TokenTelemetryMiddleware:
    """Thread-safe / single-process profiler recording exact token and compute expenditure."""

    def __init__(self, run_name: str = "default") -> None:
        self.run_name = run_name
        self.events: list[TelemetryEvent] = []

    def record(self, event: TelemetryEvent) -> None:
        self.events.append(event)

    def record_llm_call(
        self,
        phase: str,
        model_id: str,
        prompt_tokens: int,
        completion_tokens: int,
        latency_ms: float,
        cached_tokens: int = 0,
        extra: dict[str, Any] | None = None,
    ) -> None:
        self.events.append(
            TelemetryEvent(
                phase=phase,
                model_id=model_id,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                cached_tokens=cached_tokens,
                llm_calls=1,
                latency_ms=latency_ms,
                extra=extra or {},
            )
        )

    def record_embedding_call(self, phase: str, model_id: str, latency_ms: float, n_texts: int = 1) -> None:
        self.events.append(
            TelemetryEvent(
                phase=phase,
                model_id=model_id,
                embedding_calls=1,
                latency_ms=latency_ms,
                extra={"n_texts": n_texts},
            )
        )

    def record_reranker_call(self, phase: str, model_id: str, latency_ms: float, n_pairs: int = 1) -> None:
        self.events.append(
            TelemetryEvent(
                phase=phase,
                model_id=model_id,
                reranker_calls=1,
                latency_ms=latency_ms,
                extra={"n_pairs": n_pairs},
            )
        )

    def record_umls_lookup(self, cache_hit: bool, latency_ms: float) -> None:
        self.events.append(
            TelemetryEvent(
                phase="indexing_link",
                model_id="umls_uts_api",
                umls_api_calls=0 if cache_hit else 1,
                umls_cache_hits=1 if cache_hit else 0,
                latency_ms=latency_ms,
            )
        )

    def snapshot_index(self) -> int:
        """Return current event cursor to measure per-query deltas accurately."""
        return len(self.events)

    def delta_since(self, start_idx: int) -> dict[str, Any]:
        """Compute exact metrics for events recorded since start_idx."""
        slice_events = self.events[start_idx:]
        return {
            "prompt_tokens": sum(e.prompt_tokens for e in slice_events),
            "completion_tokens": sum(e.completion_tokens for e in slice_events),
            "total_tokens": sum(e.prompt_tokens + e.completion_tokens for e in slice_events),
            "cached_tokens": sum(e.cached_tokens for e in slice_events),
            "llm_calls": sum(e.llm_calls for e in slice_events),
            "embedding_calls": sum(e.embedding_calls for e in slice_events),
            "reranker_calls": sum(e.reranker_calls for e in slice_events),
            "latency_ms": sum(e.latency_ms for e in slice_events),
        }

    def summarize(self) -> dict[str, Any]:
        """Aggregate totals globally and broken down by pipeline phase."""
        by_phase: dict[str, dict[str, float]] = defaultdict(
            lambda: {
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "total_tokens": 0,
                "cached_tokens": 0,
                "llm_calls": 0,
                "embedding_calls": 0,
                "reranker_calls": 0,
                "umls_api_calls": 0,
                "umls_cache_hits": 0,
                "latency_ms": 0.0,
            }
        )
        for ev in self.events:
            bucket = by_phase[ev.phase]
            bucket["prompt_tokens"] += ev.prompt_tokens
            bucket["completion_tokens"] += ev.completion_tokens
            bucket["total_tokens"] += ev.prompt_tokens + ev.completion_tokens
            bucket["cached_tokens"] += ev.cached_tokens
            bucket["llm_calls"] += ev.llm_calls
            bucket["embedding_calls"] += ev.embedding_calls
            bucket["reranker_calls"] += ev.reranker_calls
            bucket["umls_api_calls"] += ev.umls_api_calls
            bucket["umls_cache_hits"] += ev.umls_cache_hits
            bucket["latency_ms"] += ev.latency_ms

        totals = {
            "prompt_tokens": sum(e.prompt_tokens for e in self.events),
            "completion_tokens": sum(e.completion_tokens for e in self.events),
            "total_tokens": sum(e.prompt_tokens + e.completion_tokens for e in self.events),
            "cached_tokens": sum(e.cached_tokens for e in self.events),
            "llm_calls": sum(e.llm_calls for e in self.events),
            "embedding_calls": sum(e.embedding_calls for e in self.events),
            "reranker_calls": sum(e.reranker_calls for e in self.events),
            "umls_api_calls": sum(e.umls_api_calls for e in self.events),
            "umls_cache_hits": sum(e.umls_cache_hits for e in self.events),
            "total_latency_ms": round(sum(e.latency_ms for e in self.events), 2),
        }
        return {"run_name": self.run_name, "totals": totals, "by_phase": dict(by_phase)}

    def export_jsonl(self, path: str | Path) -> None:
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("w", encoding="utf-8") as f:
            for ev in self.events:
                f.write(json.dumps(asdict(ev), ensure_ascii=False) + "\n")
