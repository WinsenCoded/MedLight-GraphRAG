"""Clinical Accuracy, Citation Faithfulness, Token Efficiency, LLM-Judge & McNemar Statistical Tests."""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.stats import binomtest

from medlight_graphrag.llm_client import BaseLLMClient, parse_json_robust
from medlight_graphrag.prompt_loader import PromptRegistry


def compute_classification_metrics(records: list[dict[str, Any]]) -> dict[str, float]:
    """Compute exact Accuracy, Citation Precision, Mean Tokens, Mean LLM Calls, and Latency."""
    if not records:
        return {}

    correct = sum(1 for r in records if r.get("is_correct"))
    acc = correct / len(records)

    cit_precs = [float(r.get("citation_precision", 0.0)) for r in records]
    prompt_toks = [int(r.get("query_prompt_tokens", 0)) for r in records]
    comp_toks = [int(r.get("query_completion_tokens", 0)) for r in records]
    total_toks = [p + c for p, c in zip(prompt_toks, comp_toks)]
    llm_calls = [int(r.get("query_llm_calls", 0)) for r in records]
    latencies = [float(r.get("latency_ms", 0.0)) for r in records]

    return {
        "n_samples": len(records),
        "accuracy": round(acc, 4),
        "mean_citation_precision": round(float(np.mean(cit_precs)), 4),
        "mean_prompt_tokens": round(float(np.mean(prompt_toks)), 2),
        "mean_completion_tokens": round(float(np.mean(comp_toks)), 2),
        "mean_total_tokens": round(float(np.mean(total_toks)), 2),
        "mean_llm_calls": round(float(np.mean(llm_calls)), 2),
        "mean_latency_ms": round(float(np.mean(latencies)), 2),
        "p95_latency_ms": round(float(np.percentile(latencies, 95)), 2),
        # Efficiency score: clinical accuracy per 1,000 query tokens
        "accuracy_per_1k_tokens": round(acc / max(float(np.mean(total_toks)) / 1000.0, 1e-6), 4),
    }


def compute_token_reduction_ratio(baseline_tokens: float, proposed_tokens: float) -> float:
    """Compute fractional token savings: (baseline - proposed) / baseline."""
    if baseline_tokens <= 0:
        return 0.0
    return round((baseline_tokens - proposed_tokens) / baseline_tokens, 4)


def mcnemar_significance_test(correct_a: list[bool], correct_b: list[bool]) -> dict[str, float]:
    """Exact two-sided McNemar test comparing paired correctness of System A vs System B."""
    if len(correct_a) != len(correct_b):
        raise ValueError("Paired lists must have equal length.")
    b_only = sum(1 for a, b in zip(correct_a, correct_b) if (not a) and b)
    a_only = sum(1 for a, b in zip(correct_a, correct_b) if a and (not b))
    n_discordant = a_only + b_only
    if n_discordant == 0:
        return {"a_only": 0, "b_only": 0, "p_value": 1.0, "significant_005": 0.0}
    res = binomtest(min(a_only, b_only), n=n_discordant, p=0.5, alternative="two-sided")
    return {
        "a_only": float(a_only),
        "b_only": float(b_only),
        "p_value": round(float(res.pvalue), 6),
        "significant_005": 1.0 if res.pvalue < 0.05 else 0.0,
    }


def evaluate_long_form_pairwise(
    judge_llm: BaseLLMClient,
    prompts: PromptRegistry,
    query: str,
    gold_answer: str,
    response_a: str,
    response_b: str,
) -> dict[str, Any]:
    """Cross-family LLM-as-a-Judge evaluation using Prompt P5_CLINICAL_JUDGE."""
    prompt = prompts.render(
        "P5_CLINICAL_JUDGE",
        query=query,
        gold_answer=gold_answer,
        response_a=response_a,
        response_b=response_b,
    )
    raw = judge_llm.complete(prompt, phase="eval_judge", json_mode=True, temperature=0.0, max_tokens=512)
    return parse_json_robust(raw)
