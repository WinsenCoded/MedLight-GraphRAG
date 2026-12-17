"""Slurm Preemption-Safe Benchmark & Ablation Runner with Exact Token Telemetry."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import yaml

from medlight_graphrag.baselines.systems import (
    MedGraphRAGBaseline,
    NaiveDenseRAG,
    VanillaLightRAGBaseline,
)
from medlight_graphrag.embeddings import (
    DeterministicHashEmbedder,
    EnsembleClinicalEmbedder,
    LexicalFallbackReranker,
    NeuralClinicalReranker,
)
from medlight_graphrag.evaluation.datasets import (
    load_hf_benchmark,
    load_smoke_corpus_and_queries,
    load_tier2_textbooks_hf,
)
from medlight_graphrag.evaluation.metrics import compute_classification_metrics
from medlight_graphrag.light_triple_graph import LightTripleGraph
from medlight_graphrag.light_u_retrieval import LightURetrieval
from medlight_graphrag.llm_client import OpenAICompatibleLLMClient
from medlight_graphrag.prompt_loader import PromptRegistry
from medlight_graphrag.telemetry import TokenTelemetryMiddleware
from medlight_graphrag.umls_client import UMLSClient


def _load_completed_ids(checkpoint_path: Path) -> set[str]:
    done: set[str] = set()
    if checkpoint_path.exists():
        with checkpoint_path.open("r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    rec = json.loads(line)
                    done.add(str(rec["item_id"]))
    return done


def _read_all_records(checkpoint_path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    if checkpoint_path.exists():
        with checkpoint_path.open("r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    records.append(json.loads(line))
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description="MedLight-GraphRAG Slurm Benchmark Runner")
    parser.add_argument("--config", type=str, default="configs/experiments.yaml")
    parser.add_argument("--models-config", type=str, default="configs/models.yaml")
    parser.add_argument("--system", type=str, default="medlight_graphrag", choices=["naive_rag", "lightrag_vanilla", "medgraphrag_repro", "medlight_graphrag"])
    parser.add_argument("--dataset", type=str, default="medqa")
    parser.add_argument("--mode", type=str, default="pilot", choices=["smoke", "pilot", "full"])
    parser.add_argument("--model", type=str, default="baichuan-inc/Baichuan-M3-235B")
    parser.add_argument("--ablation", type=str, default="none")
    parser.add_argument("--token-budget", type=int, default=2000)
    parser.add_argument("--max-textbooks", type=int, default=12000)
    parser.add_argument("--tier2-cache", type=str, default="data/cache/tier2_expanded", help="Path to pre-built 100% Full Tier-2 corpus cache (default: Textbooks+StatPearls 427K)")
    parser.add_argument("--no-auto-build-tier2", action="store_true", help="Disable auto-building 100% Tier-2 cache on GPU if missing")
    parser.add_argument("--max-samples", type=int, default=-1, help="Optional explicit sample override (-1 = use experiments.yaml pilot/full; 0 = 100% split)")
    parser.add_argument("--graph-cache-dir", type=str, default="data/cache/graphs", help="Directory to cache/reuse constructed Tier-1 clinical graphs")
    parser.add_argument("--relevance-threshold", type=float, default=0.50, help="Adaptive neural cross-encoder sigmoid gate for supplementary Tier-2/3 evidence")
    parser.add_argument("--no-relevance-gating", action="store_true", help="Disable adaptive relevance gating (ablation)")
    parser.add_argument("--tag-suffix", type=str, default="", help="Optional suffix appended to run_tag (e.g. v15) to avoid overwriting earlier runs")
    parser.add_argument("--use-cpu-fallback", action="store_true", help="Use lightweight embedder/reranker for CPU smoke test")
    parser.add_argument("--resume", action="store_true", help="Resume from existing JSONL checkpoint")
    args = parser.parse_args()

    exp_cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    out_dir = Path(exp_cfg["experiment"]["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    suffix_part = f"_{args.tag_suffix}" if args.tag_suffix else ""
    run_tag = f"{args.system}_{args.dataset}_{args.ablation}_B{args.token_budget}_{args.mode}{suffix_part}"
    ckpt_path = out_dir / f"{run_tag}_predictions.jsonl"
    summary_path = out_dir / f"{run_tag}_summary.json"
    telemetry_path = out_dir / f"{run_tag}_telemetry.jsonl"

    telemetry = TokenTelemetryMiddleware(run_name=run_tag)
    prompts = PromptRegistry()
    llm = OpenAICompatibleLLMClient(model_id=args.model, telemetry=telemetry)

    # Apply ablation overrides first
    ablation_flags: dict[str, Any] = {
        "enable_tier2_textbooks": True,
        "enable_tier3_umls": True,
        "enable_cui_dedup": True,
        "enable_reranker": True,
        "enable_tag_hierarchy": True,
        "retrieval_mode": "hybrid",
    }
    if args.ablation != "none":
        for ab in exp_cfg.get("ablations", []):
            if ab["name"] == args.ablation:
                ablation_flags.update(ab.get("overrides", {}))

    # Auto-build 100% Full Tier-2 Medical Textbook Cache (125,847 chunks) ONCE on CUDA GPU (~7 mins) BEFORE loading embedder!
    tier2_cache_path = Path(args.tier2_cache)
    if (
        args.mode != "smoke"
        and ablation_flags["enable_tier2_textbooks"]
        and not args.no_auto_build_tier2
        and not args.use_cpu_fallback
        and not ((tier2_cache_path / "tier2_vectors.npy").exists() and (tier2_cache_path / "tier2_chunks.jsonl").exists())
    ):
        import subprocess
        import sys

        print(f"[TIER-2 CACHE] Missing {tier2_cache_path}; auto-building 100% Full 18-textbook cache on GPU (~7-8 mins)...", flush=True)
        subprocess.run(
            [sys.executable, "scripts/build_full_tier2_cache.py", "--out-dir", str(tier2_cache_path), "--batch-size", "128"],
            check=True,
        )

    if args.use_cpu_fallback or args.mode == "smoke":
        embedder = DeterministicHashEmbedder(dimension=256, telemetry=telemetry)
        reranker = LexicalFallbackReranker(telemetry=telemetry)
    else:
        embedder = EnsembleClinicalEmbedder(telemetry=telemetry)
        reranker = NeuralClinicalReranker(telemetry=telemetry)

    umls_client = UMLSClient(offline_mode=(args.mode == "smoke"), telemetry=telemetry)

    use_tier2_disk_cache = (
        args.mode != "smoke"
        and ablation_flags["enable_tier2_textbooks"]
        and (tier2_cache_path / "tier2_vectors.npy").exists()
        and (tier2_cache_path / "tier2_chunks.jsonl").exists()
    )

    if args.mode == "smoke":
        tier2_docs, tier1_docs, items = load_smoke_corpus_and_queries()
    else:
        ds_entry = next((d for d in exp_cfg["datasets"] if d["name"] == args.dataset), None)
        if args.max_samples >= 0:
            n_samples = args.max_samples
        else:
            n_samples = ds_entry["pilot_samples"] if (ds_entry and args.mode == "pilot") else (ds_entry["full_samples"] if ds_entry else 0)
        items = load_hf_benchmark(args.dataset, max_samples=n_samples)
        if use_tier2_disk_cache and args.system != "naive_rag":
            tier2_docs = []
        else:
            tier2_docs = load_tier2_textbooks_hf(max_chunks=args.max_textbooks) if ablation_flags["enable_tier2_textbooks"] else []
        tier1_docs = [doc for it in items for doc in it.context_docs]

    # Build chosen system & record exact indexing telemetry
    idx_cursor = telemetry.snapshot_index()
    if args.system == "naive_rag":
        system: Any = NaiveDenseRAG(llm=llm, embedder=embedder, telemetry=telemetry)
        if use_tier2_disk_cache:
            # Reuse 100% Full Tier-2 textbook cache in <1s for Naive RAG too (100% fair comparison!)
            from medlight_graphrag.hybrid_index import HybridVectorIndex
            from medlight_graphrag.schemas import ClinicalChunk

            system.index = HybridVectorIndex.load(tier2_cache_path, prefix="tier2")
            with (tier2_cache_path / "tier2_chunks.jsonl").open("r", encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        c = ClinicalChunk(**json.loads(line))
                        system.chunks[c.chunk_id] = c.text
            print(f"[TIER-2 CACHE] Loaded {len(system.chunks)} full textbook chunks into NaiveDenseRAG.", flush=True)
            if tier1_docs:
                system.ingest_documents(tier1_docs)
        else:
            system.ingest_documents(tier2_docs + tier1_docs)
    elif args.system == "lightrag_vanilla":
        system = VanillaLightRAGBaseline(llm=llm, embedder=embedder, prompts=prompts, telemetry=telemetry, token_budget=args.token_budget)
        snap_dir = Path(args.graph_cache_dir) / f"vanilla_{args.dataset}_{args.mode}"
        if snap_dir.exists() and system.tg.load_snapshot(snap_dir, load_tier2=False):
            print(f"[GRAPH CACHE] Loaded Vanilla LightRAG snapshot from {snap_dir}", flush=True)
        else:
            system.ingest_documents(tier1_docs or tier2_docs[:200])
            if args.mode != "smoke":
                system.tg.save_snapshot(snap_dir, include_tier2=False)
    else:
        tg = LightTripleGraph(
            llm=llm,
            embedder=embedder,
            umls_client=umls_client,
            prompts=prompts,
            telemetry=telemetry,
            enable_tier2_textbooks=ablation_flags["enable_tier2_textbooks"],
            enable_tier3_umls=ablation_flags["enable_tier3_umls"],
            enable_cui_dedup=ablation_flags["enable_cui_dedup"],
            enable_tag_hierarchy=ablation_flags["enable_tag_hierarchy"],
        )
        if use_tier2_disk_cache:
            n_t2 = tg.load_tier2_cache(tier2_cache_path)
            print(f"[TIER-2 CACHE] Loaded {n_t2} full medical textbook chunks from {tier2_cache_path} in <1s!", flush=True)
        elif tier2_docs:
            tg.ingest_tier2_textbooks(tier2_docs)

        if tier1_docs:
            dedup_tag = "cui" if ablation_flags["enable_cui_dedup"] else "nocui"
            snap_dir = Path(args.graph_cache_dir) / f"triple_{args.dataset}_{args.mode}_{dedup_tag}"
            if args.mode != "smoke" and snap_dir.exists() and tg.load_snapshot(snap_dir, load_tier2=False):
                print(f"[GRAPH CACHE] Reused identical Tier-1 graph snapshot from {snap_dir} (0 redundant LLM calls!)", flush=True)
            else:
                tg.ingest_tier1_documents(tier1_docs)
                if args.mode != "smoke":
                    tg.save_snapshot(snap_dir, include_tier2=False)

        if args.system == "medgraphrag_repro":
            system = MedGraphRAGBaseline(triple_graph=tg, token_budget=args.token_budget)
        else:
            system = LightURetrieval(
                triple_graph=tg,
                reranker=reranker,
                enable_reranker=ablation_flags["enable_reranker"],
                enable_relevance_gating=not args.no_relevance_gating,
                relevance_threshold=args.relevance_threshold,
                retrieval_mode=ablation_flags["retrieval_mode"],
                token_budget=args.token_budget,
            )

    indexing_stats = telemetry.delta_since(idx_cursor)
    print(
        f"[INDEXING DONE] {run_tag} | idx_tokens={indexing_stats['total_tokens']} "
        f"| idx_llm_calls={indexing_stats['llm_calls']} | idx_time={indexing_stats['latency_ms']/1000:.1f}s",
        flush=True,
    )
    done_ids = _load_completed_ids(ckpt_path) if args.resume else set()

    processed_now = 0
    correct_now = 0
    with ckpt_path.open("a" if args.resume else "w", encoding="utf-8") as f_out:
        for idx_i, item in enumerate(items, start=1):
            if item.item_id in done_ids:
                continue
            res = system.query(item.question, task_type=item.task_type)
            is_correct = (res.extracted_choice == item.gold_answer.upper()) if item.task_type != "long_form" else None
            if is_correct:
                correct_now += 1
            processed_now += 1
            record = {
                "item_id": item.item_id,
                "dataset": item.dataset,
                "system": args.system,
                "ablation": args.ablation,
                "token_budget": args.token_budget,
                "gold_answer": item.gold_answer,
                "extracted_choice": res.extracted_choice,
                "is_correct": is_correct,
                "citation_precision": res.citation_audit.citation_precision if res.citation_audit else 0.0,
                "tiers_covered": res.citation_audit.tiers_covered if res.citation_audit else [],
                "hallucinated_citations": res.citation_audit.hallucinated_cited_ids if res.citation_audit else [],
                "query_prompt_tokens": res.query_prompt_tokens,
                "query_completion_tokens": res.query_completion_tokens,
                "query_llm_calls": res.query_llm_calls,
                "latency_ms": res.latency_ms,
                "answer": res.answer,
            }
            f_out.write(json.dumps(record, ensure_ascii=False) + "\n")
            f_out.flush()
            if processed_now % 20 == 0 or idx_i == len(items):
                acc_str = f"{correct_now / processed_now:.3f}" if item.task_type != "long_form" else "N/A"
                print(
                    f"[PROGRESS] {run_tag} | {idx_i}/{len(items)} | acc={acc_str} "
                    f"| last_tok={res.query_prompt_tokens + res.query_completion_tokens} "
                    f"| calls={res.query_llm_calls} | lat={res.latency_ms:.0f}ms",
                    flush=True,
                )

    all_records = _read_all_records(ckpt_path)
    metrics = compute_classification_metrics(all_records)
    summary = {
        "run_tag": run_tag,
        "model": args.model,
        "system": args.system,
        "dataset": args.dataset,
        "ablation": args.ablation,
        "token_budget": args.token_budget,
        "indexing_telemetry": indexing_stats,
        "query_metrics": metrics,
        "full_telemetry_summary": telemetry.summarize(),
    }
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    telemetry.export_jsonl(telemetry_path)
    print(json.dumps(summary["query_metrics"], indent=2))


if __name__ == "__main__":
    main()
