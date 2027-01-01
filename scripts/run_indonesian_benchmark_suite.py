"""
Phase-4 Full-Scale Indonesian Medical Benchmark Runner (Checkpoint/Resume Enabled).

Evaluates 4 Indonesian RAG configurations on NVIDIA A100 (`Qwen/Qwen3-32B-AWQ` via vLLM):
  1. `naive_rag_id`                     : 1 LLM call over 31,266 native Indonesian Tier-2 chunks (`BAAI/bge-m3` + `BM25-ID`)
  2. `medlight_id_phase1_crosslingual`  : 2 LLM calls, Cross-Lingual Bridge over 551,349 Global Tier-2 + Live UMLS
  3. `medlight_id_phase2_native`        : 2 LLM calls, Native `BAAI/bge-m3` + `bge-reranker-v2-m3` + `BM25-ID` over 31,266 Tier-2 ID + Live UMLS
  4. `medlight_id_dual_tier2`           : 2 LLM calls, Dual-Tier2 Bilingual (31,266 Tier-2 ID + 551,349 Global Tier-2) + `bge-reranker-v2-m3` + Live UMLS

Supported datasets:
  - `global_mmlu_med_id`     (`data_id/benchmarks/global_mmlu_med_id.jsonl`, N=1,089 MCQ)
  - `alodokter_longform_id`  (`data_id/benchmarks/alodokter_longform_200_id.jsonl`, N=200 Long-Form)

All outputs are strictly isolated in `results/runs_id/` with per-item JSONL flush & `--resume`.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

from medlight_graphrag.embeddings import (
    DeterministicHashEmbedder,
    EnsembleClinicalEmbedder,
    LexicalFallbackReranker,
    MultilingualClinicalEmbedder,
    MultilingualClinicalReranker,
    NeuralClinicalReranker,
)
from medlight_graphrag.light_triple_graph import LightTripleGraph
from medlight_graphrag.light_u_retrieval import (
    LightURetrieval,
    expand_citation_aliases,
    extract_final_choice,
    verify_citations,
)
from medlight_graphrag.llm_client import OpenAICompatibleLLMClient
from medlight_graphrag.prompt_loader import PromptRegistry
from medlight_graphrag.schemas import DualKeywords, EvidenceItem, QueryResult, RetrievedContext
from medlight_graphrag.telemetry import TokenTelemetryMiddleware, count_tokens
from medlight_graphrag.umls_client import UMLSClient


DATASET_PATHS: dict[str, Path] = {
    "global_mmlu_med_id": Path("data_id/benchmarks/global_mmlu_med_id.jsonl"),
    "alodokter_longform_id": Path("data_id/benchmarks/alodokter_longform_200_id.jsonl"),
}


class NaiveRAGIndonesianBaseline:
    """Fair 1-LLM-call Indonesian Naive RAG baseline over native Tier-2 ID (`BAAI/bge-m3` + `BM25-ID`)."""

    def __init__(self, triple_graph: LightTripleGraph, top_k: int = 5, token_budget: int = 2000) -> None:
        self.tg = triple_graph
        self.top_k = top_k
        self.token_budget = token_budget
        self.prompts = triple_graph.prompts

    def query(self, user_query: str, task_type: str = "mcq") -> QueryResult:
        t0 = time.perf_counter()
        cursor = self.tg.telemetry.snapshot_index()

        q_vec = self.tg.embedder.encode_queries([user_query], phase="query_embed")[0]
        hits = self.tg.tier2_index.search(q_vec, top_k=self.top_k, query_text=user_query)

        items: list[EvidenceItem] = []
        valid_ids: set[str] = set()
        alias_map: dict[str, str] = {}
        used_tokens = 0
        for rank, (cid, score) in enumerate(hits, start=1):
            if cid not in self.tg.chunks:
                continue
            ch = self.tg.chunks[cid]
            text = f"Pedoman/Referensi ID ({ch.source_doc} — {ch.section_header}): {ch.text[:900]}"
            tok = count_tokens(text) + 8
            if used_tokens + tok > self.token_budget:
                continue
            alias = f"E{len(items) + 1}"
            cit_id = f"T2:{cid}"
            items.append(
                EvidenceItem(
                    citation_id=cit_id,
                    alias=alias,
                    tier=2,
                    level="low",
                    content=text,
                    score=float(score),
                    token_count=tok,
                )
            )
            alias_map[alias] = cit_id
            valid_ids.add(cit_id)
            used_tokens += tok

        ctx = RetrievedContext(
            dual_keywords=DualKeywords(detected_language="id"),
            low_level_items=items,
            high_level_items=[],
            total_context_tokens=used_tokens,
            token_budget=self.token_budget,
            valid_citation_ids=valid_ids,
            alias_map=alias_map,
        )

        if task_type == "mcq":
            format_instr = "Berikan penalaran klinis ringkas berbasis bukti dalam Bahasa Indonesia, lalu akhiri persis dengan `Jawaban Akhir: <HURUF>` (contoh: Jawaban Akhir: A)."
            prompt_id = "P4_EVIDENCE_SYNTH_ID"
            max_gen = 600
        else:
            format_instr = "Tuliskan penjelasan klinis yang komprehensif, terstruktur, dan bersitasi lengkap dalam Bahasa Indonesia mencakup jawaban langsung, bukti primer & mekanisme, serta implikasi klinis & peringatan keamanan."
            prompt_id = "P4_LONGFORM_SYNTH_ID"
            max_gen = 1400

        prompt = self.prompts.render(
            prompt_id,
            token_budget=self.token_budget,
            high_level_context="(Tidak menggunakan navigasi relasi graf.)",
            low_level_context=ctx.format_low_level(use_aliases=bool(alias_map)),
            user_query=user_query,
            task_format_instruction=format_instr,
        )
        raw_answer = self.tg.llm.complete(prompt, phase="query_synthesis", temperature=0.1, max_tokens=max_gen)
        answer = expand_citation_aliases(raw_answer, alias_map) if alias_map else raw_answer
        audit = verify_citations(answer, valid_ids)
        delta = self.tg.telemetry.delta_since(cursor)
        latency_ms = (time.perf_counter() - t0) * 1000.0

        return QueryResult(
            query=user_query,
            answer=answer,
            extracted_choice=extract_final_choice(answer),
            system_name="naive_rag_id",
            retrieved_context=ctx,
            citation_audit=audit,
            query_prompt_tokens=int(delta["prompt_tokens"]),
            query_completion_tokens=int(delta["completion_tokens"]),
            query_llm_calls=int(delta["llm_calls"]),
            latency_ms=round(latency_ms, 2),
            metadata={"language": "id"},
        )


class _SmokeMockLLM:
    model_id = "smoke-mock-llm"

    def __init__(self, telemetry: TokenTelemetryMiddleware) -> None:
        self.telemetry = telemetry

    def complete(self, prompt: str, phase: str = "query", **kwargs: Any) -> str:
        if phase == "query_keywords":
            self.telemetry.record_llm_call(phase, self.model_id, 100, 50, 1.0)
            return json.dumps(
                {
                    "low_level_keywords": ["Hypertensive Disease"],
                    "high_level_keywords": ["hypertension therapy"],
                    "native_keywords": ["Hipertensi"],
                    "english_query": "Hypertension treatment guideline",
                    "clinical_tags": ["Pharmacotherapy_and_Dosage"],
                }
            )
        self.telemetry.record_llm_call(phase, self.model_id, 250, 80, 2.0)
        return "Berdasarkan bukti [E1], terapi lini pertama sudah jelas.\n\nJawaban Akhir: A"


def _load_items(path: Path, max_samples: int = 0) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
                if max_samples > 0 and len(rows) >= max_samples:
                    break
    return rows


def _compute_summary(records: list[dict[str, Any]], system: str, dataset: str, model: str) -> dict[str, Any]:
    n = max(len(records), 1)
    n_correct = sum(1 for r in records if r.get("is_correct"))
    has_gold = any(r.get("task_type") == "mcq" for r in records)
    mean_cit = sum(float(r.get("citation_precision", 0.0)) for r in records) / n
    mean_ptok = sum(int(r.get("prompt_tokens", 0)) for r in records) / n
    mean_ctok = sum(int(r.get("completion_tokens", 0)) for r in records) / n
    mean_tot = mean_ptok + mean_ctok
    mean_calls = sum(int(r.get("llm_calls", 0)) for r in records) / n
    latencies = sorted(float(r.get("latency_ms", 0.0)) for r in records)
    mean_lat = sum(latencies) / n
    p95_lat = latencies[int(0.95 * (len(latencies) - 1))] if latencies else 0.0
    acc = (n_correct / n) if has_gold else 0.0
    return {
        "system": system,
        "dataset": dataset,
        "model": model,
        "n_samples": len(records),
        "accuracy": round(acc, 4),
        "mean_citation_precision": round(mean_cit, 4),
        "mean_prompt_tokens": round(mean_ptok, 2),
        "mean_completion_tokens": round(mean_ctok, 2),
        "mean_total_tokens": round(mean_tot, 2),
        "mean_llm_calls": round(mean_calls, 2),
        "mean_latency_ms": round(mean_lat, 2),
        "p95_latency_ms": round(p95_lat, 2),
        "accuracy_per_1k_tokens": round(acc / max(mean_tot / 1000.0, 1e-6), 4) if has_gold else 0.0,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase-4 Full-Scale Indonesian MedLight Benchmark Runner")
    parser.add_argument(
        "--system",
        required=True,
        choices=[
            "naive_rag_id",
            "medlight_id_phase1_crosslingual",
            "medlight_id_phase2_native",
            "medlight_id_dual_tier2",
        ],
    )
    parser.add_argument("--dataset", required=True, choices=list(DATASET_PATHS.keys()))
    parser.add_argument("--model", type=str, default="Qwen/Qwen3-32B-AWQ")
    parser.add_argument("--token-budget", type=int, default=2000)
    parser.add_argument("--relevance-threshold", type=float, default=0.35)
    parser.add_argument("--tier2-id-cache", type=str, default="data_id/cache/tier2_id")
    parser.add_argument("--tier2-global-cache", type=str, default="/home/winsen/medlight-graphrag/data/cache/tier2_expanded")
    parser.add_argument("--umls-cache", type=str, default="/home/winsen/medlight-graphrag/data/cache/umls_cache.sqlite")
    parser.add_argument("--out-dir", type=str, default="results/runs_id")
    parser.add_argument("--max-samples", type=int, default=0, help="0 = ALL samples")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--smoke-mock", action="store_true", help="Offline CPU smoke test (zero GPU/vLLM)")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    run_tag = f"{args.system}_{args.dataset}_B{args.token_budget}_full"
    preds_path = out_dir / f"{run_tag}_predictions.jsonl"
    summary_path = out_dir / f"{run_tag}_summary.json"

    items = _load_items(DATASET_PATHS[args.dataset], max_samples=args.max_samples)
    existing_records: list[dict[str, Any]] = []
    done_ids: set[str] = set()
    if args.resume and preds_path.exists():
        with preds_path.open("r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    rec = json.loads(line)
                    existing_records.append(rec)
                    done_ids.add(str(rec["item_id"]))
        print(f"[RESUME] {run_tag}: loaded {len(done_ids)}/{len(items)} completed items.", flush=True)

    if len(done_ids) >= len(items):
        summary = _compute_summary(existing_records, args.system, args.dataset, args.model)
        summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"[DONE] {run_tag} already complete! Summary:\n{json.dumps(summary, indent=2)}", flush=True)
        return

    telemetry = TokenTelemetryMiddleware(run_name=run_tag)
    prompts = PromptRegistry()
    umls = UMLSClient(cache_db_path=args.umls_cache, offline_mode=True, telemetry=telemetry)
    llm: Any = _SmokeMockLLM(telemetry) if args.smoke_mock else OpenAICompatibleLLMClient(model_id=args.model, telemetry=telemetry)

    # Build system cleanly
    runner: Any
    if args.smoke_mock:
        emb_id = DeterministicHashEmbedder(dimension=64, telemetry=telemetry)
        tg_id = LightTripleGraph(llm=llm, embedder=emb_id, umls_client=umls, prompts=prompts, telemetry=telemetry, language="id")
        tg_id.ingest_tier2_textbooks([{"doc_id": "Smoke_PNPK", "text": "Hipertensi ditangani dengan amlodipin."}])
        if args.system == "naive_rag_id":
            runner = NaiveRAGIndonesianBaseline(tg_id, token_budget=args.token_budget)
        else:
            tg_g = LightTripleGraph(llm=llm, embedder=DeterministicHashEmbedder(dimension=96, telemetry=telemetry), umls_client=umls, prompts=prompts, telemetry=telemetry, language="en")
            tg_g.ingest_tier2_textbooks([{"doc_id": "Smoke_Global", "text": "Hypertension first-line therapy."}])
            runner = LightURetrieval(
                triple_graph=tg_id,
                global_tier2_graph=tg_g if args.system == "medlight_id_dual_tier2" else None,
                reranker=LexicalFallbackReranker(telemetry=telemetry),
                enable_reranker=False,
                token_budget=args.token_budget,
                language="id",
            )
    elif args.system == "naive_rag_id":
        emb_id = MultilingualClinicalEmbedder(model_id="BAAI/bge-m3", telemetry=telemetry)
        tg_id = LightTripleGraph(llm=llm, embedder=emb_id, umls_client=umls, prompts=prompts, telemetry=telemetry, language="id")
        n_t2 = tg_id.load_tier2_cache(args.tier2_id_cache)
        print(f"[LOAD] naive_rag_id loaded {n_t2:,} native Indonesian Tier-2 chunks.", flush=True)
        runner = NaiveRAGIndonesianBaseline(tg_id, top_k=5, token_budget=args.token_budget)
    elif args.system == "medlight_id_phase1_crosslingual":
        emb_en = EnsembleClinicalEmbedder(telemetry=telemetry)
        rer_en = NeuralClinicalReranker(telemetry=telemetry)
        tg_en = LightTripleGraph(llm=llm, embedder=emb_en, umls_client=umls, prompts=prompts, telemetry=telemetry, language="en")
        n_t2 = tg_en.load_tier2_cache(args.tier2_global_cache)
        print(f"[LOAD] phase1_crosslingual loaded {n_t2:,} Global Tier-2 chunks.", flush=True)
        runner = LightURetrieval(
            triple_graph=tg_en,
            reranker=rer_en,
            enable_reranker=True,
            relevance_threshold=0.50,
            token_budget=args.token_budget,
            language="id",
        )
    elif args.system == "medlight_id_phase2_native":
        emb_id = MultilingualClinicalEmbedder(model_id="BAAI/bge-m3", telemetry=telemetry)
        rer_id = MultilingualClinicalReranker(model_id="BAAI/bge-reranker-v2-m3", telemetry=telemetry)
        tg_id = LightTripleGraph(llm=llm, embedder=emb_id, umls_client=umls, prompts=prompts, telemetry=telemetry, language="id")
        n_t2 = tg_id.load_tier2_cache(args.tier2_id_cache)
        print(f"[LOAD] phase2_native loaded {n_t2:,} native Indonesian Tier-2 chunks.", flush=True)
        runner = LightURetrieval(
            triple_graph=tg_id,
            reranker=rer_id,
            enable_reranker=True,
            relevance_threshold=args.relevance_threshold,
            token_budget=args.token_budget,
            language="id",
        )
    else:  # medlight_id_dual_tier2
        emb_id = MultilingualClinicalEmbedder(model_id="BAAI/bge-m3", telemetry=telemetry)
        emb_en = EnsembleClinicalEmbedder(telemetry=telemetry)
        rer_id = MultilingualClinicalReranker(model_id="BAAI/bge-reranker-v2-m3", telemetry=telemetry)

        tg_id = LightTripleGraph(llm=llm, embedder=emb_id, umls_client=umls, prompts=prompts, telemetry=telemetry, language="id")
        n_id = tg_id.load_tier2_cache(args.tier2_id_cache)

        tg_global = LightTripleGraph(llm=llm, embedder=emb_en, umls_client=umls, prompts=prompts, telemetry=telemetry, language="en")
        n_gl = tg_global.load_tier2_cache(args.tier2_global_cache)
        print(f"[LOAD] dual_tier2 loaded {n_id:,} Indonesian + {n_gl:,} Global Tier-2 chunks!", flush=True)

        runner = LightURetrieval(
            triple_graph=tg_id,
            global_tier2_graph=tg_global,
            reranker=rer_id,
            enable_reranker=True,
            relevance_threshold=args.relevance_threshold,
            token_budget=args.token_budget,
            language="id",
        )

    mode = "a" if (args.resume and preds_path.exists()) else "w"
    all_records = list(existing_records)
    with preds_path.open(mode, encoding="utf-8") as f_out:
        for idx, item in enumerate(items, start=1):
            iid = str(item["item_id"])
            if iid in done_ids:
                continue
            task_type = str(item.get("task_type", "mcq"))
            q_text = str(item["question"])
            gold = str(item.get("gold_answer", "")).strip()

            res = runner.query(q_text, task_type=task_type)
            is_correct = (res.extracted_choice == gold.upper()) if task_type == "mcq" else False
            rec = {
                "item_id": iid,
                "subject": item.get("subject") or item.get("topic") or "",
                "task_type": task_type,
                "question": q_text,
                "gold_answer": gold,
                "extracted_choice": res.extracted_choice,
                "is_correct": is_correct,
                "citation_precision": res.citation_audit.citation_precision if res.citation_audit else 0.0,
                "valid_cited_ids": res.citation_audit.valid_cited_ids if res.citation_audit else [],
                "tiers_covered": res.citation_audit.tiers_covered if res.citation_audit else [],
                "prompt_tokens": res.query_prompt_tokens,
                "completion_tokens": res.query_completion_tokens,
                "llm_calls": res.query_llm_calls,
                "latency_ms": res.latency_ms,
                "answer": res.answer,
            }
            f_out.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f_out.flush()
            all_records.append(rec)

            if len(all_records) % 25 == 0 or len(all_records) == len(items):
                cur_acc = sum(1 for r in all_records if r["is_correct"]) / len(all_records)
                cur_cit = sum(r["citation_precision"] for r in all_records) / len(all_records)
                print(
                    f"[PROGRESS] {run_tag} | {len(all_records)}/{len(items)} | "
                    f"acc={cur_acc*100:.1f}% | cit={cur_cit*100:.1f}% | calls={rec['llm_calls']} | lat={rec['latency_ms']:.0f}ms",
                    flush=True,
                )

    summary = _compute_summary(all_records, args.system, args.dataset, args.model)
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[FINISHED] {run_tag}:\n{json.dumps(summary, indent=2, ensure_ascii=False)}", flush=True)


if __name__ == "__main__":
    main()
