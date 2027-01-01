"""
Phase-4 Indonesian Position-Debiased Clinical LLM-as-a-Judge (`P5_CLINICAL_JUDGE_ID`)
+ Exact McNemar Significance Tests on `Global-MMLU-Med ID (1,089)`
+ Cross-Lingual Comparison Report (`MMLU-Med EN 1,089` vs `Global-MMLU-Med ID 1,089`).

Supports checkpoint/resume on pairwise judge evaluations so 0 GPU work is ever lost.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from scipy.stats import binomtest

from medlight_graphrag.llm_client import OpenAICompatibleLLMClient, parse_json_robust
from medlight_graphrag.prompt_loader import PromptRegistry
from medlight_graphrag.telemetry import TokenTelemetryMiddleware


METRICS_ID = (
    "clinical_accuracy",
    "citation_faithfulness",
    "comprehensiveness",
    "clinical_safety",
    "indonesian_medical_clarity",
)


def _load_jsonl_map(path: Path) -> dict[str, dict[str, Any]]:
    data: dict[str, dict[str, Any]] = {}
    if not path.exists():
        return data
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rec = json.loads(line)
                data[str(rec["item_id"])] = rec
    return data


def run_alodokter_judge_id(
    runs_dir: Path,
    judge_model: str,
    budget: int = 2000,
    max_eval: int = 200,
) -> list[dict[str, Any]]:
    ours_sys = "medlight_id_dual_tier2"
    ours_path = runs_dir / f"{ours_sys}_alodokter_longform_id_B{budget}_full_predictions.jsonl"
    if not ours_path.exists():
        print(f"[SKIP JUDGE] Missing {ours_path}", flush=True)
        return []

    ours_map = _load_jsonl_map(ours_path)
    telemetry = TokenTelemetryMiddleware(run_name="alodokter_judge_id")
    prompts = PromptRegistry()
    judge = OpenAICompatibleLLMClient(model_id=judge_model, telemetry=telemetry)

    baselines = [
        "naive_rag_id",
        "medlight_id_phase1_crosslingual",
        "medlight_id_phase2_native",
    ]
    summary_rows: list[dict[str, Any]] = []

    for base in baselines:
        base_path = runs_dir / f"{base}_alodokter_longform_id_B{budget}_full_predictions.jsonl"
        if not base_path.exists():
            print(f"[WARN] Missing {base_path}, skipping judge pair.", flush=True)
            continue

        base_map = _load_jsonl_map(base_path)
        common_ids = sorted(set(ours_map.keys()) & set(base_map.keys()))[:max_eval]
        ckpt_path = runs_dir / f"judge_id_{ours_sys}_vs_{base}_ckpt.jsonl"
        done_map = _load_jsonl_map(ckpt_path)

        with ckpt_path.open("a", encoding="utf-8") as f_ckpt:
            for idx, iid in enumerate(common_ids):
                if iid in done_map:
                    continue
                o_rec = ours_map[iid]
                b_rec = base_map[iid]
                swapped = (idx % 2 == 1)
                resp_a = b_rec["answer"] if swapped else o_rec["answer"]
                resp_b = o_rec["answer"] if swapped else b_rec["answer"]

                prompt = prompts.render(
                    "P5_CLINICAL_JUDGE_ID",
                    query=str(o_rec.get("question", ""))[:900],
                    gold_answer=str(o_rec.get("gold_answer", ""))[:1800],
                    response_a=resp_a[:2200],
                    response_b=resp_b[:2200],
                )
                raw = judge.complete(prompt, phase="eval_judge_id", json_mode=True, temperature=0.0, max_tokens=450)
                parsed = parse_json_robust(raw)
                winner_raw = str(parsed.get("winner", "Tie")).strip().upper()
                if (winner_raw == "A" and not swapped) or (winner_raw == "B" and swapped):
                    outcome = "ours"
                elif (winner_raw == "B" and not swapped) or (winner_raw == "A" and swapped):
                    outcome = "base"
                else:
                    outcome = "tie"

                s_o = parsed.get("scores_B" if swapped else "scores_A", {})
                s_b = parsed.get("scores_A" if swapped else "scores_B", {})
                row_j = {
                    "item_id": iid,
                    "outcome": outcome,
                    "ours_scores": {m: float(s_o.get(m, 0.0)) for m in METRICS_ID if m in s_o},
                    "base_scores": {m: float(s_b.get(m, 0.0)) for m in METRICS_ID if m in s_b},
                }
                f_ckpt.write(json.dumps(row_j, ensure_ascii=False) + "\n")
                f_ckpt.flush()
                done_map[iid] = row_j
                if len(done_map) % 25 == 0 or len(done_map) == len(common_ids):
                    print(f"  [JUDGE ID vs {base}] {len(done_map)}/{len(common_ids)}", flush=True)

        eval_rows = [done_map[iid] for iid in common_ids if iid in done_map]
        n = max(len(eval_rows), 1)
        wins = sum(1 for r in eval_rows if r["outcome"] == "ours")
        ties = sum(1 for r in eval_rows if r["outcome"] == "tie")
        losses = sum(1 for r in eval_rows if r["outcome"] == "base")

        ours_mean: dict[str, float] = {}
        base_mean: dict[str, float] = {}
        for m in METRICS_ID:
            ov = [r["ours_scores"][m] for r in eval_rows if m in r.get("ours_scores", {})]
            bv = [r["base_scores"][m] for r in eval_rows if m in r.get("base_scores", {})]
            ours_mean[m] = round(sum(ov) / len(ov), 2) if ov else 0.0
            base_mean[m] = round(sum(bv) / len(bv), 2) if bv else 0.0

        summary = {
            "ours": ours_sys,
            "baseline": base,
            "n_evaluated": len(eval_rows),
            "ours_win_rate_pct": round(100.0 * wins / n, 2),
            "tie_rate_pct": round(100.0 * ties / n, 2),
            "ours_loss_rate_pct": round(100.0 * losses / n, 2),
            "ours_mean_scores": ours_mean,
            "base_mean_scores": base_mean,
        }
        summary_rows.append(summary)
        print(f"[Alodokter Judge ID vs {base}] {json.dumps(summary, ensure_ascii=False)}", flush=True)

    (runs_dir / "alodokter_judge_200_id_summary.json").write_text(
        json.dumps(summary_rows, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return summary_rows


def compute_mmlu_id_mcnemar(runs_dir: Path, budget: int = 2000) -> dict[str, Any]:
    systems = [
        "naive_rag_id",
        "medlight_id_phase1_crosslingual",
        "medlight_id_phase2_native",
        "medlight_id_dual_tier2",
    ]
    preds = {
        s: _load_jsonl_map(runs_dir / f"{s}_global_mmlu_med_id_B{budget}_full_predictions.jsonl")
        for s in systems
    }
    summaries: dict[str, Any] = {}
    for s in systems:
        sp = runs_dir / f"{s}_global_mmlu_med_id_B{budget}_full_summary.json"
        if sp.exists():
            summaries[s] = json.loads(sp.read_text(encoding="utf-8"))

    ours = preds.get("medlight_id_dual_tier2", {})
    mcnemar: dict[str, Any] = {}
    if ours:
        for base in systems[:-1]:
            bm = preds.get(base, {})
            common = sorted(set(ours) & set(bm))
            if not common:
                continue
            o_wins = sum(1 for k in common if ours[k].get("is_correct") and not bm[k].get("is_correct"))
            b_wins = sum(1 for k in common if (not ours[k].get("is_correct")) and bm[k].get("is_correct"))
            disc = o_wins + b_wins
            pval = float(binomtest(o_wins, disc, 0.5).pvalue) if disc > 0 else 1.0
            o_acc = sum(1 for k in common if ours[k].get("is_correct")) / len(common) * 100.0
            b_acc = sum(1 for k in common if bm[k].get("is_correct")) / len(common) * 100.0
            mcnemar[base] = {
                "n_common": len(common),
                "dual_tier2_acc_pct": round(o_acc, 2),
                "base_acc_pct": round(b_acc, 2),
                "delta_pp": round(o_acc - b_acc, 2),
                "ours_only_correct": o_wins,
                "base_only_correct": b_wins,
                "p_value": pval,
            }
    return {"summaries": summaries, "mcnemar_vs_dual_tier2": mcnemar}


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phase-4 Indonesian LLM Judge & Full-Scale Report Aggregator")
    parser.add_argument("--runs-dir", type=str, default="results/runs_id")
    parser.add_argument("--judge-model", type=str, default="Qwen/Qwen3-32B-AWQ")
    parser.add_argument("--budget", type=int, default=2000)
    parser.add_argument("--max-eval", type=int, default=200)
    parser.add_argument("--skip-judge", action="store_true")
    args = parser.parse_args()

    runs_dir = Path(args.runs_dir)
    judge_rows = [] if args.skip_judge else run_alodokter_judge_id(runs_dir, args.judge_model, args.budget, args.max_eval)
    mmlu_stats = compute_mmlu_id_mcnemar(runs_dir, args.budget)

    # Compare directly with English MMLU-Med (1,089) results from main repo
    en_mmlu_path = Path("/home/winsen/medlight-graphrag/results/runs/medlight_graphrag_mmlu_med_none_B2000_full_v15_t2exp_summary.json")
    en_ref = None
    if en_mmlu_path.exists():
        en_ref = json.loads(en_mmlu_path.read_text(encoding="utf-8")).get("query_metrics", {})

    md: list[str] = [
        "# Laporan Evaluasi Resmi Fase 4 — MedLight-GraphRAG Bahasa Indonesia (Skala Penuh 100%)\n",
        "## 1. Benchmark Pilihan Ganda: Global-MMLU-Med Indonesia (`N = 1.089`)\n",
        "| Sistem (Bahasa Indonesia) | N | Akurasi | Presisi Sitasi | Rata-rata Token | LLM Calls | Latensi |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for sys_name, s in mmlu_stats["summaries"].items():
        md.append(
            f"| `{sys_name}` | {s['n_samples']} | **{s['accuracy']*100:.2f}%** | **{s['mean_citation_precision']*100:.2f}%** | "
            f"{s['mean_total_tokens']:.1f} | {s['mean_llm_calls']:.2f} | {s['mean_latency_ms']/1000:.2f} dtk |"
        )
    if en_ref:
        md.append(
            f"| *Referensi Inggris: `medlight_graphrag` (MMLU-Med EN)* | {en_ref.get('n_samples')} | "
            f"**{en_ref.get('accuracy', 0)*100:.2f}%** | **{en_ref.get('mean_citation_precision', 0)*100:.2f}%** | "
            f"{en_ref.get('mean_total_tokens', 0):.1f} | {en_ref.get('mean_llm_calls', 0):.2f} | "
            f"{en_ref.get('mean_latency_ms', 0)/1000:.2f} dtk |"
        )

    if mmlu_stats["mcnemar_vs_dual_tier2"]:
        md.append("\n### Uji Signifikansi Eksak McNemar (`medlight_id_dual_tier2` vs Baseline)\n")
        md.append("| Baseline | Dual-Tier2 | Baseline | Delta | Win / Loss | p-value |")
        md.append("| :--- | :---: | :---: | :---: | :---: | :---: |")
        for base, st in mmlu_stats["mcnemar_vs_dual_tier2"].items():
            md.append(
                f"| `{base}` | {st['dual_tier2_acc_pct']:.2f}% | {st['base_acc_pct']:.2f}% | "
                f"{st['delta_pp']:+.2f} pp | {st['ours_only_correct']} / {st['base_only_correct']} | `{st['p_value']:.4g}` |"
            )

    if judge_rows:
        md.append("\n## 2. Benchmark Esai Klinis Panjang: Alodokter Held-Out (`N = 200`) — `P5_CLINICAL_JUDGE_ID`\n")
        md.append("| Perbandingan (`medlight_id_dual_tier2` vs) | Win / Tie / Loss | Accuracy | Faithfulness | Comprehensiveness | Safety | ID Clarity |")
        md.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: |")
        for r in judge_rows:
            om, bm = r["ours_mean_scores"], r["base_mean_scores"]
            md.append(
                f"| `{r['baseline']}` | **{r['ours_win_rate_pct']:.1f}%** / {r['tie_rate_pct']:.1f}% / {r['ours_loss_rate_pct']:.1f}% | "
                f"**{om.get('clinical_accuracy',0):.2f}** vs {bm.get('clinical_accuracy',0):.2f} | "
                f"**{om.get('citation_faithfulness',0):.2f}** vs {bm.get('citation_faithfulness',0):.2f} | "
                f"**{om.get('comprehensiveness',0):.2f}** vs {bm.get('comprehensiveness',0):.2f} | "
                f"**{om.get('clinical_safety',0):.2f}** vs {bm.get('clinical_safety',0):.2f} | "
                f"**{om.get('indonesian_medical_clarity',0):.2f}** vs {bm.get('indonesian_medical_clarity',0):.2f} |"
            )

    out_json = runs_dir / "phase4_indonesian_benchmark_report.json"
    out_md = runs_dir / "phase4_indonesian_benchmark_report.md"
    out_json.write_text(
        json.dumps({"global_mmlu_med_id": mmlu_stats, "alodokter_judge_id": judge_rows, "en_mmlu_ref": en_ref}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    out_md.write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"\nExported Phase-4 Indonesian Full-Scale Report -> {out_md} & {out_json}", flush=True)


if __name__ == "__main__":
    main()
