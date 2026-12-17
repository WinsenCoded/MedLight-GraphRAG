"""
Position-Debiased LLM-as-a-Judge Evaluator for BioASQ Long-Form Clinical QA (Prompt P5).

Evaluates MedLight-GraphRAG vs each baseline (naive_rag, lightrag_vanilla, medgraphrag_repro)
with alternating A/B position swapping to eliminate position bias, scoring:
  1. Clinical Accuracy (1-5)
  2. Citation Faithfulness (1-5)
  3. Comprehensiveness (1-5)
  4. Clinical Safety (1-5)
  + Win / Tie / Loss Rate
Exports results/runs/bioasq_judge_summary.json and paper/tables/bioasq_judge_table.tex.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from medlight_graphrag.evaluation.metrics import evaluate_long_form_pairwise
from medlight_graphrag.llm_client import OpenAICompatibleLLMClient
from medlight_graphrag.prompt_loader import PromptRegistry
from medlight_graphrag.telemetry import TokenTelemetryMiddleware


def _load_jsonl_map(path: Path) -> dict[str, dict[str, Any]]:
    data: dict[str, dict[str, Any]] = {}
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rec = json.loads(line)
                data[str(rec["item_id"])] = rec
    return data


def main() -> None:
    parser = argparse.ArgumentParser(description="BioASQ Long-Form Clinical LLM-as-a-Judge Evaluator")
    parser.add_argument("--runs-dir", type=str, default="results/runs")
    parser.add_argument("--judge-model", type=str, default="Qwen/Qwen3-32B-AWQ")
    parser.add_argument("--budget", type=int, default=2000)
    parser.add_argument("--mode", type=str, default="pilot")
    parser.add_argument("--ours-suffix", type=str, default="", help="Optional run_tag suffix for ours (e.g. v15)")
    parser.add_argument("--base-suffix", type=str, default="", help="Optional run_tag suffix for baselines (e.g. v15_t2exp)")
    parser.add_argument("--max-eval", type=int, default=100)
    parser.add_argument("--out-json", type=str, default="results/runs/bioasq_judge_summary.json")
    parser.add_argument("--out-tex", type=str, default="paper/tables/bioasq_judge_table.tex")
    args = parser.parse_args()

    runs_dir = Path(args.runs_dir)
    sfx = f"_{args.ours_suffix}" if args.ours_suffix else ""
    ours_path = runs_dir / f"medlight_graphrag_bioasq_none_B{args.budget}_{args.mode}{sfx}_predictions.jsonl"
    if not ours_path.exists():
        print(f"[SKIP] {ours_path} belum tersedia. Jalankan array task BioASQ (34826_3) terlebih dahulu.")
        return

    ours_map = _load_jsonl_map(ours_path)
    telemetry = TokenTelemetryMiddleware(run_name="bioasq_judge")
    prompts = PromptRegistry()
    judge = OpenAICompatibleLLMClient(model_id=args.judge_model, telemetry=telemetry)

    baselines = ["naive_rag", "lightrag_vanilla", "medgraphrag_repro"]
    summary_rows: list[dict[str, Any]] = []

    base_sfx = f"_{args.base_suffix}" if args.base_suffix else ""
    for base in baselines:
        base_path = runs_dir / f"{base}_bioasq_none_B{args.budget}_{args.mode}{base_sfx}_predictions.jsonl"
        if not base_path.exists():
            print(f"[WARN] Missing baseline file {base_path}, skipping.")
            continue

        base_map = _load_jsonl_map(base_path)
        common_ids = sorted(set(ours_map.keys()) & set(base_map.keys()))[: args.max_eval]
        if not common_ids:
            continue

        wins, ties, losses = 0, 0, 0
        ours_scores: dict[str, list[float]] = {k: [] for k in ("clinical_accuracy", "citation_faithfulness", "comprehensiveness", "clinical_safety")}
        base_scores: dict[str, list[float]] = {k: [] for k in ("clinical_accuracy", "citation_faithfulness", "comprehensiveness", "clinical_safety")}

        for idx, item_id in enumerate(common_ids):
            o_rec = ours_map[item_id]
            b_rec = base_map[item_id]
            # Position-debiasing: swap A/B on odd indices
            swapped = (idx % 2 == 1)
            resp_a = b_rec["answer"] if swapped else o_rec["answer"]
            resp_b = o_rec["answer"] if swapped else b_rec["answer"]

            judged = evaluate_long_form_pairwise(
                judge_llm=judge,
                prompts=prompts,
                query=f"BioASQ Clinical Item {item_id}",
                gold_answer=str(o_rec.get("gold_answer", "")),
                response_a=resp_a,
                response_b=resp_b,
            )
            winner = str(judged.get("winner", "Tie")).strip().upper()
            if (winner == "A" and not swapped) or (winner == "B" and swapped):
                wins += 1
            elif (winner == "B" and not swapped) or (winner == "A" and swapped):
                losses += 1
            else:
                ties += 1

            s_o = judged.get("scores_B" if swapped else "scores_A", {})
            s_b = judged.get("scores_A" if swapped else "scores_B", {})
            for metric in ours_scores:
                if metric in s_o:
                    ours_scores[metric].append(float(s_o[metric]))
                if metric in s_b:
                    base_scores[metric].append(float(s_b[metric]))

        n = max(len(common_ids), 1)
        row = {
            "baseline": base,
            "n_evaluated": len(common_ids),
            "ours_win_rate_pct": round(100.0 * wins / n, 2),
            "tie_rate_pct": round(100.0 * ties / n, 2),
            "ours_loss_rate_pct": round(100.0 * losses / n, 2),
            "ours_mean_scores": {k: round(float(np.mean(v)), 2) if v else 0.0 for k, v in ours_scores.items()},
            "base_mean_scores": {k: round(float(np.mean(v)), 2) if v else 0.0 for k, v in base_scores.items()},
        }
        summary_rows.append(row)
        print(f"[BioASQ Judge vs {base}] {json.dumps(row)}", flush=True)

    out_json = Path(args.out_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(summary_rows, indent=2), encoding="utf-8")

    if summary_rows:
        out_tex = Path(args.out_tex)
        out_tex.parent.mkdir(parents=True, exist_ok=True)
        lines = [
            r"\begin{table}[t]",
            r"\centering",
            r"\caption{Evaluasi \textit{Long-Form QA} BioASQ (\textit{Position-Debiased LLM-as-a-Judge}, Skala 1--5).}",
            r"\label{tab:bioasq_judge}",
            r"\begin{tabular}{lcccccc}",
            r"\toprule",
            r"\textbf{vs Baseline} & \textbf{Win (\%)} & \textbf{Tie (\%)} & \textbf{Acc} & \textbf{Cit.} & \textbf{Comp.} & \textbf{Safety} \\",
            r"\midrule",
        ]
        for r in summary_rows:
            om = r["ours_mean_scores"]
            base_esc = r["baseline"].replace("_", r"\_")
            lines.append(
                f"{base_esc} & \\textbf{{{r['ours_win_rate_pct']:.1f}\\%}} & {r['tie_rate_pct']:.1f}\\% & "
                f"{om['clinical_accuracy']:.2f} & {om['citation_faithfulness']:.2f} & "
                f"{om['comprehensiveness']:.2f} & {om['clinical_safety']:.2f} \\\\"
            )
        lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])
        out_tex.write_text("\n".join(lines) + "\n", encoding="utf-8")
        print(f"Exported BioASQ Judge LaTeX table -> {out_tex}", flush=True)


if __name__ == "__main__":
    main()
