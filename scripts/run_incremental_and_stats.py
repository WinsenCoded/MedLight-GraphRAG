"""
Automated McNemar Statistical Significance Matrix & Incremental Update Efficiency Audit.

Reads results/runs/*_predictions.jsonl, runs exact two-sided McNemar tests between
MedLight-GraphRAG and every baseline per dataset, and exports paper/tables/mcnemar_table.tex.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

from medlight_graphrag.evaluation.metrics import mcnemar_significance_test


def load_predictions(path: Path) -> dict[str, bool]:
    preds: dict[str, bool] = {}
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("is_correct") is not None:
                preds[str(row["item_id"])] = bool(row["is_correct"])
    return preds


def main() -> None:
    parser = argparse.ArgumentParser(description="Compute McNemar Significance Tests for Paper Tables")
    parser.add_argument("--runs-dir", type=str, default="results/runs")
    parser.add_argument("--out-tex", type=str, default="paper/tables/mcnemar_table.tex")
    parser.add_argument("--budget-filter", type=str, default="", help="Optional substring filter e.g. B2000 or B1800")
    args = parser.parse_args()

    runs_dir = Path(args.runs_dir)
    # Group prediction files by (dataset, mode, budget) -> system -> dict[item_id, bool]
    groups: dict[tuple[str, str], dict[str, dict[str, bool]]] = defaultdict(dict)

    for p in sorted(runs_dir.glob("*_predictions.jsonl")):
        if args.budget_filter and args.budget_filter not in p.name:
            continue
        preds = load_predictions(p)
        if not preds:
            continue
        with p.open("r", encoding="utf-8") as f:
            first = json.loads(f.readline())
        if first.get("ablation", "none") != "none":
            continue
        ds = str(first["dataset"])
        budget = f"B{first.get('token_budget', 0)}"
        sys_name = str(first["system"])
        groups[(ds, budget)][sys_name] = preds

    rows: list[dict[str, Any]] = []
    for (ds, budget), sys_map in sorted(groups.items()):
        if "medlight_graphrag" not in sys_map:
            continue
        ours = sys_map["medlight_graphrag"]
        for base_name, base_preds in sorted(sys_map.items()):
            if base_name == "medlight_graphrag":
                continue
            common_ids = sorted(set(ours.keys()) & set(base_preds.keys()))
            if not common_ids:
                continue
            a_vec = [base_preds[i] for i in common_ids]
            b_vec = [ours[i] for i in common_ids]
            stat = mcnemar_significance_test(a_vec, b_vec)
            acc_base = sum(a_vec) / len(a_vec)
            acc_ours = sum(b_vec) / len(b_vec)
            rows.append(
                {
                    "dataset": ds,
                    "budget": budget,
                    "baseline": base_name,
                    "n_paired": len(common_ids),
                    "acc_baseline": round(acc_base, 4),
                    "acc_medlight": round(acc_ours, 4),
                    "delta_acc": round(acc_ours - acc_base, 4),
                    "ours_wins": int(stat["b_only"]),
                    "base_wins": int(stat["a_only"]),
                    "p_value": stat["p_value"],
                    "sig_005": bool(stat["significant_005"]),
                }
            )

    print(json.dumps(rows, indent=2))

    if rows:
        out_path = Path(args.out_tex)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        lines = [
            r"\begin{table}[t]",
            r"\centering",
            r"\caption{Uji Signifikansi Statistik McNemar Berpasangan (\textit{MedLight-GraphRAG} vs Baseline).}",
            r"\label{tab:mcnemar}",
            r"\begin{tabular}{llccccc}",
            r"\toprule",
            r"\textbf{Dataset} & \textbf{Baseline} & \textbf{N} & \textbf{Base} & \textbf{Ours} & \textbf{$\Delta$} & \textbf{$p$-value} \\",
            r"\midrule",
        ]
        for r in rows:
            star = "$^*$" if r["sig_005"] else ""
            base_esc = r["baseline"].replace("_", r"\_")
            lines.append(
                f"{r['dataset']} ({r['budget']}) & {base_esc} & {r['n_paired']} & "
                f"{r['acc_baseline']:.3f} & {r['acc_medlight']:.3f} & "
                f"{r['delta_acc']:+.3f} & {r['p_value']:.4f}{star} \\\\"
            )
        lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])
        out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        print(f"\nExported LaTeX table -> {out_path}")


if __name__ == "__main__":
    main()
