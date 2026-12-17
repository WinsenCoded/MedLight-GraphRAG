"""Generate Publication-Grade Pareto Frontier, Ablation, Incremental Savings Plots, and LaTeX Tables."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

VALID_FINAL_BUDGETS = {1000, 2000, 4000, 8000}

SYSTEM_LABELS = {
    "naive_rag": "Naive Dense RAG",
    "lightrag_vanilla": "LightRAG (Vanilla)",
    "medgraphrag_repro": "MedGraphRAG (Repro)",
    "medlight_graphrag": "MedLight-GraphRAG (Ours)",
}

SYSTEM_COLORS = {
    "naive_rag": "#6B7280",
    "lightrag_vanilla": "#2563EB",
    "medgraphrag_repro": "#DC2626",
    "medlight_graphrag": "#059669",
}

ABLATION_LABELS = {
    "none": "Full MedLight-GraphRAG",
    "wo_tier3_umls": "Tanpa Tier-3 UMLS",
    "wo_tier2_textbooks": "Tanpa Tier-2 Textbooks",
    "wo_dual_level_high": "Tanpa High-Level Keywords",
    "wo_dual_level_low": "Tanpa Low-Level Keywords",
    "wo_cui_dedup": "Tanpa Deduplikasi CUI",
    "wo_neural_reranker": "Tanpa Neural Reranker",
    "wo_tag_hierarchy": "Tanpa Tag Super-Nodes",
}


def load_summaries(runs_dir: Path, include_legacy: bool = False) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for p in sorted(runs_dir.glob("*_summary.json")):
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            continue
        if not isinstance(data, dict) or "query_metrics" not in data:
            continue
        budget = int(data.get("token_budget", 0))
        if not include_legacy and budget not in VALID_FINAL_BUDGETS:
            continue
        qm = data.get("query_metrics", {})
        idx = data.get("indexing_telemetry", {})
        rows.append(
            {
                "run_tag": data.get("run_tag", p.stem),
                "system": str(data.get("system", "")),
                "dataset": str(data.get("dataset", "")),
                "ablation": str(data.get("ablation", "none")),
                "token_budget": budget,
                "n_items": int(qm.get("n_items", 0)),
                "accuracy": float(qm.get("accuracy", 0.0)),
                "citation_precision": float(qm.get("mean_citation_precision", 0.0)),
                "mean_total_tokens": float(qm.get("mean_total_tokens", 0.0)),
                "mean_llm_calls": float(qm.get("mean_llm_calls", 0.0)),
                "mean_latency_s": float(qm.get("mean_latency_ms", 0.0)) / 1000.0,
                "indexing_total_tokens": int(idx.get("total_tokens", 0)),
            }
        )
    return pd.DataFrame(rows)


def plot_pareto_frontier(df: pd.DataFrame, out_dir: Path) -> None:
    """Two-panel Pareto Frontier for MedQA & PubMedQA (Accuracy vs Mean Tokens/Query)."""
    sub = df[(df["ablation"] == "none") & (df["dataset"].isin(["medqa", "pubmedqa"]))].copy()
    if sub.empty:
        return

    sns.set_theme(style="whitegrid", font_scale=1.05)
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.0), dpi=300)

    for ax, ds, title in [
        (axes[0], "medqa", "MedQA-USMLE (N=200)"),
        (axes[1], "pubmedqa", "PubMedQA-Labeled (N=200)"),
    ]:
        ds_df = sub[sub["dataset"] == ds].copy()
        if ds_df.empty:
            continue

        # Plot MedLight-GraphRAG Pareto curve across budgets
        ours = ds_df[ds_df["system"] == "medlight_graphrag"].sort_values("token_budget")
        if not ours.empty:
            ax.plot(
                ours["mean_total_tokens"],
                ours["accuracy"] * 100.0,
                color=SYSTEM_COLORS["medlight_graphrag"],
                marker="o",
                markersize=9,
                linewidth=2.4,
                label=SYSTEM_LABELS["medlight_graphrag"],
                zorder=4,
            )
            for _, row in ours.iterrows():
                offset_y = 1.0 if row["token_budget"] != 2000 else -1.8
                ax.annotate(
                    f"B={int(row['token_budget'])}\n({row['accuracy']*100:.1f}%)",
                    (row["mean_total_tokens"], row["accuracy"] * 100.0),
                    textcoords="offset points",
                    xytext=(0, 8 if offset_y > 0 else -22),
                    ha="center",
                    fontsize=8.5,
                    fontweight="bold",
                    color="#065F46",
                )

        # Plot baselines at B=2000
        markers = {"naive_rag": "s", "lightrag_vanilla": "^", "medgraphrag_repro": "D"}
        for base_sys in ["naive_rag", "lightrag_vanilla", "medgraphrag_repro"]:
            bdf = ds_df[(ds_df["system"] == base_sys) & (ds_df["token_budget"] == 2000)]
            if bdf.empty:
                continue
            r = bdf.iloc[0]
            ax.scatter(
                r["mean_total_tokens"],
                r["accuracy"] * 100.0,
                color=SYSTEM_COLORS[base_sys],
                marker=markers[base_sys],
                s=115,
                label=SYSTEM_LABELS[base_sys],
                zorder=5,
                edgecolors="white",
                linewidth=0.8,
            )
            ax.annotate(
                f"{r['accuracy']*100:.1f}%",
                (r["mean_total_tokens"], r["accuracy"] * 100.0),
                textcoords="offset points",
                xytext=(0, -15),
                ha="center",
                fontsize=8.5,
                color=SYSTEM_COLORS[base_sys],
            )

        ax.set_title(title, fontweight="bold")
        ax.set_xlabel("Rata-rata Total Token per Kueri (Lebih Rendah Lebih Efisien)")
        ax.set_ylabel("Akurasi Klinis (%)")
        ax.grid(True, linestyle="--", alpha=0.5)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=True, bbox_to_anchor=(0.5, -0.02))
    fig.suptitle("Kurva Pareto Frontier: Akurasi Klinis vs Konsumsi Token (Qwen3-32B-AWQ)", fontweight="bold", y=0.99)
    plt.tight_layout(rect=[0, 0.06, 1, 0.95])
    plt.savefig(out_dir / "fig1_pareto_frontier.pdf", bbox_inches="tight")
    plt.savefig(out_dir / "fig1_pareto_frontier.png", bbox_inches="tight")
    plt.close()


def plot_ablation(df: pd.DataFrame, out_dir: Path) -> None:
    """Grouped Horizontal Bar Chart of 7-Component Ablations on PubMedQA & MedQA (B=2000)."""
    sub = df[
        (df["system"] == "medlight_graphrag")
        & (df["token_budget"] == 2000)
        & (df["dataset"].isin(["medqa", "pubmedqa"]))
    ].copy()
    if sub.empty:
        return

    order = [
        "none",
        "wo_tier3_umls",
        "wo_dual_level_low",
        "wo_cui_dedup",
        "wo_neural_reranker",
        "wo_tag_hierarchy",
        "wo_dual_level_high",
        "wo_tier2_textbooks",
    ]
    sub = sub[sub["ablation"].isin(order)].copy()
    sub["label"] = sub["ablation"].map(ABLATION_LABELS)
    sub["dataset_label"] = sub["dataset"].map({"medqa": "MedQA (B=2000)", "pubmedqa": "PubMedQA (B=2000)"})
    sub["acc_pct"] = sub["accuracy"] * 100.0
    label_order = [ABLATION_LABELS[k] for k in order if k in set(sub["ablation"])]

    sns.set_theme(style="whitegrid", font_scale=1.0)
    plt.figure(figsize=(9.5, 5.4), dpi=300)
    ax = sns.barplot(
        data=sub,
        y="label",
        x="acc_pct",
        hue="dataset_label",
        order=label_order,
        palette={"MedQA (B=2000)": "#059669", "PubMedQA (B=2000)": "#2563EB"},
    )
    for container in ax.containers:
        ax.bar_label(container, fmt="%.1f%%", padding=3, fontsize=8.5)

    plt.xlim(55, 90)
    plt.title("Studi Ablasi 7 Komponen MedLight-GraphRAG (Anggaran Konteks B=2.000)", fontweight="bold")
    plt.xlabel("Akurasi Klinis (%)")
    plt.ylabel("")
    plt.legend(title="Benchmark", loc="lower right")
    plt.tight_layout()
    plt.savefig(out_dir / "fig2_ablation_study.pdf", bbox_inches="tight")
    plt.savefig(out_dir / "fig2_ablation_study.png", bbox_inches="tight")
    plt.close()


def plot_incremental_savings(runs_dir: Path, out_dir: Path) -> None:
    """Bar Chart comparing Incremental Graph Union vs Full Rebuild Tokens (+10%, +25%, +50%)."""
    inc_path = runs_dir / "incremental_stress_test.json"
    if not inc_path.exists():
        inc_path = runs_dir / "incremental_update_summary.json"
    if not inc_path.exists():
        return
    raw = json.loads(inc_path.read_text(encoding="utf-8"))
    data = raw.get("results", []) if isinstance(raw, dict) else raw
    if not isinstance(data, list) or not data:
        return

    labels = [f"+{r['increment_pct']}%\n(+{r['new_docs']} dok)" for r in data]
    full_tok = [r["full_rebuild_tokens"] / 1000.0 for r in data]
    inc_tok = [r["incremental_tokens"] / 1000.0 for r in data]
    savings = [r["token_reduction_pct"] for r in data]

    x = np.arange(len(labels))
    width = 0.36

    sns.set_theme(style="whitegrid", font_scale=1.05)
    fig, ax = plt.subplots(figsize=(8.0, 4.6), dpi=300)
    bars_full = ax.bar(x - width / 2, full_tok, width, label="Rebuild Penuh (MedGraphRAG)", color="#DC2626")
    bars_inc = ax.bar(x + width / 2, inc_tok, width, label="Incremental Union (MedLight-GraphRAG)", color="#059669")

    for b in bars_full:
        ax.annotate(
            f"{b.get_height():.1f}K",
            (b.get_x() + b.get_width() / 2, b.get_height()),
            ha="center",
            va="bottom",
            fontsize=9,
            xytext=(0, 3),
            textcoords="offset points",
        )
    for b, sav in zip(bars_inc, savings):
        ax.annotate(
            f"{b.get_height():.1f}K\n(-{sav:.1f}%)",
            (b.get_x() + b.get_width() / 2, b.get_height()),
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
            color="#065F46",
            xytext=(0, 3),
            textcoords="offset points",
        )

    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Total Token Pengindeksan (Ribu Token)")
    ax.set_ylim(0, max(full_tok) * 1.18)
    ax.set_title("Efisiensi Pembaruan Korpus Inkremental (0 Rebuild RepoGraph Tier-2)", fontweight="bold")
    ax.legend(loc="upper left")
    plt.tight_layout()
    plt.savefig(out_dir / "fig3_incremental_savings.pdf", bbox_inches="tight")
    plt.savefig(out_dir / "fig3_incremental_savings.png", bbox_inches="tight")
    plt.close()


def export_latex_table(df: pd.DataFrame, out_dir: Path) -> None:
    sub = df[(df["ablation"] == "none") & (df["token_budget"] == 2000)].copy()
    if sub.empty:
        return
    tables_dir = out_dir.parent / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)
    cols = ["dataset", "system", "accuracy", "citation_precision", "mean_total_tokens", "mean_llm_calls", "mean_latency_s"]
    out_df = sub[cols].sort_values(["dataset", "system"])
    latex_str = out_df.to_latex(
        index=False,
        float_format="%.3f",
        caption="Ringkasan Hasil Utama 5 Benchmark Medis (B=2000, Qwen3-32B-AWQ)",
        label="tab:auto_main_v14",
    )
    (tables_dir / "main_results_table.tex").write_text(latex_str, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Figures and LaTeX Tables for MedLight-GraphRAG Paper")
    parser.add_argument("--runs-dir", type=str, default="results/runs")
    parser.add_argument("--out-dir", type=str, default="paper/figures")
    args = parser.parse_args()

    runs_dir = Path(args.runs_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    df = load_summaries(runs_dir)
    if df.empty:
        print(f"No valid v1.4 *_summary.json files found in {runs_dir}. Run benchmarks first.")
        return

    plot_pareto_frontier(df, out_dir)
    plot_ablation(df, out_dir)
    plot_incremental_savings(runs_dir, out_dir)
    export_latex_table(df, out_dir)
    print(f"Generated 3 figures and LaTeX table in {out_dir} (rows={len(df)})")


if __name__ == "__main__":
    main()
