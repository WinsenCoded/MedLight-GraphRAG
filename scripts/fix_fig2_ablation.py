"""Regenerate paper/figures/fig2_ablation_study.{png,pdf} cleanly from verified JSON summaries:
- Fixes duplicate Full MedLight averaging & removes black error bars crossing numbers
- Moves legend above plot area so it NEVER covers any bar or percentage label
- Shows BOTH Panel A (Clinical Accuracy %) and Panel B (Verified Citation Precision %) side-by-side
  so the full trade-off (e.g., removing Tier-2 Textbooks crashes MedQA Citation Precision to 40.8%) is crystal clear!
"""

from __future__ import annotations

import json
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path("/home/winsen/medlight-graphrag")
RUNS = ROOT / "results/runs"
FIG_DIR = ROOT / "paper/figures"


def load_qm(filename: str) -> tuple[float, float]:
    d = json.loads((RUNS / filename).read_text(encoding="utf-8"))
    qm = d["query_metrics"]
    return qm["accuracy"] * 100.0, qm["mean_citation_precision"] * 100.0


def build_fig2() -> None:
    rows = [
        ("MedLight-GraphRAG",          "medlight_graphrag_medqa_none_B2000_pilot_v15_summary.json", "medlight_graphrag_pubmedqa_none_B2000_pilot_v15_summary.json"),
        ("Tanpa Tier-3 UMLS",          "medlight_graphrag_medqa_wo_tier3_umls_B2000_pilot_summary.json",        "medlight_graphrag_pubmedqa_wo_tier3_umls_B2000_pilot_summary.json"),
        ("Tanpa Low-Level Keywords",   "medlight_graphrag_medqa_wo_dual_level_low_B2000_pilot_summary.json",    "medlight_graphrag_pubmedqa_wo_dual_level_low_B2000_pilot_summary.json"),
        ("Tanpa Deduplikasi CUI",      "medlight_graphrag_medqa_wo_cui_dedup_B2000_pilot_summary.json",         "medlight_graphrag_pubmedqa_wo_cui_dedup_B2000_pilot_summary.json"),
        ("Tanpa Neural Reranker",      "medlight_graphrag_medqa_wo_neural_reranker_B2000_pilot_summary.json",   "medlight_graphrag_pubmedqa_wo_neural_reranker_B2000_pilot_summary.json"),
        ("Tanpa Tag Super-Nodes",      "medlight_graphrag_medqa_wo_tag_hierarchy_B2000_pilot_summary.json",     "medlight_graphrag_pubmedqa_wo_tag_hierarchy_B2000_pilot_summary.json"),
        ("Tanpa High-Level Keywords",  "medlight_graphrag_medqa_wo_dual_level_high_B2000_pilot_summary.json",   "medlight_graphrag_pubmedqa_wo_dual_level_high_B2000_pilot_summary.json"),
        ("Tanpa Tier-2 Textbooks",     "medlight_graphrag_medqa_wo_tier2_textbooks_B2000_pilot_summary.json",   "medlight_graphrag_pubmedqa_wo_tier2_textbooks_B2000_pilot_summary.json"),
    ]

    labels, mq_acc, pm_acc, mq_cit, pm_cit = [], [], [], [], []
    for lbl, f_mq, f_pm in rows:
        a1, c1 = load_qm(f_mq)
        a2, c2 = load_qm(f_pm)
        labels.append(lbl)
        mq_acc.append(a1)
        pm_acc.append(a2)
        mq_cit.append(c1)
        pm_cit.append(c2)

    y = np.arange(len(labels))
    bar_h = 0.36

    TEAL = "#0F766E"
    BLUE = "#3B82F6"
    DARK = "#0F172A"
    MUTED = "#475569"

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 6.4), dpi=300, sharey=True, facecolor="white")
    fig.subplots_adjust(wspace=0.10, top=0.80, bottom=0.11, left=0.21, right=0.98)

    # Subtle highlight band behind Full MedLight (v1.5 Final)
    for ax in (ax1, ax2):
        ax.axhspan(-0.48, 0.48, color="#FEF2F2", alpha=0.85, zorder=0)
        ax.grid(axis="x", linestyle="--", alpha=0.45, color="#CBD5E1", zorder=1)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_color("#94A3B8")
        ax.spines["bottom"].set_color("#94A3B8")

    # Panel A: Clinical Accuracy (%)
    b1_mq = ax1.barh(y - bar_h / 2, mq_acc, height=bar_h, color=TEAL, edgecolor="white", label="MedQA (B=2000)", zorder=3)
    b1_pm = ax1.barh(y + bar_h / 2, pm_acc, height=bar_h, color=BLUE, edgecolor="white", label="PubMedQA (B=2000)", zorder=3)
    ax1.set_xlim(55, 90)
    ax1.set_xlabel("Akurasi Klinis (%)", fontsize=10.5, fontweight="bold", color=DARK)
    ax1.set_title("A. Dampak terhadap Akurasi Klinis (%)", fontsize=11.5, fontweight="bold", color=DARK, pad=10)

    for i, (v_mq, v_pm) in enumerate(zip(mq_acc, pm_acc)):
        fw = "bold" if i == 0 else "normal"
        col = "#991B1B" if i == 0 else DARK
        ax1.text(v_mq + 0.45, y[i] - bar_h / 2, f"{v_mq:.1f}%", va="center", ha="left", fontsize=8.6, fontweight=fw, color=col)
        ax1.text(v_pm + 0.45, y[i] + bar_h / 2, f"{v_pm:.1f}%", va="center", ha="left", fontsize=8.6, fontweight=fw, color=col)

    # Panel B: Verified Citation Precision (%)
    ax2.barh(y - bar_h / 2, mq_cit, height=bar_h, color=TEAL, edgecolor="white", zorder=3)
    ax2.barh(y + bar_h / 2, pm_cit, height=bar_h, color=BLUE, edgecolor="white", zorder=3)
    ax2.set_xlim(30, 112)
    ax2.set_xlabel("Presisi Sitasi Terverifikasi (%)", fontsize=10.5, fontweight="bold", color=DARK)
    ax2.set_title("B. Dampak terhadap Presisi Sitasi (%)", fontsize=11.5, fontweight="bold", color=DARK, pad=10)

    for i, (v_mq, v_pm) in enumerate(zip(mq_cit, pm_cit)):
        fw = "bold" if i in (0, len(labels) - 1) else "normal"
        col_mq = "#991B1B" if i in (0, len(labels) - 1) else DARK
        col_pm = "#991B1B" if i == 0 else DARK
        ax2.text(v_mq + 0.9, y[i] - bar_h / 2, f"{v_mq:.1f}%", va="center", ha="left", fontsize=8.6, fontweight=fw, color=col_mq)
        ax2.text(v_pm + 0.9, y[i] + bar_h / 2, f"{v_pm:.1f}%", va="center", ha="left", fontsize=8.6, fontweight=fw, color=col_pm)

    # Annotate the massive citation drop when removing Tier-2 Textbooks (pointing right AFTER the 40.8% label, zero overlap!)
    ax2.annotate(
        "Sitasi anjlok drastis!",
        xy=(50.8, len(labels) - 1 - bar_h / 2),
        xytext=(60.5, len(labels) - 1 - bar_h / 2),
        fontsize=8.3, fontweight="bold", color="#991B1B",
        va="center",
        arrowprops=dict(arrowstyle="->", color="#991B1B", lw=1.4),
        bbox=dict(boxstyle="round,pad=0.20", facecolor="#FEF2F2", edgecolor="#991B1B", lw=0.8),
        zorder=6,
    )

    ax1.set_yticks(y)
    ax1.set_yticklabels(labels, fontsize=9.6, color=DARK)
    ax1.get_yticklabels()[0].set_fontweight("bold")
    ax1.get_yticklabels()[0].set_color("#991B1B")
    ax1.invert_yaxis()

    # Shared Legend cleanly positioned at TOP (zero overlap with ANY bar!)
    handles, leg_labels = ax1.get_legend_handles_labels()
    fig.legend(
        handles, leg_labels, loc="upper center", bbox_to_anchor=(0.58, 0.915),
        ncol=2, frameon=True, facecolor="#F8FAFC", edgecolor="#CBD5E1", fontsize=9.8,
    )

    fig.suptitle(
        "Studi Ablasi 7 Komponen MedLight-GraphRAG (Anggaran Konteks B=2.000)",
        fontsize=13.5, fontweight="bold", color=DARK, y=0.975,
    )

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        out = FIG_DIR / f"fig2_ablation_study.{ext}"
        plt.savefig(out, dpi=300, bbox_inches="tight", facecolor="white")
        print(f"Saved {out} ({out.stat().st_size / 1024:.1f} KB)")
    plt.close()


if __name__ == "__main__":
    build_fig2()
