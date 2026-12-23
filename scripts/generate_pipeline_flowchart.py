"""Generate a crisp 300-DPI 16:9 presentation Flowchart of the complete MedLight-GraphRAG pipeline
(Offline/Incremental Indexing Tier-1/2/3 + Online Light-U-Retrieval with Constant 2 LLM Calls + Citation Verifier)."""

from __future__ import annotations

from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch


ROOT = Path("/home/winsen/medlight-graphrag")
OUT = ROOT / "docs/flowchart_pipeline_medlight.png"


def build_pipeline_flowchart() -> None:
    fig, ax = plt.subplots(figsize=(16, 8.8), dpi=300, facecolor="white")
    ax.set_xlim(0, 16)
    ax.set_ylim(0, 8.8)
    ax.axis("off")

    DARK = "#0F172A"
    MUTED = "#475569"
    TEAL = "#0F766E"
    TEAL_BG = "#F0FDFA"
    BLUE = "#1D4ED8"
    BLUE_BG = "#EFF6FF"
    PURPLE = "#6D28D9"
    PURPLE_BG = "#F5F3FF"
    MAROON = "#991B1B"
    MAROON_BG = "#FEF2F2"
    AMBER = "#B45309"
    AMBER_BG = "#FFFBEB"

    # Title
    ax.text(8.0, 8.48, "Flowchart Alur Kerja Sistem — MedLight-GraphRAG (v1.5.0)",
            ha="center", va="center", fontsize=16, fontweight="bold", color=DARK, family="DejaVu Sans")
    ax.text(8.0, 8.14, "Fase 1: Pembangunan & Pembaruan Graf 3-Tingkat (Inkremental)  •  Fase 2: Light-U-Retrieval (Konstan 2 Panggilan LLM) & Audit Sitasi",
            ha="center", va="center", fontsize=9.8, color=MUTED, family="DejaVu Sans")

    # Section Containers
    top_band = FancyBboxPatch((0.25, 4.45), 15.50, 3.40, boxstyle="round,pad=0.04,rounding_size=0.18",
                              facecolor="#F8FAFC", edgecolor="#CBD5E1", lw=1.4, zorder=1)
    bot_band = FancyBboxPatch((0.25, 0.30), 15.50, 3.85, boxstyle="round,pad=0.04,rounding_size=0.18",
                              facecolor="#F8FAFC", edgecolor="#CBD5E1", lw=1.4, zorder=1)
    ax.add_patch(top_band)
    ax.add_patch(bot_band)

    ax.text(0.55, 7.58, "FASE 1 — INDEXING & LIGHT-TRIPLEGRAPH (OFFLINE + INCREMENTAL UPDATE)",
            ha="left", va="center", fontsize=10.0, fontweight="bold", color=TEAL, family="DejaVu Sans", zorder=3)
    ax.text(0.55, 3.88, "FASE 2 — ONLINE LIGHT-U-RETRIEVAL (KONSTAN 2 LLM CALLS) & VERIFIKASI SITASI",
            ha="left", va="center", fontsize=10.0, fontweight="bold", color=MAROON, family="DejaVu Sans", zorder=3)

    def box(x: float, y: float, w: float, h: float, title: str, body: str, edge: str, bg: str,
            badge: str = "", badge_bg: str = "") -> tuple[float, float, float, float]:
        rect = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.04,rounding_size=0.14",
                              facecolor=bg, edgecolor=edge, lw=1.9, zorder=4)
        ax.add_patch(rect)
        if badge:
            b = FancyBboxPatch((x + 0.10, y + h - 0.34), w - 0.20, 0.26, boxstyle="round,pad=0.02,rounding_size=0.08",
                               facecolor=badge_bg or edge, edgecolor="none", zorder=5)
            ax.add_patch(b)
            ax.text(x + w / 2, y + h - 0.21, badge, ha="center", va="center", fontsize=7.4,
                    fontweight="bold", color="white", family="DejaVu Sans", zorder=6)
            title_y = y + h - 0.64
            body_y = y + (h - 0.72) / 2 - 0.08
        else:
            title_y = y + h - 0.36
            body_y = y + (h - 0.42) / 2 - 0.04

        ax.text(x + w / 2, title_y, title, ha="center", va="center", fontsize=9.1,
                fontweight="bold", color=edge, family="DejaVu Sans", zorder=6)
        ax.text(x + w / 2, body_y, body, ha="center", va="center", fontsize=7.9,
                color=DARK, family="DejaVu Sans", linespacing=1.35, zorder=6)
        return (x, y, w, h)

    def arrow(p1: tuple[float, float], p2: tuple[float, float], color: str = "#334155",
              lw: float = 2.0, ls: str = "-", rad: float = 0.0, lbl: str = "", lbl_off: tuple[float, float] = (0, 0.16)) -> None:
        arr = FancyArrowPatch(p1, p2, connectionstyle=f"arc3,rad={rad}",
                              arrowstyle="-|>", mutation_scale=15, lw=lw, linestyle=ls, color=color, zorder=7)
        ax.add_patch(arr)
        if lbl:
            mx = (p1[0] + p2[0]) / 2 + lbl_off[0]
            my = (p1[1] + p2[1]) / 2 + lbl_off[1]
            ax.text(mx, my, lbl, ha="center", va="center", fontsize=7.5, fontweight="bold", color=color,
                    bbox=dict(boxstyle="round,pad=0.14", facecolor="white", edgecolor=color, lw=0.7), zorder=8)

    # ==================== FASE 1: INDEXING (TOP BAND) ====================
    # Left column: 3 Tier inputs stacked cleanly
    b_t1 = box(0.55, 6.28, 3.05, 1.02, "Input Tier-1 (Kasus / Konteks)",
               "Dokumen pasien, abstrak PubMed,\nklaim kesehatan (Data Dinamis)", TEAL, TEAL_BG)
    b_t2 = box(0.55, 5.10, 3.05, 1.02, "Input Tier-2 (RepoGraph Statis)",
               "18 Buku Teks MedRAG (125K) +\nNCBI StatPearls (425K) = 551K", BLUE, BLUE_BG)
    # Step 1B: Chunking & Dual Embedding
    b_chk = box(4.15, 5.75, 2.85, 1.55, "Zero-LLM Chunking &\nDual Embedding",
                "Pemecahan berbasis bagian klinis\n(0 LLM Call) + Hybrid Index:\nBM25 + MedCPT + SapBERT", TEAL, "white",
                badge="0 LLM CALL", badge_bg=TEAL)
    # Step 1C: Entity/Relation Extraction + UMLS Dedup
    b_ext = box(7.55, 5.75, 3.25, 1.55, "Ekstraksi (K, V) & Live\nUMLS CUI Deduplication",
                "Qwen3-32B-AWQ ekstrak entitas\n& relasi • Live UMLS API (Tier-3)\nmereduksi sinonim (−44% s/d −54%)", PURPLE, PURPLE_BG,
                badge="TIER-3 LIVE UMLS", badge_bg=PURPLE)
    # Step 1D: Light-TripleGraph Store
    b_grp = box(11.35, 4.75, 4.10, 2.55, "Light-TripleGraph\n(Graf 3-Tingkat + 9 Tags)",
                "• Tier-0: 9 Clinical Tag Super-Nodes\n• Tier-1: Entitas & Relasi (K, V)\n• Tier-2: 551.349 Chunk Referensi\n• Tier-3: Konsep & Kode UMLS CUI\n\nUpdate Inkremental (G_user ∪ ΔG)\n→ 0× Rebuild RepoGraph", MAROON, MAROON_BG,
                badge="HYBRID GRAPH STORAGE", badge_bg=MAROON)

    # Small Tier-2 direct cache note under chunking
    b_cache = box(4.15, 4.70, 6.65, 0.80, "Pre-Built Static Tier-2 Cache (Sekali Bangun di HPC BRIN)",
                  "551.349 vektor (1.536-dim) + BM25 disimpan di disk • Dimuat <1 detik tanpa re-embedding", BLUE, BLUE_BG)

    arrow((3.65, 6.79), (4.10, 6.65), TEAL)
    arrow((3.65, 5.61), (4.10, 5.15), BLUE)
    arrow((7.05, 6.52), (7.50, 6.52), TEAL)
    arrow((10.85, 6.52), (11.30, 6.52), PURPLE)
    arrow((10.85, 5.10), (11.30, 5.25), BLUE, ls="--")

    # ==================== FASE 2: ONLINE RETRIEVAL (BOTTOM BAND) ====================
    # Step 2A: User Medical Query
    b_q = box(0.55, 1.35, 2.25, 1.95, "Pertanyaan\nMedis (Query)",
              "MCQ Klinis,\nPubMedQA,\nFact-Check,\natau Long-Form", DARK, "white")

    # Step 2B: LLM Call #1
    b_c1 = box(3.25, 1.35, 2.60, 1.95, "Dual-Level\nKeyword Extraction",
               "Ekstraksi Low-Level\n(entitas/obat/gen) &\nHigh-Level (topik klinis)\n+ Routing Clinical Tag", AMBER, AMBER_BG,
               badge="LLM CALL #1", badge_bg=AMBER)

    # Step 2C: Hybrid Graph Retrieval + Reranker Gate
    b_ret = box(6.30, 0.70, 3.25, 2.90, "Hybrid Graph Retrieval &\nNeural Relevance Gate",
                "1. Hybrid BM25 + Dense RRF\n2. Personalized PageRank (PPR)\n   & UMLS Multi-Hop Bridge\n3. MedCPT Cross-Encoder Gate\n   (σ ≥ 0,50 pangkas distraktor)\n4. Short-Alias Map [E1..En]\n   dalam Budget Token B=2000", TEAL, TEAL_BG,
                badge="0 LLM CALL (DETERMINISTIK)", badge_bg=TEAL)

    # Step 2D: LLM Call #2
    b_c2 = box(10.00, 1.35, 2.65, 1.95, "Task-Adaptive\nGrounded Synthesis",
               "Qwen3-32B-AWQ susun\njawaban klinis dengan\nsitasi alias [E1..En]\n(MCQ / Fact / Long-Form)", AMBER, AMBER_BG,
               badge="LLM CALL #2", badge_bg=AMBER)

    # Step 2E: Deterministic Citation Verifier & Final Output
    b_ver = box(13.10, 0.95, 2.40, 2.55, "Deterministic\nCitation Verifier",
                "• Expand [E1]→[T2/T3:ID]\n• Audit 100% ID terhadap\n  Light-TripleGraph\n• Hapus sitasi palsu\n\nOutput: Jawaban Medis\n+ Bukti Terverifikasi", MAROON, MAROON_BG,
                badge="ZERO HALLUCINATION", badge_bg=MAROON)

    arrow((2.85, 2.32), (3.20, 2.32), DARK)
    arrow((5.90, 2.32), (6.25, 2.32), AMBER)
    arrow((9.60, 2.32), (9.95, 2.32), TEAL)
    arrow((12.70, 2.32), (13.05, 2.32), AMBER)

    # Vertical cross-phase arrows connecting Light-TripleGraph -> Retrieval & Citation Verifier
    arrow((12.60, 4.70), (8.20, 3.65), MAROON, ls="--", lw=1.8, rad=0.14, lbl="Query Graf 3-Tier", lbl_off=(-0.4, 0.08))
    arrow((14.30, 4.70), (14.30, 3.56), MAROON, ls="--", lw=1.8, lbl="Audit ID", lbl_off=(0.65, 0.0))

    OUT.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout(pad=0.15)
    plt.savefig(OUT, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close()
    print(f"Saved pipeline flowchart -> {OUT} ({OUT.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    build_pipeline_flowchart()
