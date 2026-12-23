"""Generate a crisp, clean vertical top-to-bottom pipeline diagram for MedLight-GraphRAG at 300 DPI."""

from __future__ import annotations

from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch


OUT = Path("/home/winsen/medlight-graphrag/docs/alur_diagram_vertikal_medlight.png")


def build_vertical_diagram() -> None:
    steps = [
        (
            "Data Medis 3-Tingkat (Tier 1, 2, 3)",
            "Kasus/abstrak pasien, 551 ribu teks buku medis & StatPearls, serta kamus UMLS",
        ),
        (
            "Pemecahan Teks Klinis (Zero-LLM Chunking)",
            "Dokumen dipecah otomatis per bagian klinis tanpa memanggil LLM",
        ),
        (
            "Indeks Hibrida (BM25 + Dual Embedding)",
            "Gabungan pencarian kata persis (BM25) dan makna medis (MedCPT & SapBERT)",
        ),
        (
            "Light-TripleGraph & Penyatuan Istilah UMLS",
            "Ekstraksi konsep & relasi medis, samakan sinonim UMLS, bagi ke 9 kategori klinis",
        ),
        (
            "Pembaruan Graf Inkremental",
            "Data medis baru langsung ditambahkan ke graf tanpa membangun ulang dari awal",
        ),
        (
            "Ekstraksi Kata Kunci 2-Level (LLM Call #1)",
            "Ambil kata kunci spesifik (obat/gen), topik klinis utama, dan kategori medis",
        ),
        (
            "Pencarian Hibrida & Penyaringan Bukti",
            "Telusuri graf 3-tingkat, lalu buang konteks yang tidak relevan (batas 2.000 token)",
        ),
        (
            "Penyusunan Jawaban (LLM Call #2) + Cek Sitasi",
            "Qwen3-32B menjawab bersumber bukti, lalu seluruh sitasi diaudit otomatis ke graf",
        ),
    ]

    n = len(steps)
    box_w = 8.4
    box_h = 0.88
    gap = 0.34
    pad_x = 0.30
    pad_y = 0.28

    total_w = box_w + 2 * pad_x
    total_h = n * box_h + (n - 1) * gap + 2 * pad_y

    fig, ax = plt.subplots(figsize=(total_w * 0.85, total_h * 0.85), dpi=300, facecolor="white")
    ax.set_xlim(0, total_w)
    ax.set_ylim(0, total_h)
    ax.axis("off")

    FILL = "#DDEEFF"
    EDGE = "#0F294A"
    TEXT_TITLE = "#0B192C"
    TEXT_SUB = "#1E293B"

    for i, (title, sub) in enumerate(steps):
        y_top = total_h - pad_y - i * (box_h + gap)
        y_bot = y_top - box_h

        rect = FancyBboxPatch(
            (pad_x, y_bot), box_w, box_h,
            boxstyle="round,pad=0.02,rounding_size=0.14",
            facecolor=FILL, edgecolor=EDGE, linewidth=2.0, zorder=3,
        )
        ax.add_patch(rect)

        ax.text(
            total_w / 2, y_bot + box_h * 0.65, title,
            ha="center", va="center", fontsize=12.6, fontweight="bold",
            color=TEXT_TITLE, family="DejaVu Sans", zorder=5,
        )
        ax.text(
            total_w / 2, y_bot + box_h * 0.26, sub,
            ha="center", va="center", fontsize=9.5, fontweight="normal",
            color=TEXT_SUB, family="DejaVu Sans", zorder=5,
        )

        if i < n - 1:
            arr = FancyArrowPatch(
                (total_w / 2, y_bot - 0.02),
                (total_w / 2, y_bot - gap + 0.02),
                arrowstyle="-|>", mutation_scale=16,
                linewidth=2.2, color=EDGE, zorder=4,
            )
            ax.add_patch(arr)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout(pad=0.12)
    plt.savefig(OUT, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close()
    print(f"Restored previous vertical diagram -> {OUT} ({OUT.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    build_vertical_diagram()
