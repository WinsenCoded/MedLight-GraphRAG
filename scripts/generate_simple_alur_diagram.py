"""Generate a clean, modern, concise 16:9 300-DPI PNG diagram of the MedLight-GraphRAG workflow
(2 balanced horizontal rows: 4 steps Indexing + 5 steps Query Answering, projector-friendly large typography)."""

from __future__ import annotations

from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle


OUT = Path("/home/winsen/medlight-graphrag/docs/alur_diagram_medlight.png")


def build_diagram() -> None:
    fig, ax = plt.subplots(figsize=(16, 8.2), dpi=300, facecolor="white")
    ax.set_xlim(0, 16)
    ax.set_ylim(0, 8.2)
    ax.axis("off")

    MAROON = "#7F1D1D"
    MAROON_MID = "#991B1B"
    MAROON_BG = "#FEF2F2"
    TEAL = "#0F766E"
    TEAL_BG = "#F0FDFA"
    SLATE = "#1E293B"
    MUTED = "#475569"
    BORDER = "#CBD5E1"
    AMBER = "#B45309"
    AMBER_BG = "#FFFBEB"

    # Header
    ax.text(8.0, 7.82, "Alur Kerja Sistem MedLight-GraphRAG",
            ha="center", va="center", fontsize=18.5, fontweight="bold", color=SLATE, family="DejaVu Sans")
    ax.text(8.0, 7.42, "Graf Pengetahuan Medis 3-Tingkat  •  Konstan 2× Panggilan LLM  •  Verifikasi Sitasi Otomatis",
            ha="center", va="center", fontsize=10.8, color=MUTED, family="DejaVu Sans")

    # Two subtle horizontal section panels
    p1 = FancyBboxPatch((0.35, 4.30), 15.30, 2.80, boxstyle="round,pad=0.04,rounding_size=0.18",
                        facecolor="#F8FAFC", edgecolor=BORDER, lw=1.3, zorder=1)
    p2 = FancyBboxPatch((0.35, 0.40), 15.30, 3.25, boxstyle="round,pad=0.04,rounding_size=0.18",
                        facecolor="#F8FAFC", edgecolor=BORDER, lw=1.3, zorder=1)
    ax.add_patch(p1)
    ax.add_patch(p2)

    ax.text(0.68, 6.80, "TAHAP 1  —  PEMBANGUNAN GRAF PENGETAHUAN (SEKALI / TAMBAH DATA BARU)",
            ha="left", va="center", fontsize=10.5, fontweight="bold", color=TEAL, family="DejaVu Sans", zorder=3)
    ax.text(0.68, 3.35, "TAHAP 2  —  PROSES MENJAWAB PERTANYAAN MEDIS (KONSTAN 2× PANGGILAN LLM)",
            ha="left", va="center", fontsize=10.5, fontweight="bold", color=MAROON_MID, family="DejaVu Sans", zorder=3)

    def draw_card(x: float, y: float, w: float, h: float, num: str, title: str, body: str,
                  edge: str, bg: str, num_bg: str) -> None:
        card = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.04,rounding_size=0.16",
                              facecolor=bg, edgecolor=edge, lw=2.0, zorder=4)
        ax.add_patch(card)
        # Number circle badge on top-left
        cx, cy = x + 0.36, y + h - 0.36
        circ = Circle((cx, cy), 0.23, facecolor=num_bg, edgecolor="white", lw=1.6, zorder=6)
        ax.add_patch(circ)
        ax.text(cx, cy, num, ha="center", va="center", fontsize=10.2, fontweight="bold",
                color="white", family="DejaVu Sans", zorder=7)

        # Title next to number badge
        ax.text(x + 0.72, y + h - 0.37, title, ha="left", va="center", fontsize=10.2,
                fontweight="bold", color=edge, family="DejaVu Sans", zorder=6)

        # Divider line
        ax.plot([x + 0.18, x + w - 0.18], [y + h - 0.72, y + h - 0.72],
                color=edge, alpha=0.22, lw=1.0, zorder=5)

        # Crisp short body
        ax.text(x + w / 2, y + (h - 0.76) / 2, body, ha="center", va="center", fontsize=9.1,
                color=SLATE, family="DejaVu Sans", linespacing=1.45, zorder=6)

    def draw_arrow(p1_xy: tuple[float, float], p2_xy: tuple[float, float],
                   color: str = "#334155", ls: str = "-", lw: float = 2.4, rad: float = 0.0,
                   lbl: str = "", lbl_off: tuple[float, float] = (0, 0)) -> None:
        arr = FancyArrowPatch(p1_xy, p2_xy, connectionstyle=f"arc3,rad={rad}",
                              arrowstyle="-|>", mutation_scale=18, lw=lw, linestyle=ls, color=color, zorder=8)
        ax.add_patch(arr)
        if lbl:
            mx = (p1_xy[0] + p2_xy[0]) / 2 + lbl_off[0]
            my = (p1_xy[1] + p2_xy[1]) / 2 + lbl_off[1]
            ax.text(mx, my, lbl, ha="center", va="center", fontsize=8.4, fontweight="bold", color=color,
                    bbox=dict(boxstyle="round,pad=0.20", facecolor="white", edgecolor=color, lw=0.9), zorder=9)

    # ==================== ROW 1: 4 CARDS (TAHAP 1) ====================
    r1_w, r1_h, r1_y = 3.30, 1.92, 4.58
    r1_xs = [0.68, 4.46, 8.24, 12.02]
    row1 = [
        ("1", "Input Data 3-Tier",
         "• Tier 1: Kasus / Dokumen\n• Tier 2: 551K Buku Teks\n• Tier 3: Kamus UMLS",
         TEAL, "white", TEAL),
        ("2", "Potong & Indeks",
         "• Chunking tanpa LLM (0×)\n• Hybrid Search:\n  BM25 + MedCPT + SapBERT",
         TEAL, "white", TEAL),
        ("3", "Ekstraksi & UMLS",
         "• Qwen3-32B ekstrak relasi\n• Samakan sinonim ke CUI\n• Kelola ke 9 Clinical Tags",
         TEAL, "white", TEAL),
        ("4", "Light-TripleGraph",
         "• Graf 3-Tingkat terhubung\n• Update data inkremental\n  (0× bangun ulang graf)",
         MAROON_MID, MAROON_BG, MAROON_MID),
    ]
    for x, (num, title, body, edge, bg, nbg) in zip(r1_xs, row1):
        draw_card(x, r1_y, r1_w, r1_h, num, title, body, edge, bg, nbg)

    for i in range(3):
        draw_arrow((r1_xs[i] + r1_w + 0.06, r1_y + r1_h / 2),
                   (r1_xs[i + 1] - 0.06, r1_y + r1_h / 2), color=TEAL)

    # ==================== ROW 2: 5 CARDS (TAHAP 2) ====================
    r2_w, r2_h, r2_y = 2.66, 2.30, 0.72
    r2_xs = [0.68, 3.70, 6.72, 9.74, 12.76]
    row2 = [
        ("1", "Pertanyaan",
         "Soal klinis MCQ,\nPubMedQA,\nCek Fakta, atau\nBioASQ",
         SLATE, "white", SLATE),
        ("2", "Kata Kunci",
         "[LLM Call #1]\n\nAmbil kata kunci\nspesifik & topik\nklinis utama",
         AMBER, AMBER_BG, AMBER),
        ("3", "Cari & Saring",
         "• Hybrid RRF + Graf\n  & UMLS Multi-Hop\n• Cross-Encoder\n  buang distraktor",
         TEAL, TEAL_BG, TEAL),
        ("4", "Susun Jawab",
         "[LLM Call #2]\n\nQwen3-32B jawab\ndengan sitasi bukti\n(Budget 2K token)",
         AMBER, AMBER_BG, AMBER),
        ("5", "Cek Sitasi",
         "Audit 100% ID\nsumber ke graf\n\n→ Jawaban Final\nTerverifikasi",
         MAROON, MAROON_BG, MAROON),
    ]
    for x, (num, title, body, edge, bg, nbg) in zip(r2_xs, row2):
        draw_card(x, r2_y, r2_w, r2_h, num, title, body, edge, bg, nbg)

    for i in range(4):
        draw_arrow((r2_xs[i] + r2_w + 0.05, r2_y + r2_h / 2),
                   (r2_xs[i + 1] - 0.05, r2_y + r2_h / 2), color=SLATE)

    # Clean dashed connectors from Light-TripleGraph (Card 4 top) -> Cari & Saring (Card 3 bottom) & Cek Sitasi (Card 5 bottom)
    draw_arrow((13.00, r1_y - 0.06), (8.05, r2_y + r2_h + 0.08),
               color=MAROON_MID, ls="--", lw=2.0, rad=0.12, lbl="Akses Graf 3-Tingkat", lbl_off=(-0.35, 0.05))
    draw_arrow((14.10, r1_y - 0.06), (14.10, r2_y + r2_h + 0.08),
               color=MAROON_MID, ls="--", lw=2.0, lbl="Validasi Sumber", lbl_off=(0.95, 0.05))

    OUT.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout(pad=0.15)
    plt.savefig(OUT, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close()
    print(f"Saved clean alur diagram -> {OUT} ({OUT.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    build_diagram()
