# MedLight-GraphRAG

**MedLight-GraphRAG** adalah kerangka ***Lightweight Medical Graph Retrieval-Augmented Generation*** hibrida berbasis model *open-weight* yang dikembangkan dan dievaluasi di infrastruktur **HPC Mahoni BRIN (Serpong)**.

Kerangka ini menggabungkan keunggulan terbaik dari dua penelitian utama (*the best of two worlds*):
- **Ketepatan & Keterlacakan Medis dari MedGraphRAG** *(Wu et al., ACL 2025)*: Struktur graf pengetahuan 3-tingkat (**Tier-1** Kasus Dinamis ↔ **Tier-2** 551K Buku Teks & StatPearls ↔ **Tier-3** Ontologi **Live NLM UMLS**), 9 *Clinical Tag Super-Nodes*, dan sitasi klinis berbasis bukti.
- **Efisiensi Token & Skalabilitas dari LightRAG** *(Guo et al., 2024)*: Pengindeksan modular *Key-Value* `(K, V)`, pencarian dua tingkat (*Low-Level* & *High-Level*), **konstan 2 panggilan LLM per kueri**, serta pembaruan korpus secara **inkremental (`0× rebuild`)**.
- **Peningkatan Kunci MedLight (`v1.5.0`)**: *Zero-LLM Clinical Semantic Chunking*, *Hybrid Search* (**BM25 + MedCPT + SapBERT** via *RRF*), *CUI-Anchored Deterministic Deduplication* (`−44%` s/d `−54%` duplikasi entitas), *Adaptive Neural Relevance Gate* (`MedCPT-Cross-Encoder`, $\sigma \ge 0.50$), *Short-Alias Citation Mapping* (`[E1]..[En]`), dan ***Deterministic Citation Verifier*** (anti-sitasi halusinasi).

---

## Alur Kerja Sistem

<p align="center">
  <img src="docs/alur_diagram_vertikal_medlight.png" alt="Alur Kerja Sistem MedLight-GraphRAG" width="680" />
</p>

---

## Pemetaan Graf Pengetahuan Nyata (3-Tingkat)

Contoh subgraf klinis multi-hop nyata (**Alzheimer's Disease — `E:C0002395`**) yang diekstrak langsung dari `Light-TripleGraph`, menghubungkan **Tier-0 Clinical Tags**, **Tier-1 Entitas & Relasi Klinis**, **Tier-2 Buku Teks & StatPearls**, dan **Tier-3 Live UMLS CUI**:

<p align="center">
  <img src="docs/graph_map_labeled_clinical_network.png" alt="Pemetaan Graf Pengetahuan 3-Tingkat MedLight-GraphRAG" width="900" />
</p>

> **Explorer Graf Interaktif (100% Offline):** Unduh dan buka [`docs/graph_map_interactive.html`](docs/graph_map_interactive.html) di browser untuk menjelajahi node, kode UMLS CUI, relasi klinis, dan referensi Tier-2 secara langsung.

---

## Stack Model & Korpus Pengetahuan (100% Open-Weight Lokal)

| Komponen | Implementasi | Keterangan |
| :--- | :--- | :--- |
| **Backbone LLM** | `Qwen/Qwen3-32B-AWQ` via **vLLM** | 1× NVIDIA A100-SXM4-40GB (`Qwen/Qwen3-8B` untuk uji banding A100 vs V100) |
| **Hybrid Retrieval** | `BM25` + `ncbi/MedCPT-Article-Encoder` + `SapBERT` | Indeks hibrida `1.536-dim` + leksikal *RRF* (`< 15 ms` pada 551K chunks) |
| **Neural Reranker** | `ncbi/MedCPT-Cross-Encoder` | *Adaptive Relevance Gate* ($\sigma \ge 0.50$) untuk memangkas distraktor |
| **Tier-2 RepoGraph** | `MedRAG/textbooks` (125.847) + `StatPearls` (425.502) | Total **`551.349` chunks** (`4,1 GB` *cache* persisten, dimuat `< 1 detik`) |
| **Tier-3 Ontologi** | **Live NLM UMLS UTS API** + `SQLite` Cache | `19.558` istilah / `8.288` CUI ter-*cache* (`3,48 dtk → 3,16 ms`) |

---

## Ringkasan Hasil Empiris Utama (`Qwen3-32B-AWQ`, A100-40GB, `B = 2.000`)

### 1. Evaluasi Pilot `v1.5.0` (5 Benchmark Medis, 100% 125K Textbooks)

| Benchmark | Naive RAG | LightRAG | MedGraphRAG | **MedLight `v1.5.0` (Ours)** | Efisiensi vs MedGraphRAG |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **MedQA** *(N=200)* | 77,5% *(Cit 0%)* | 81,0% *(Cit 0%)* | 73,5% *(Cit 26,8%)* | **81,5% ★** *(Cit **87,5%**)* | **−38,0% tok, 3,84× cepat** |
| **MedMCQA** *(N=200)* | 59,5% *(Cit 0%)* | 61,5% *(Cit 0%)* | 61,0% *(Cit 16,3%)* | **62,5% ★** *(Cit **95,0%**)* | **−22,6% tok, 3,42× cepat** |
| **HealthFC** *(N=200)* | 56,5% *(Cit 78%)* | 59,5% *(Cit 87,5%)* | 54,5% *(Cit 83,3%)* | **62,5% ★** *(Cit **95,0%**)* | **−55,2% tok, 4,14× cepat** |
| **PubMedQA** *(N=200)* | 63,0% *(Cit 85,5%)* | 70,0% *(Cit 91,5%)* | 63,0% *(Cit 44,5%)* | **68,0% / 70,0%** *(Cit **100%** ★)* | **−50,2% tok, 3,33× cepat** |
| **BioASQ** *(N=100)* | Cit 98,0% | Cit 95,0% | Cit 99,4% | **Cit 100,0% ★** | **−37,4% tok • Judge Win 89%–100%** |

### 2. Validasi Skala Penuh 100% (`551.349` Expanded Tier-2 Corpus)

| Benchmark Full Split | Naive RAG | LightRAG | MedGraphRAG | **MedLight `v1.5.0` (Ours)** | Efisiensi vs MedGraphRAG |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **MedQA Full** *(N=1.273)* | 75,02% *(Cit 0%)* | 76,98% *(Cit 0%)* | 73,76% *(Cit 33,2%)* | **76,36%** *(Cit **86,2%** ★)* | **−36,0% tok, 2,27× cepat** |
| **PubMedQA Full** *(N=1.000)* | 52,90% | 70,10% | 69,30% *(Cit 41,8%)* | **67,60%** *(Cit **99,4%** ★)* | **−49,8% tok, 1,85× cepat** |
| **MMLU-Med Full** *(N=1.089)* | 84,66% *(Cit 0%)* | 88,71% *(Cit 0%)* | 86,87% *(Cit 24,4%)* | **85,95%** *(Cit **92,5%** ★)* | **−25,1% tok, 1,95× cepat** |

### 3. Studi Ablasi 7 Komponen (Akurasi & Presisi Sitasi)

<p align="center">
  <img src="paper/figures/fig2_ablation_study.png" alt="Studi Ablasi 7 Komponen MedLight-GraphRAG" width="880" />
</p>

### 4. Efisiensi Pembaruan Korpus Inkremental (`0× Rebuild`)

<p align="center">
  <img src="paper/figures/fig3_incremental_savings.png" alt="Efisiensi Pembaruan Korpus Inkremental" width="680" />
</p>

---

## Struktur Repositori

```text
medlight-graphrag/
├── src/medlight_graphrag/     # Pipeline inti (chunking, hybrid_index, embeddings, umls_client, light_triple_graph, light_u_retrieval)
├── tests/                     # 9/9 unit test otomatis (pytest)
├── scripts/                   # Skrip indexing 551K, statistik McNemar, BioASQ Judge, GPU benchmark, & visualisasi graf
├── slurm/                     # Skrip batch Slurm untuk HPC Mahoni BRIN (A100 & V100)
├── data/benchmarks/           # 6 dataset benchmark evaluasi bersih + data/README.md
├── results/runs/              # Bukti audit prediksi per soal & ringkasan metrik (pilot + full-scale)
├── docs/                      # Living Document, pemetaan graf nyata (PNG + interactive HTML), & diagram alur
└── paper/                     # Manuskrip LaTeX Bahasa Indonesia & grafik publikasi (300 DPI)
```

---

## Cara Menjalankan & Reproduksi di HPC (Slurm)

### 1. Instalasi Lingkungan & Konfigurasi UMLS
```bash
git clone https://github.com/WinsenCoded/MedLight-GraphRAG.git
cd MedLight-GraphRAG
cp .env.example .env   # Isi UMLS_API_KEY pribadi Anda (jangan pernah commit .env!)

uv venv .venv --python 3.11
source .venv/bin/activate
uv pip install -e ".[hpc,dev]"
```

### 2. Verifikasi Unit Test (9/9 Passed, CPU)
```bash
OPENBLAS_NUM_THREADS=1 pytest -v
```

### 3. Bangun Indeks Tier-2 (`551K` Textbooks + StatPearls) & Jalankan Evaluasi Slurm
```bash
# 1. Unduh model & dataset
sbatch slurm/01_download_models.sbatch

# 2. Bangun cache Tier-2 diperluas (551.349 chunks: MedRAG + StatPearls)
sbatch slurm/01c_build_expanded_tier2_cache.sbatch

# 3. Verifikasi MedLight v1.5.0 (5 benchmark pilot + BioASQ LLM-as-a-Judge)
sbatch slurm/06_verify_v15_upgrades.sbatch

# 4. Validasi skala penuh 100% (MedQA 1.273, PubMedQA 1.000, MMLU-Med 1.089, HealthFC 1.235, MedMCQA 4.183)
sbatch slurm/07_full_benchmark_array.sbatch
```

### 4. Audit Independen Metrik & Uji Statistik McNemar
```bash
OPENBLAS_NUM_THREADS=1 python scripts/run_incremental_and_stats.py --budget-filter B2000
```

---

## Dokumentasi Lanjutan
- **Living Document & Riwayat ADR:** [`docs/LIVING_DOCUMENT.md`](docs/LIVING_DOCUMENT.md)
- **Manifest Data & Panduan Audit Hasil:** [`data/README.md`](data/README.md)
- **Ringkasan Pemetaan Graf Nyata:** [`docs/graph_mapping_summary.json`](docs/graph_mapping_summary.json)
