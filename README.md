# MedLight-GraphRAG

**MedLight-GraphRAG** adalah kerangka *Medical Graph Retrieval-Augmented Generation* hibrida yang menggabungkan:
- **Kemampuan Pipeline Klinis MedGraphRAG** (Wu et al., ACL 2025): *Semantic Chunking*, *Triple-Tier Grounding* (Tier-1 Kasus/Pengguna ↔ Tier-2 Literatur/Textbook ↔ Tier-3 Ontologi UMLS), hierarki *Clinical Tag Super-Nodes*, *Top-Down + Bottom-Up U-Retrieval*, dan sitasi medis terverifikasi.
- **Efisiensi Token & Skalabilitas LightRAG** (Guo et al., HKU): *Key-Value $(K, V)$ Profiling*, *Dual-Level Keyword Retrieval* (`<100` token), *Incremental Graph Union* ($G \cup \Delta G$), serta **konstan 2 LLM calls/query**.
- **Akselerasi Memori HPC (0 Tambahan Token LLM)**: *Ensemble Embedding* (`Qwen3-Embedding-8B` + `MedCPT`), *UMLS CUI-Anchored Deterministic Deduplication* (`SapBERT` + *Live UMLS UTS API* dengan cache SQLite lokal), *2-Hop Personalized PageRank*, *Neural Cross-Encoder Reranking* (`Qwen3-Reranker-8B`), dan *Deterministic Citation Verifier*.

---

## Langkah Cepat di Server HPC (Slurm)

### 1. Inspeksi Spesifikasi Server Slurm Anda (Pertama Kali)
Jalankan skrip diagnostik di login node HPC untuk mengetahui tipe GPU, nama partisi, batas walltime, dan modul software:
```bash
cd /home/winsen/medlight-graphrag
bash slurm/00_inspect_hpc.sh
```
Hasilnya akan menampilkan rekomendasi otomatis `--partition`, `--gres=gpu:...`, dan `HF_HOME` yang paling cocok untuk server Anda.

### 2. Instalasi Environment Python
```bash
conda create -n medlight-rag python=3.11 -y
conda activate medlight-rag
pip install -e ".[hpc,dev]"
# Opsional untuk Bio-NLP lokal tambahan:
# pip install -e ".[bionlp]"
```

### 3. Verifikasi Unit Tests (Dapat Dijalankan di CPU Login Node)
```bash
pytest -v
```

### 4. Unduh Bobot Model Open-Weight Gratis (Job CPU Slurm)
```bash
sbatch slurm/01_download_models.sbatch
```

### 5. Jalankan Eksperimen Benchmark & Ablasi via Slurm
```bash
# Single-node flagship 235B (Baichuan-M3-235B / Qwen3-235B-A22B)
sbatch slurm/02_serve_and_run_235b.sbatch

# Multi-node flagship 671B (DeepSeek-R1 / DeepSeek-V3 FP8 via Ray + vLLM)
sbatch slurm/03_serve_671b_ray.sbatch

# Job Array paralel untuk 5 benchmark + seluruh ablasi
sbatch slurm/04_benchmark_array.sbatch
```

### 6. Generate Grafik Pareto & Kompilasi Paper LaTeX (Bahasa Indonesia)
```bash
python analysis/generate_figures.py --runs-dir results/runs --out-dir paper/figures
cd paper && pdflatex main.tex && bibtex main && pdflatex main.tex && pdflatex main.tex
```

---

## Dokumentasi & Living Document
Seluruh riwayat perubahan, keputusan arsitektur (ADR), versi prompt, dan log eksperimen dicatat di [`docs/LIVING_DOCUMENT.md`](docs/LIVING_DOCUMENT.md).
