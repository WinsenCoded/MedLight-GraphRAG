# Perbandingan Performa GPU: NVIDIA A100-40GB vs Tesla V100-32GB (mahoni01)

| Metrik Benchmark (FP16 Identik) | **NVIDIA A100-SXM4-40GB** (`a100`) | **Tesla V100-PCIE-32GB** (`v100_mahoni01`) |
| :--- | :---: | :---: |
| **Host / Compute Cap.** | `a100` (SM 8.0) | `mahoni01` (SM 7.0) |
| **VRAM Total** | 39.7 GB | 31.7 GB |
| **1. Embedding Throughput** (`MedCPT+SapBERT`, 2.048 chunk) | **290.3 chunk/s** (7.05s) | **99.4 chunk/s** (20.60s) |
| **2. Neural Reranker** (`MedCPT-Cross-Encoder`, 50×20 pairs) | **195.1 pairs/s** (102.5 ms/q) | **130.8 pairs/s** (152.9 ms/q) |
| **3. LLM Generation Speed** (`Qwen3-8B` FP16, 20 MedQA) | **27.9 tok/s** | **19.9 tok/s** |
| **4. End-to-End MedLight Latency** (2 LLM Calls/Query) | **13.39 dtk/kueri** | **19.77 dtk/kueri** |
| **5. MedQA Accuracy (N=20)** *(verifikasi konsistensi)* | 75.0% | 75.0% |
| **6. Citation Precision (N=20)** | 40.0% | 40.0% |
| **7. Peak VRAM Usage (E2E)** | 17.37 GB | 19.35 GB |
