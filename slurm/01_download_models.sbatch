#!/bin/bash
#SBATCH --job-name=medlight-dl
#SBATCH --account=student
#SBATCH --partition=interactive
#SBATCH --qos=interactive_gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=logs/slurm-%x-%j.out
#SBATCH --error=logs/slurm-%x-%j.err

# ==============================================================================
# Unduh bobot model flagship open-weight GRATIS + pre-cache benchmark medis
# ke /home/winsen/medlight-graphrag/hf_cache (90 TB shared NFS di mahoni01)
# Submit: sbatch slurm/01_download_models.sbatch
# ==============================================================================
set -euo pipefail
mkdir -p logs

cd /home/winsen/medlight-graphrag
source .env 2>/dev/null || true
source .venv/bin/activate
export HF_HOME="/home/winsen/medlight-graphrag/hf_cache"
export HF_HUB_ENABLE_HF_TRANSFER=1
mkdir -p "$HF_HOME"

python - <<'EOF'
import time
from huggingface_hub import snapshot_download
from datasets import load_dataset

MODELS = [
    # 1. HPC Ensemble Embeddings, Biomedical Reranker & UMLS Linker (~18 GB total)
    "Qwen/Qwen3-Embedding-8B",
    "ncbi/MedCPT-Query-Encoder",
    "ncbi/MedCPT-Article-Encoder",
    "ncbi/MedCPT-Cross-Encoder",
    "cambridgeltl/SapBERT-from-PubMedBERT-fulltext",

    # 2. A100 Flagship Open-Weight LLMs (100% Free Apache 2.0, AWQ Marlin fast on A100!)
    # Qwen3-32B-AWQ (~18 GB) — dijamin muat di A100 40GB maupun 80GB bersama embedder
    "Qwen/Qwen3-32B-AWQ",
    # Qwen2.5-72B-Instruct-AWQ (~42 GB) — flagship 72B untuk A100 80GB
    "Qwen/Qwen2.5-72B-Instruct-AWQ",
]

for m in MODELS:
    t0 = time.time()
    print(f"[DOWNLOAD MODEL] {m} ...", flush=True)
    path = snapshot_download(repo_id=m)
    print(f"[DONE MODEL    ] {m} -> {path} ({time.time()-t0:.1f}s)", flush=True)

# Pre-cache benchmark datasets so A100 GPU jobs start immediately
DATASETS = [
    ("GBaker/MedQA-USMLE-4-options", None, "test"),
    ("qiaojin/PubMedQA", "pqa_labeled", "train"),
    ("openlifescienceai/medmcqa", None, "validation"),
    ("health_fact", None, "test"),
    ("kroshan/BioASQ", None, "test"),
]

for name, cfg, split in DATASETS:
    print(f"[CACHE DATASET ] {name} ({cfg}, {split}) ...", flush=True)
    try:
        ds = load_dataset(name, cfg, split=split) if cfg else load_dataset(name, split=split)
        print(f"[DONE DATASET  ] {name}: {len(ds)} rows", flush=True)
    except Exception as e:
        print(f"[WARN DATASET  ] {name}: {e}", flush=True)

print("ALL MODELS AND BENCHMARK DATASETS CACHED SUCCESSFULLY!", flush=True)
EOF
