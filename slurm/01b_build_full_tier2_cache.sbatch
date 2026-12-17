#!/bin/bash
#SBATCH --job-name=medlight-t2full
#SBATCH --account=student
#SBATCH --partition=a100-short           # A100 mendukung driver CUDA 13.0 -> selesai dalam ~7-8 menit!
#SBATCH --qos=a100_1gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=00:30:00
#SBATCH --output=logs/slurm-%x-%j.out
#SBATCH --error=logs/slurm-%x-%j.err

# ==============================================================================
# Membangun 100% FULL Tier-2 Medical Textbook Cache (SEMUA ~125.847 chunk dari
# ke-18 buku teks medis MedRAG/textbooks!) ke data/cache/tier2_full/.
# Menjalankan di partisi 'interactive' (Tesla GPU kosong -> LANGSUNG JALAN tanpa
# perlu antre A100!). Sekali build (~10-15 mnt), lalu dipakai <1 dtk oleh SEMUA
# eksperimen A100!
# Submit: sbatch slurm/01b_build_full_tier2_cache.sbatch
# ==============================================================================
set -euo pipefail
mkdir -p logs data/cache/tier2_full

cd /home/winsen/medlight-graphrag
source .env 2>/dev/null || true
source .venv/bin/activate
export HF_HOME="/home/winsen/medlight-graphrag/hf_cache"
export OPENBLAS_NUM_THREADS=4

nvidia-smi --query-gpu=name,memory.total --format=csv
python scripts/build_full_tier2_cache.py --out-dir data/cache/tier2_full --batch-size 128
