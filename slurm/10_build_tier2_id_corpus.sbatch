#!/bin/bash
#SBATCH --job-name=medlight-build-t2id
#SBATCH --account=student
#SBATCH --partition=interactive
#SBATCH --qos=interactive_gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:tesla:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=01:30:00
#SBATCH --output=/home/winsen/medlight-graphrag-id/logs/slurm-%x-%j.out
#SBATCH --error=/home/winsen/medlight-graphrag-id/logs/slurm-%x-%j.err

# ==============================================================================
# Build Persistent Native Indonesian Tier-2 Medical Corpus Index (BAAI/bge-m3 + BM25-ID)
# Indexes curated Alodokter Doctor Q&A + IndoHealth NCD + PNPK/PPK Kemenkes Seed
# into data_id/cache/tier2_id/ (0 LLM calls!) + seeds 80+ Indonesian UMLS CUI aliases.
# ==============================================================================
set -euo pipefail
unset SSL_CERT_FILE SSL_CERT_DIR REQUESTS_CA_BUNDLE CURL_CA_BUNDLE
cd /home/winsen/medlight-graphrag-id
mkdir -p logs data_id/cache/tier2_id

source /home/winsen/medlight-graphrag/.env 2>/dev/null || true
source /home/winsen/medlight-graphrag/.venv_gpu_cmp/bin/activate
export PYTHONPATH="/home/winsen/medlight-graphrag-id:/home/winsen/medlight-graphrag-id/src"
export HF_HOME="/home/winsen/medlight-graphrag/hf_cache"
export TMPDIR="/tmp/${USER}_job_${SLURM_JOB_ID}"
mkdir -p "$TMPDIR"
trap "rm -rf $TMPDIR 2>/dev/null || true" EXIT
export OPENBLAS_NUM_THREADS=4

nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
echo "[$(date)] Building persistent Indonesian Tier-2 Medical Corpus Cache (BAAI/bge-m3 + BM25-ID)..."

python scripts/build_tier2_id_corpus.py \
    --input-dir data_id/corpora \
    --out-dir data_id/cache/tier2_id \
    --model-id BAAI/bge-m3 \
    --umls-cache /home/winsen/medlight-graphrag/data/cache/umls_cache.sqlite \
    --seed-umls-live

echo "[$(date)] Persistent Indonesian Tier-2 Corpus Index SELESAI!"
