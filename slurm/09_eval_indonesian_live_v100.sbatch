#!/bin/bash
#SBATCH --job-name=medlight-id-live
#SBATCH --account=student
#SBATCH --partition=interactive
#SBATCH --qos=interactive_gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:tesla:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --output=/home/winsen/medlight-graphrag-id/logs/slurm-%x-%j.out
#SBATCH --error=/home/winsen/medlight-graphrag-id/logs/slurm-%x-%j.err

# ==============================================================================
# Live GPU Evaluation of MedLight-GraphRAG Bahasa Indonesia (Phase 1 & Phase 2)
# Runs strictly inside isolated worktree /home/winsen/medlight-graphrag-id
# Reuses already-built .venv_gpu_cmp (PyTorch 2.6.0+cu118) + HF cache on mahoni01!
# ==============================================================================
set -euo pipefail
unset SSL_CERT_FILE SSL_CERT_DIR REQUESTS_CA_BUNDLE CURL_CA_BUNDLE
cd /home/winsen/medlight-graphrag-id
mkdir -p logs results/runs_id

source /home/winsen/medlight-graphrag/.env 2>/dev/null || true
source /home/winsen/medlight-graphrag/.venv_gpu_cmp/bin/activate
export PYTHONPATH="/home/winsen/medlight-graphrag-id/src"
export HF_HOME="/home/winsen/medlight-graphrag/hf_cache"
export TMPDIR="/tmp/${USER}_job_${SLURM_JOB_ID}"
mkdir -p "$TMPDIR"
trap "rm -rf $TMPDIR 2>/dev/null || true" EXIT
export OPENBLAS_NUM_THREADS=4

nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
echo "[$(date)] Starting Live GPU Evaluation: MedLight-GraphRAG Bahasa Indonesia (Phase 1 vs Phase 2)..."

python scripts/eval_indonesian_live.py \
    --model Qwen/Qwen3-8B \
    --tier2-cache /home/winsen/medlight-graphrag/data/cache/tier2_expanded \
    --umls-cache /home/winsen/medlight-graphrag/data/cache/umls_cache.sqlite \
    --out-dir results/runs_id

echo "[$(date)] Evaluasi Live Bahasa Indonesia SELESAI!"
