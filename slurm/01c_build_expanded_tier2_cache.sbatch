#!/bin/bash
#SBATCH --job-name=medlight-t2exp
#SBATCH --account=student
#SBATCH --partition=a100-short
#SBATCH --qos=a100_1gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=24
#SBATCH --mem=112G
#SBATCH --time=03:00:00
#SBATCH --output=logs/slurm-%x-%j.out
#SBATCH --error=logs/slurm-%x-%j.err

# ==============================================================================
# Build 100% FULL Expanded Tier-2 Clinical RepoGraph Cache on A100:
#   - MedRAG/textbooks  : 125,847 chunks (REUSED from data/cache/tier2_full, 0 GPU time)
#   - MedRAG/statpearls : 301,202 chunks (embedded on A100 with MedCPT+SapBERT, ~18 min)
#   - TOTAL             : 427,049 authoritative clinical passages -> data/cache/tier2_expanded/
# Also pre-caches cais/mmlu (6 official medical subjects = 1,089 full test questions).
# ==============================================================================
set -euo pipefail
cd /home/winsen/medlight-graphrag
mkdir -p logs data/cache/tier2_expanded

source .env 2>/dev/null || true
source .venv/bin/activate
export HF_HOME="/home/winsen/medlight-graphrag/hf_cache"
export TMPDIR="/tmp/${USER}_job_${SLURM_JOB_ID}"
mkdir -p "$TMPDIR"
trap "rm -rf $TMPDIR 2>/dev/null || true" EXIT
export OPENBLAS_NUM_THREADS=4

nvidia-smi --query-gpu=name,memory.total --format=csv

echo "[$(date)] [1/2] Pre-caching cais/mmlu (6 medical subjects = 1,089 test questions)..."
python -c "
from medlight_graphrag.evaluation.datasets import load_hf_benchmark
items = load_hf_benchmark('mmlu_med', max_samples=0)
print(f'MMLU-Med cached successfully: {len(items)} full test questions')
"

echo "[$(date)] [2/2] Building 427,049-chunk Expanded Tier-2 Cache (Textbooks + StatPearls)..."
python scripts/build_full_tier2_cache.py \
    --out-dir data/cache/tier2_expanded \
    --corpora textbooks statpearls \
    --reuse-textbooks-dir data/cache/tier2_full \
    --batch-size 256

ls -lh data/cache/tier2_expanded/
echo "[$(date)] Expanded Tier-2 Cache (427K chunks) READY!"
