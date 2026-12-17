#!/bin/bash
#SBATCH --job-name=medlight-extra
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
# Jalankan SETELAH Job Array 34826 selesai:
# 1. Incremental Update Stress Test (+10%, +25%, +50% dokumen klinis baru)
# 2. BioASQ Long-Form Position-Debiased LLM-as-a-Judge (Prompt P5)
# 3. Regenerate seluruh grafik Pareto, Ablasi & tabel LaTeX final paper!
# Submit: sbatch slurm/05_incremental_and_bioasq_judge.sbatch
# ==============================================================================
set -euo pipefail
cd /home/winsen/medlight-graphrag
mkdir -p logs results/runs paper/tables paper/figures

source .env 2>/dev/null || true
source .venv/bin/activate
export HF_HOME="/home/winsen/medlight-graphrag/hf_cache"
export TMPDIR="/tmp/${USER}_job_${SLURM_JOB_ID}"
export TRITON_CACHE_DIR="${TMPDIR}/triton_cache"
export VLLM_CACHE_ROOT="${TMPDIR}/vllm_cache"
mkdir -p "$TMPDIR" "$TRITON_CACHE_DIR" "$VLLM_CACHE_ROOT"
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export VLLM_USE_FLASHINFER_SAMPLER=0
export OPENBLAS_NUM_THREADS=4

MODEL_ID="${MODEL_ID:-Qwen/Qwen3-32B-AWQ}"
PORT=$((8400 + (SLURM_JOB_ID % 500)))

vllm serve "$MODEL_ID" \
    --tensor-parallel-size 1 \
    --dtype auto \
    --max-model-len 16384 \
    --enable-prefix-caching \
    --gpu-memory-utilization 0.78 \
    --trust-remote-code \
    --host 127.0.0.1 \
    --port "$PORT" > "logs/vllm-extra-${SLURM_JOB_ID}.log" 2>&1 &
VLLM_PID=$!
trap "kill $VLLM_PID 2>/dev/null || true; rm -rf $TMPDIR 2>/dev/null || true" EXIT

until curl -sf "http://127.0.0.1:${PORT}/health" >/dev/null; do
    sleep 10
done

export OPENAI_BASE_URL="http://127.0.0.1:${PORT}/v1"
export OPENAI_API_KEY="EMPTY"

echo "[$(date)] [1/3] Running Incremental Update Stress Test (+10%, +25%, +50%)..."
python scripts/run_incremental_stress_test.py --model "$MODEL_ID" --base-docs 80

echo "[$(date)] [2/3] Running BioASQ Position-Debiased LLM-as-a-Judge..."
python scripts/run_bioasq_judge.py --judge-model "$MODEL_ID" --budget 2000 --mode pilot --max-eval 100

echo "[$(date)] [3/3] Regenerating Final Paper Figures & LaTeX Tables..."
python analysis/generate_figures.py --runs-dir results/runs --out-dir paper/figures
python scripts/run_incremental_and_stats.py

echo "[$(date)] SEMUA EKSPERIMEN PELENGKAP PAPER SELESAI!"
