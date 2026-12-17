#!/bin/bash
#SBATCH --job-name=medlight-medmcqa-full
#SBATCH --account=student
#SBATCH --partition=a100-long
#SBATCH --qos=a100_1gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=24
#SBATCH --mem=112G
#SBATCH --time=64:00:00
#SBATCH --output=logs/slurm-%x-%j.out
#SBATCH --error=logs/slurm-%x-%j.err

# ==============================================================================
# MedLight-GraphRAG v1.5.0 — 100% FULL MedMCQA Validation Split (4,183 items)
# Tier-2 Corpus: 427,049 chunks (100% MedRAG/textbooks + 100% MedRAG/statpearls)
# ==============================================================================
set -euo pipefail
cd /home/winsen/medlight-graphrag
mkdir -p logs results/runs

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
PORT=8360

vllm serve "$MODEL_ID" \
    --tensor-parallel-size 1 \
    --dtype auto \
    --max-model-len 16384 \
    --enable-prefix-caching \
    --gpu-memory-utilization 0.78 \
    --trust-remote-code \
    --host 127.0.0.1 \
    --port "$PORT" > "logs/vllm-medmcqa-full-${SLURM_JOB_ID}.log" 2>&1 &
VLLM_PID=$!
trap "kill $VLLM_PID 2>/dev/null || true; rm -rf $TMPDIR 2>/dev/null || true" EXIT

until curl -sf "http://127.0.0.1:${PORT}/health" >/dev/null; do
    sleep 10
done

export OPENAI_BASE_URL="http://127.0.0.1:${PORT}/v1"
export OPENAI_API_KEY="EMPTY"

for SYS in naive_rag lightrag_vanilla medgraphrag_repro medlight_graphrag; do
    echo "[$(date)] FULL SPLIT (4,183): ${SYS} on medmcqa (Tier-2=427K, B=2000)..."
    python -m medlight_graphrag.evaluation.run_benchmark \
        --config configs/experiments.yaml \
        --system "$SYS" \
        --dataset medmcqa \
        --mode full \
        --model "$MODEL_ID" \
        --token-budget 2000 \
        --relevance-threshold 0.50 \
        --tag-suffix v15_t2exp \
        --tier2-cache data/cache/tier2_expanded \
        --graph-cache-dir data/cache/graphs_full_t2exp \
        --resume
done

echo "[$(date)] FULL MedMCQA (4,183) SELESAI!"
