#!/bin/bash
#SBATCH --job-name=medlight-a100
#SBATCH --account=student
#SBATCH --partition=a100-medium          # Max 2 hari (a100-short: 1 hari, a100-long: 3 hari)
#SBATCH --qos=a100_1gpu                  # Sesuai hasil sacctmgr mahoni01
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:a100:1                # 1x A100 GPU sesuai QOS a100_1gpu
#SBATCH --cpus-per-task=24
#SBATCH --mem=112G                       # Aman di bawah batas QOS a100_1gpu (120G)
#SBATCH --time=24:00:00
#SBATCH --output=logs/slurm-%x-%j.out
#SBATCH --error=logs/slurm-%x-%j.err

# ==============================================================================
# mahoni01 A100 Slurm Runner — vLLM Serving + MedLight-GraphRAG Benchmark
# Contoh submit:
#   sbatch --export=ALL,MODEL_ID="Qwen/Qwen3-32B",DATASET="medqa",SYSTEM="medlight_graphrag",MODE="pilot" slurm/02_serve_and_run_235b.sbatch
# ==============================================================================
set -euo pipefail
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

echo "[$(date)] Node: $(hostname) | GPU Info:"
nvidia-smi --query-gpu=name,memory.total --format=csv

MODEL_ID="${MODEL_ID:-Qwen/Qwen3-32B-AWQ}"
DATASET="${DATASET:-medqa}"
SYSTEM="${SYSTEM:-medlight_graphrag}"
MODE="${MODE:-pilot}"
ABLATION="${ABLATION:-none}"
TOKEN_BUDGET="${TOKEN_BUDGET:-3000}"
TP_SIZE="${TP_SIZE:-1}"
DTYPE="${DTYPE:-auto}"
GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.78}"
EXTRA_VLLM_ARGS="${EXTRA_VLLM_ARGS:-}"
PORT=$((8000 + (SLURM_JOB_ID % 1000)))

echo "[$(date)] Starting vLLM server on 127.0.0.1:${PORT} for ${MODEL_ID} (TP=${TP_SIZE}, util=${GPU_MEM_UTIL})..."
vllm serve "$MODEL_ID" \
    --tensor-parallel-size "$TP_SIZE" \
    --dtype "$DTYPE" \
    --max-model-len 16384 \
    --enable-prefix-caching \
    --gpu-memory-utilization "$GPU_MEM_UTIL" \
    --trust-remote-code \
    --host 127.0.0.1 \
    --port "$PORT" \
    $EXTRA_VLLM_ARGS > "logs/vllm-${SLURM_JOB_ID}.log" 2>&1 &
VLLM_PID=$!

cleanup() {
    echo "[$(date)] Shutting down vLLM server (PID=${VLLM_PID})..."
    kill "$VLLM_PID" 2>/dev/null || true
    wait "$VLLM_PID" 2>/dev/null || true
}
trap cleanup EXIT

for i in $(seq 1 90); do
    if curl -sf "http://127.0.0.1:${PORT}/health" >/dev/null; then
        echo "[$(date)] vLLM server READY after $((i * 10))s!"
        break
    fi
    if ! kill -0 "$VLLM_PID" 2>/dev/null; then
        echo "[ERROR] vLLM crashed during startup! Last 50 lines:"
        tail -n 50 "logs/vllm-${SLURM_JOB_ID}.log"
        exit 1
    fi
    sleep 10
done

export OPENAI_BASE_URL="http://127.0.0.1:${PORT}/v1"
export OPENAI_API_KEY="EMPTY"

python -m medlight_graphrag.evaluation.run_benchmark \
    --config configs/experiments.yaml \
    --system "$SYSTEM" \
    --dataset "$DATASET" \
    --mode "$MODE" \
    --model "$MODEL_ID" \
    --ablation "$ABLATION" \
    --token-budget "$TOKEN_BUDGET" \
    --resume

echo "[$(date)] Job selesai!"
