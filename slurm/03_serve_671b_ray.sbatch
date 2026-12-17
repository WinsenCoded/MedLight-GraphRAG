#!/bin/bash
#SBATCH --job-name=medlight-671b-ray
#SBATCH --partition=gpu                  # Ganti sesuai partisi multi-node GPU Anda
#SBATCH --nodes=2                        # 2x node (masing-masing 8x80GB GPU = 16 GPU total untuk DeepSeek-R1/V3 671B FP8)
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:8
#SBATCH --cpus-per-task=64
#SBATCH --mem=512G
#SBATCH --time=24:00:00
#SBATCH --output=logs/slurm-%x-%j.out
#SBATCH --error=logs/slurm-%x-%j.err

# ==============================================================================
# Multi-Node Ray + vLLM Serving untuk Flagship 671B MoE (DeepSeek-R1 / DeepSeek-V3 FP8)
# Jika klaster Anda memiliki 1 node 8x H200 (141GB = 1.12TB VRAM), cukup ubah --nodes=1 dan PP_SIZE=1!
# ==============================================================================
set -euo pipefail
mkdir -p logs results/runs

source .env 2>/dev/null || true
export HF_HOME="${HF_HOME:-/scratch/$USER/hf_cache}"

if command -v conda >/dev/null 2>&1; then
    eval "$(conda shell.bash hook)"
    conda activate medlight-rag
fi

MODEL_ID="${MODEL_ID:-deepseek-ai/DeepSeek-R1}"
DATASET="${DATASET:-medqa}"
SYSTEM="${SYSTEM:-medlight_graphrag}"
MODE="${MODE:-pilot}"
TP_SIZE=8
PP_SIZE="${SLURM_JOB_NUM_NODES}"
PORT=$((8100 + (SLURM_JOB_ID % 900)))
RAY_PORT=6379

# Resolve Head Node IP
NODES=$(scontrol show hostnames "$SLURM_JOB_NODELIST")
NODES_ARRAY=($NODES)
HEAD_NODE="${NODES_ARRAY[0]}"
HEAD_IP=$(srun --nodes=1 --ntasks=1 -w "$HEAD_NODE" hostname --ip-address | awk '{print $1}')
echo "[$(date)] Ray Head Node: ${HEAD_NODE} (${HEAD_IP}), Total Nodes: ${SLURM_JOB_NUM_NODES}"

# Start Ray Head
srun --nodes=1 --ntasks=1 -w "$HEAD_NODE" \
    ray start --head --node-ip-address="$HEAD_IP" --port="$RAY_PORT" \
    --num-cpus="$SLURM_CPUS_PER_TASK" --num-gpus=8 --block &
sleep 15

# Start Ray Workers on remaining nodes
for ((i = 1; i < SLURM_JOB_NUM_NODES; i++)); do
    WORKER_NODE="${NODES_ARRAY[$i]}"
    echo "[$(date)] Starting Ray worker on ${WORKER_NODE}..."
    srun --nodes=1 --ntasks=1 -w "$WORKER_NODE" \
        ray start --address="${HEAD_IP}:${RAY_PORT}" \
        --num-cpus="$SLURM_CPUS_PER_TASK" --num-gpus=8 --block &
done
sleep 20

# Launch distributed vLLM across Ray cluster
echo "[$(date)] Launching vLLM for ${MODEL_ID} (TP=${TP_SIZE}, PP=${PP_SIZE})..."
vllm serve "$MODEL_ID" \
    --distributed-executor-backend ray \
    --tensor-parallel-size "$TP_SIZE" \
    --pipeline-parallel-size "$PP_SIZE" \
    --max-model-len 32768 \
    --enable-prefix-caching \
    --gpu-memory-utilization 0.90 \
    --trust-remote-code \
    --host 127.0.0.1 \
    --port "$PORT" > "logs/vllm-671b-${SLURM_JOB_ID}.log" 2>&1 &
VLLM_PID=$!

cleanup() {
    kill "$VLLM_PID" 2>/dev/null || true
    ray stop --force 2>/dev/null || true
}
trap cleanup EXIT

for i in $(seq 1 180); do
    if curl -sf "http://127.0.0.1:${PORT}/health" >/dev/null; then
        echo "[$(date)] Distributed 671B vLLM server READY!"
        break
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
    --resume
