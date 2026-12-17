#!/bin/bash
#SBATCH --job-name=medlight-pilot
#SBATCH --account=student
#SBATCH --partition=a100-short           # Max 24 jam — cukup cepat masuk antrean backfill!
#SBATCH --qos=a100_1gpu                  # 1 GPU A100, maks 32 CPU, maks 120 GB RAM
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=24
#SBATCH --mem=112G
#SBATCH --time=10:00:00                  # 10 jam — sangat cukup dgn 8x parallel indexing!
#SBATCH --output=logs/slurm-%x-%j.out
#SBATCH --error=logs/slurm-%x-%j.err

# ==============================================================================
# PILOT EXPERIMENT PERTAMA DI NODE A100 (mahoni01):
# - Mencetak tipe & VRAM eksak A100 (40GB vs 80GB)
# - Menjalankan ke-4 Sistem (Naive RAG, Vanilla LightRAG, MedGraphRAG Repro, MedLight-GraphRAG)
#   pada PubMedQA & MedQA (pilot: 200 sampel) menggunakan Qwen/Qwen3-32B-AWQ
# - Otomatis menghasilkan grafik Pareto & tabel LaTeX awal!
# Submit: sbatch slurm/02b_pilot_compare_4systems.sbatch
# ==============================================================================
set -euo pipefail
mkdir -p logs results/runs

cd /home/winsen/medlight-graphrag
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

echo "=================================================================="
echo "[$(date)] Node: $(hostname) | Job ID: ${SLURM_JOB_ID}"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
echo "=================================================================="

MODEL_ID="${MODEL_ID:-Qwen/Qwen3-32B-AWQ}"
PORT=$((8000 + (SLURM_JOB_ID % 1000)))

echo "[$(date)] Starting vLLM server for ${MODEL_ID} on 127.0.0.1:${PORT}..."
vllm serve "$MODEL_ID" \
    --tensor-parallel-size 1 \
    --dtype auto \
    --max-model-len 16384 \
    --enable-prefix-caching \
    --gpu-memory-utilization 0.78 \
    --trust-remote-code \
    --host 127.0.0.1 \
    --port "$PORT" > "logs/vllm-pilot-${SLURM_JOB_ID}.log" 2>&1 &
VLLM_PID=$!

cleanup() {
    echo "[$(date)] Stopping vLLM server (PID=${VLLM_PID}) and cleaning ${TMPDIR}..."
    kill "$VLLM_PID" 2>/dev/null || true
    wait "$VLLM_PID" 2>/dev/null || true
    rm -rf "$TMPDIR" 2>/dev/null || true
}
trap cleanup EXIT

for i in $(seq 1 90); do
    if curl -sf "http://127.0.0.1:${PORT}/health" >/dev/null; then
        echo "[$(date)] vLLM server READY after $((i * 10))s!"
        break
    fi
    if ! kill -0 "$VLLM_PID" 2>/dev/null; then
        echo "[ERROR] vLLM crashed during startup! Last 50 lines:"
        tail -n 50 "logs/vllm-pilot-${SLURM_JOB_ID}.log"
        exit 1
    fi
    sleep 10
done

export OPENAI_BASE_URL="http://127.0.0.1:${PORT}/v1"
export OPENAI_API_KEY="EMPTY"

# Jalankan ke-4 sistem secara adil pada PubMedQA dan MedQA (pilot: 200 sampel)
for DATASET in pubmedqa medqa; do
    for SYS in naive_rag lightrag_vanilla medgraphrag_repro medlight_graphrag; do
        echo "------------------------------------------------------------------"
        echo "[$(date)] Running system=${SYS} on dataset=${DATASET} (pilot)..."
        python -m medlight_graphrag.evaluation.run_benchmark \
            --config configs/experiments.yaml \
            --system "$SYS" \
            --dataset "$DATASET" \
            --mode pilot \
            --model "$MODEL_ID" \
            --token-budget 1800 \
            --max-textbooks 2000 \
            --resume
    done
done

echo "[$(date)] Generating initial Pareto Frontier & LaTeX table..."
python analysis/generate_figures.py --runs-dir results/runs --out-dir paper/figures

echo "[$(date)] PILOT BENCHMARK SELESAI! Cek hasil di results/runs/*_summary.json dan paper/figures/"
