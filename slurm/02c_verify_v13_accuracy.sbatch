#!/bin/bash
#SBATCH --job-name=medlight-v13
#SBATCH --account=student
#SBATCH --partition=a100-short
#SBATCH --qos=a100_1gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=24
#SBATCH --mem=112G
#SBATCH --time=06:00:00
#SBATCH --output=logs/slurm-%x-%j.out
#SBATCH --error=logs/slurm-%x-%j.err

# ==============================================================================
# OPSI 1 — VERIFIKASI LONJAKAN AKURASI v1.3.0:
# 1. Full sibling-chunk recovery (tidak ada lagi Results PubMed terpotong)
# 2. Stratified 12.000 multi-textbook chunks (InternalMed, Pharmacology, Pathology, dll.)
# 3. Query-time Live UMLS Tier-3 grounding ([T3:CUI] asli di MedQA & PubMedQA)
# 4. Eliminasi prompt-echo [T2:tb_14] -> target Citation Precision > 95%
# Submit: sbatch slurm/02c_verify_v13_accuracy.sbatch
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
echo "[$(date)] v1.3.0 Accuracy Verification | Node: $(hostname) | Job: ${SLURM_JOB_ID}"
nvidia-smi --query-gpu=name,memory.total --format=csv
echo "=================================================================="

MODEL_ID="${MODEL_ID:-Qwen/Qwen3-32B-AWQ}"
PORT=$((8000 + (SLURM_JOB_ID % 1000)))

vllm serve "$MODEL_ID" \
    --tensor-parallel-size 1 \
    --dtype auto \
    --max-model-len 16384 \
    --enable-prefix-caching \
    --gpu-memory-utilization 0.78 \
    --trust-remote-code \
    --host 127.0.0.1 \
    --port "$PORT" > "logs/vllm-v13-${SLURM_JOB_ID}.log" 2>&1 &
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
        tail -n 50 "logs/vllm-v13-${SLURM_JOB_ID}.log"
        exit 1
    fi
    sleep 10
done

export OPENAI_BASE_URL="http://127.0.0.1:${PORT}/v1"
export OPENAI_API_KEY="EMPTY"

# Gunakan token budget B=2000 (fresh run tag B2000 agar tidak bentrok dengan B1800)
# 1. PubMedQA (N=200): MedLight-GraphRAG v1.3.0 vs Naive RAG (target > 0.72!)
for SYS in medlight_graphrag naive_rag; do
    echo "------------------------------------------------------------------"
    echo "[$(date)] Running v1.3.0 system=${SYS} on pubmedqa (N=200, 12k multi-textbooks)..."
    python -m medlight_graphrag.evaluation.run_benchmark \
        --config configs/experiments.yaml \
        --system "$SYS" \
        --dataset pubmedqa \
        --mode pilot \
        --model "$MODEL_ID" \
        --token-budget 2000 \
        --max-textbooks 12000 \
        --resume
done

# 2. MedQA (N=200): MedLight-GraphRAG v1.3.0 (dengan Live UMLS [T3:CUI] + 12k multi-textbooks!)
echo "------------------------------------------------------------------"
echo "[$(date)] Running v1.3.0 system=medlight_graphrag on medqa (N=200, 12k multi-textbooks + Live UMLS)..."
python -m medlight_graphrag.evaluation.run_benchmark \
    --config configs/experiments.yaml \
    --system medlight_graphrag \
    --dataset medqa \
    --mode pilot \
    --model "$MODEL_ID" \
    --token-budget 2000 \
    --max-textbooks 12000 \
    --resume

echo "[$(date)] Updating Pareto Frontier & LaTeX table..."
python analysis/generate_figures.py --runs-dir results/runs --out-dir paper/figures

echo "[$(date)] v1.3.0 VERIFICATION SELESAI!"
