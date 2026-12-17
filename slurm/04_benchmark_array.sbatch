#!/bin/bash
#SBATCH --job-name=medlight-bench-arr
#SBATCH --account=student
#SBATCH --partition=a100-short           # 18 jam cukup untuk 1 benchmark + 7 ablasi + 4 budget (lebih cepat masuk backfill!)
#SBATCH --qos=a100_1gpu
#SBATCH --array=0-4                      # 5 benchmark medis
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=24
#SBATCH --mem=112G                       # Aman di bawah batas QOS a100_1gpu (120G)
#SBATCH --time=18:00:00
#SBATCH --output=logs/slurm-%x-%A_%a.out
#SBATCH --error=logs/slurm-%x-%A_%a.err

# ==============================================================================
# mahoni01 Slurm Job Array — Menjalankan ke-4 Sistem di 5 Benchmark Medis
# ==============================================================================
set -euo pipefail
cd /home/winsen/medlight-graphrag
mkdir -p logs results/runs

source .env 2>/dev/null || true
source .venv/bin/activate
export HF_HOME="/home/winsen/medlight-graphrag/hf_cache"
export TMPDIR="/tmp/${USER}_job_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}"
export TRITON_CACHE_DIR="${TMPDIR}/triton_cache"
export VLLM_CACHE_ROOT="${TMPDIR}/vllm_cache"
mkdir -p "$TMPDIR" "$TRITON_CACHE_DIR" "$VLLM_CACHE_ROOT"
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export VLLM_USE_FLASHINFER_SAMPLER=0
export OPENBLAS_NUM_THREADS=4

DATASETS=("medqa" "pubmedqa" "medmcqa" "bioasq" "healthfc")
DATASET="${DATASETS[$SLURM_ARRAY_TASK_ID]}"
MODEL_ID="${MODEL_ID:-Qwen/Qwen3-32B-AWQ}"
MODE="${MODE:-pilot}"
PORT=$((8200 + (SLURM_ARRAY_TASK_ID * 10)))

vllm serve "$MODEL_ID" \
    --tensor-parallel-size 1 \
    --dtype auto \
    --max-model-len 16384 \
    --enable-prefix-caching \
    --gpu-memory-utilization 0.78 \
    --trust-remote-code \
    --host 127.0.0.1 \
    --port "$PORT" > "logs/vllm-${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.log" 2>&1 &
VLLM_PID=$!
trap "kill $VLLM_PID 2>/dev/null || true; rm -rf $TMPDIR 2>/dev/null || true" EXIT

until curl -sf "http://127.0.0.1:${PORT}/health" >/dev/null; do
    sleep 10
done

export OPENAI_BASE_URL="http://127.0.0.1:${PORT}/v1"
export OPENAI_API_KEY="EMPTY"

for SYS in naive_rag lightrag_vanilla medgraphrag_repro medlight_graphrag; do
    python -m medlight_graphrag.evaluation.run_benchmark \
        --config configs/experiments.yaml \
        --system "$SYS" \
        --dataset "$DATASET" \
        --mode "$MODE" \
        --model "$MODEL_ID" \
        --token-budget 2000 \
        --tier2-cache data/cache/tier2_full \
        --graph-cache-dir data/cache/graphs \
        --resume
done

if [[ "$DATASET" == "medqa" || "$DATASET" == "pubmedqa" ]]; then
    for ABL in wo_tier3_umls wo_tier2_textbooks wo_dual_level_high wo_dual_level_low wo_cui_dedup wo_neural_reranker wo_tag_hierarchy; do
        python -m medlight_graphrag.evaluation.run_benchmark \
            --config configs/experiments.yaml \
            --system medlight_graphrag \
            --dataset "$DATASET" \
            --mode "$MODE" \
            --model "$MODEL_ID" \
            --ablation "$ABL" \
            --token-budget 2000 \
            --tier2-cache data/cache/tier2_full \
            --graph-cache-dir data/cache/graphs \
            --resume
    done

    for BUDGET in 1000 2000 4000 8000; do
        python -m medlight_graphrag.evaluation.run_benchmark \
            --config configs/experiments.yaml \
            --system medlight_graphrag \
            --dataset "$DATASET" \
            --mode "$MODE" \
            --model "$MODEL_ID" \
            --token-budget "$BUDGET" \
            --tier2-cache data/cache/tier2_full \
            --graph-cache-dir data/cache/graphs \
            --resume
    done
fi

python analysis/generate_figures.py --runs-dir results/runs --out-dir paper/figures || true
python scripts/run_incremental_and_stats.py || true
echo "[$(date)] Array task ${SLURM_ARRAY_TASK_ID} (${DATASET}) selesai!"
