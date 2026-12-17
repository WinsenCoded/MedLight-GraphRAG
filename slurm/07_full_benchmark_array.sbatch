#!/bin/bash
#SBATCH --job-name=medlight-full-arr
#SBATCH --account=student
#SBATCH --partition=a100-short
#SBATCH --qos=a100_1gpu
#SBATCH --array=0-4
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=24
#SBATCH --mem=112G
#SBATCH --time=24:00:00
#SBATCH --output=logs/slurm-%x-%A_%a.out
#SBATCH --error=logs/slurm-%x-%A_%a.err

# ==============================================================================
# MedLight-GraphRAG v1.5.0 — 100% FULL TEST SPLIT Evaluation Array
# Tier-2 Corpus: 427,049 chunks (100% MedRAG/textbooks + 100% MedRAG/statpearls)
# Benchmarks (Aligned with MedGraphRAG ACL 2025):
#   Task 0: medqa    (1,273 full USMLE test items)
#   Task 1: pubmedqa (1,000 full pqa_labeled items)
#   Task 2: mmlu_med (1,089 full MMLU 6 medical subsets)
#   Task 3: healthfc (1,235 full PUBHEALTH test items)
#   Task 4: bioasq   (100% full validation split + Position-Debiased LLM-as-a-Judge)
# (MedMCQA 4,183 full runs separately in slurm/07b_full_medmcqa_long.sbatch)
# ==============================================================================
set -euo pipefail
cd /home/winsen/medlight-graphrag
mkdir -p logs results/runs paper/figures paper/tables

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

DATASETS=("medqa" "pubmedqa" "mmlu_med" "healthfc" "bioasq")
DATASET="${DATASETS[$SLURM_ARRAY_TASK_ID]}"
MODEL_ID="${MODEL_ID:-Qwen/Qwen3-32B-AWQ}"
PORT=$((8300 + (SLURM_ARRAY_TASK_ID * 10)))

vllm serve "$MODEL_ID" \
    --tensor-parallel-size 1 \
    --dtype auto \
    --max-model-len 16384 \
    --enable-prefix-caching \
    --gpu-memory-utilization 0.78 \
    --trust-remote-code \
    --host 127.0.0.1 \
    --port "$PORT" > "logs/vllm-full-${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.log" 2>&1 &
VLLM_PID=$!
trap "kill $VLLM_PID 2>/dev/null || true; rm -rf $TMPDIR 2>/dev/null || true" EXIT

until curl -sf "http://127.0.0.1:${PORT}/health" >/dev/null; do
    sleep 10
done

export OPENAI_BASE_URL="http://127.0.0.1:${PORT}/v1"
export OPENAI_API_KEY="EMPTY"

for SYS in naive_rag lightrag_vanilla medgraphrag_repro medlight_graphrag; do
    echo "[$(date)] FULL SPLIT: ${SYS} on ${DATASET} (Tier-2=427K, B=2000)..."
    python -m medlight_graphrag.evaluation.run_benchmark \
        --config configs/experiments.yaml \
        --system "$SYS" \
        --dataset "$DATASET" \
        --mode full \
        --model "$MODEL_ID" \
        --token-budget 2000 \
        --relevance-threshold 0.50 \
        --tag-suffix v15_t2exp \
        --tier2-cache data/cache/tier2_expanded \
        --graph-cache-dir data/cache/graphs_full_t2exp \
        --resume
done

if [[ "$DATASET" == "bioasq" ]]; then
    echo "[$(date)] Running Full BioASQ Position-Debiased LLM-as-a-Judge..."
    python scripts/run_bioasq_judge.py \
        --runs-dir results/runs \
        --judge-model "$MODEL_ID" \
        --budget 2000 \
        --mode full \
        --ours-suffix v15_t2exp \
        --base-suffix v15_t2exp \
        --max-eval 500 \
        --out-json results/runs/bioasq_judge_full_t2exp_summary.json \
        --out-tex paper/tables/bioasq_judge_full_t2exp_table.tex
fi

echo "[$(date)] FULL array task ${SLURM_ARRAY_TASK_ID} (${DATASET}) SELESAI!"
