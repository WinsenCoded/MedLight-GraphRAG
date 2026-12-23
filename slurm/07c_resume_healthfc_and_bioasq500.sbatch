#!/bin/bash
#SBATCH --job-name=medlight-hf-bio500
#SBATCH --account=student
#SBATCH --partition=a100-short
#SBATCH --qos=a100_1gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=24
#SBATCH --mem=112G
#SBATCH --time=14:00:00
#SBATCH --output=logs/slurm-%x-%j.out
#SBATCH --error=logs/slurm-%x-%j.err

# ==============================================================================
# Fast Completion Job:
#   1) Resume HealthFC FULL (1,235) for medlight_graphrag from #481 -> #1,235 (~2.5h, 0 re-indexing!)
#   2) Run BioASQ (N=500 standard long-form split) across all 4 systems + LLM-as-a-Judge (~8h)
# Tier-2 Corpus: 551,349 chunks (MedRAG/textbooks + HanyangMed/statpearls)
# ==============================================================================
set -euo pipefail
cd /home/winsen/medlight-graphrag
mkdir -p logs results/runs paper/tables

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
PORT=8370

vllm serve "$MODEL_ID" \
    --tensor-parallel-size 1 \
    --dtype auto \
    --max-model-len 16384 \
    --enable-prefix-caching \
    --gpu-memory-utilization 0.78 \
    --trust-remote-code \
    --host 127.0.0.1 \
    --port "$PORT" > "logs/vllm-hfbio-${SLURM_JOB_ID}.log" 2>&1 &
VLLM_PID=$!
trap "kill $VLLM_PID 2>/dev/null || true; rm -rf $TMPDIR 2>/dev/null || true" EXIT

until curl -sf "http://127.0.0.1:${PORT}/health" >/dev/null; do
    sleep 10
done

export OPENAI_BASE_URL="http://127.0.0.1:${PORT}/v1"
export OPENAI_API_KEY="EMPTY"

echo "[$(date)] [1/3] Resuming HealthFC FULL (1,235) for medlight_graphrag from checkpoint..."
python -m medlight_graphrag.evaluation.run_benchmark \
    --config configs/experiments.yaml \
    --system medlight_graphrag \
    --dataset healthfc \
    --mode full \
    --model "$MODEL_ID" \
    --token-budget 2000 \
    --relevance-threshold 0.50 \
    --tag-suffix v15_t2exp \
    --tier2-cache data/cache/tier2_expanded \
    --graph-cache-dir data/cache/graphs_full_t2exp \
    --resume

echo "[$(date)] [2/3] Running BioASQ (N=500 standard long-form benchmark) across all 4 systems..."
for SYS in naive_rag lightrag_vanilla medgraphrag_repro medlight_graphrag; do
    python -m medlight_graphrag.evaluation.run_benchmark \
        --config configs/experiments.yaml \
        --system "$SYS" \
        --dataset bioasq \
        --mode full \
        --max-samples 500 \
        --model "$MODEL_ID" \
        --token-budget 2000 \
        --relevance-threshold 0.50 \
        --tag-suffix v15_t2exp_500 \
        --tier2-cache data/cache/tier2_expanded \
        --graph-cache-dir data/cache/graphs_bio500_t2exp \
        --resume
done

echo "[$(date)] [3/3] Running BioASQ (N=500) Position-Debiased LLM-as-a-Judge..."
python scripts/run_bioasq_judge.py \
    --runs-dir results/runs \
    --judge-model "$MODEL_ID" \
    --budget 2000 \
    --mode full \
    --ours-suffix v15_t2exp_500 \
    --base-suffix v15_t2exp_500 \
    --max-eval 500 \
    --out-json results/runs/bioasq_judge_500_t2exp_summary.json \
    --out-tex paper/tables/bioasq_judge_500_t2exp_table.tex

echo "[$(date)] HealthFC FULL Resume + BioASQ-500 + Judge SELESAI!"
