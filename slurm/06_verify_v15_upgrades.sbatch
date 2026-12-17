#!/bin/bash
#SBATCH --job-name=medlight-v15-eval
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
# MedLight-GraphRAG v1.5.0 Fast Verification Suite (0 Re-Indexing!)
# Reuses cached 125,847-chunk Tier-2 index & cached Tier-1 graphs from v1.4.0.
# Evaluates v1.5.0 upgrades:
#   1) Short-Alias Citation Mapping ([E1]..[En] -> [T1/T2/T3:ID])
#   2) Adaptive Neural Relevance Gating (CRAG-style MedCPT-Cross-Encoder cutoff)
#   3) Query-Time UMLS Multi-Hop Bridge (0 extra LLM tokens)
#   4) Task-Adaptive Long-Form Synthesis (P4_LONGFORM_SYNTH for BioASQ)
# ==============================================================================
set -euo pipefail
cd /home/winsen/medlight-graphrag
mkdir -p logs results/runs paper/figures paper/tables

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
PORT=8295

vllm serve "$MODEL_ID" \
    --tensor-parallel-size 1 \
    --dtype auto \
    --max-model-len 16384 \
    --enable-prefix-caching \
    --gpu-memory-utilization 0.78 \
    --trust-remote-code \
    --host 127.0.0.1 \
    --port "$PORT" > "logs/vllm-v15-${SLURM_JOB_ID}.log" 2>&1 &
VLLM_PID=$!
trap "kill $VLLM_PID 2>/dev/null || true; rm -rf $TMPDIR 2>/dev/null || true" EXIT

until curl -sf "http://127.0.0.1:${PORT}/health" >/dev/null; do
    sleep 10
done

export OPENAI_BASE_URL="http://127.0.0.1:${PORT}/v1"
export OPENAI_API_KEY="EMPTY"

for DS in medqa medmcqa pubmedqa healthfc bioasq; do
    echo "[$(date)] Running MedLight-GraphRAG v1.5.0 on ${DS} (B=2000, tag=v15)..."
    python -m medlight_graphrag.evaluation.run_benchmark \
        --config configs/experiments.yaml \
        --system medlight_graphrag \
        --dataset "$DS" \
        --mode pilot \
        --model "$MODEL_ID" \
        --token-budget 2000 \
        --relevance-threshold 0.50 \
        --tag-suffix v15 \
        --tier2-cache data/cache/tier2_full \
        --graph-cache-dir data/cache/graphs \
        --resume
done

echo "[$(date)] Running BioASQ Position-Debiased LLM-as-a-Judge for v1.5.0 vs all 3 baselines..."
python scripts/run_bioasq_judge.py \
    --runs-dir results/runs \
    --judge-model "$MODEL_ID" \
    --budget 2000 \
    --mode pilot \
    --ours-suffix v15 \
    --max-eval 100 \
    --out-json results/runs/bioasq_judge_v15_summary.json \
    --out-tex paper/tables/bioasq_judge_v15_table.tex

echo "[$(date)] MedLight-GraphRAG v1.5.0 Verification Suite SELESAI!"
