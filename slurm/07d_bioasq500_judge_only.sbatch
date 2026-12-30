#!/bin/bash
#SBATCH --job-name=medlight-bio500-judge
#SBATCH --account=student
#SBATCH --partition=a100-short
#SBATCH --qos=a100_1gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=24
#SBATCH --mem=112G
#SBATCH --time=06:00:00
#SBATCH --output=/home/winsen/medlight-graphrag/logs/slurm-%x-%j.out
#SBATCH --error=/home/winsen/medlight-graphrag/logs/slurm-%x-%j.err

# ==============================================================================
# Standalone BioASQ (N=500) Position-Debiased LLM-as-a-Judge
# All 4 system prediction JSONLs (*_bioasq_none_B2000_full_v15_t2exp_500_predictions.jsonl)
# are already 100% complete on disk from Job 35428.
# Runs all 3 pairwise evaluations (~2.5-3h total) -> exports JSON & LaTeX table.
# Uses HF_HUB_OFFLINE=1 so vLLM loads Qwen3-32B-AWQ directly from local hf_cache.
# ==============================================================================
set -euo pipefail
# Clear Rocky/RHEL login-node SSL_CERT_FILE (/etc/pki/...) that does not exist on Ubuntu compute node a100
unset SSL_CERT_FILE SSL_CERT_DIR REQUESTS_CA_BUNDLE CURL_CA_BUNDLE
cd /home/winsen/medlight-graphrag
mkdir -p logs results/runs paper/tables

source .env 2>/dev/null || true
source .venv/bin/activate
export HF_HOME="/home/winsen/medlight-graphrag/hf_cache"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TMPDIR="/tmp/${USER}_job_${SLURM_JOB_ID}"
export TRITON_CACHE_DIR="${TMPDIR}/triton_cache"
export VLLM_CACHE_ROOT="${TMPDIR}/vllm_cache"
mkdir -p "$TMPDIR" "$TRITON_CACHE_DIR" "$VLLM_CACHE_ROOT"
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export VLLM_USE_FLASHINFER_SAMPLER=0
export OPENBLAS_NUM_THREADS=4

MODEL_ID="${MODEL_ID:-Qwen/Qwen3-32B-AWQ}"
PORT=8372

vllm serve "$MODEL_ID" \
    --tensor-parallel-size 1 \
    --dtype auto \
    --max-model-len 16384 \
    --enable-prefix-caching \
    --gpu-memory-utilization 0.78 \
    --trust-remote-code \
    --host 127.0.0.1 \
    --port "$PORT" > "logs/vllm-bio500-judge-${SLURM_JOB_ID}.log" 2>&1 &
VLLM_PID=$!
trap "kill $VLLM_PID 2>/dev/null || true; rm -rf $TMPDIR 2>/dev/null || true" EXIT

until curl -sf "http://127.0.0.1:${PORT}/health" >/dev/null; do
    if ! kill -0 "$VLLM_PID" 2>/dev/null; then
        echo "[ERROR] vLLM server exited unexpectedly before becoming healthy!"
        tail -n 40 "logs/vllm-bio500-judge-${SLURM_JOB_ID}.log" || true
        exit 1
    fi
    sleep 10
done

export OPENAI_BASE_URL="http://127.0.0.1:${PORT}/v1"
export OPENAI_API_KEY="EMPTY"

echo "[$(date)] Running BioASQ (N=500) Position-Debiased LLM-as-a-Judge across all 3 baselines..."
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

echo "[$(date)] BioASQ-500 LLM-as-a-Judge SELESAI!"
