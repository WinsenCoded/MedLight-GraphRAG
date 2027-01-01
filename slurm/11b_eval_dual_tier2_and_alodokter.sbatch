#!/bin/bash
#SBATCH --job-name=medlight-id-p4b
#SBATCH --account=student
#SBATCH --partition=a100-short
#SBATCH --qos=a100_1gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=24
#SBATCH --mem=112G
#SBATCH --time=14:00:00
#SBATCH --output=/home/winsen/medlight-graphrag-id/logs/slurm-%x-%j.out
#SBATCH --error=/home/winsen/medlight-graphrag-id/logs/slurm-%x-%j.err

# ==============================================================================
# Phase-4 Indonesian Full-Scale Benchmark — Part 2/2 (A100, Qwen3-32B-AWQ vLLM)
#   1. medlight_id_dual_tier2 on 100% Global-MMLU-Med ID (N = 1,089)
#   2. All 4 Indonesian systems on Alodokter Held-Out Long-Form QA (N = 200)
#   3. Position-Debiased P5_CLINICAL_JUDGE_ID (200 x 3 pairs) + McNemar Report
# Per-item checkpoint/resume enabled (--resume).
# ==============================================================================
set -euo pipefail
unset SSL_CERT_FILE SSL_CERT_DIR REQUESTS_CA_BUNDLE CURL_CA_BUNDLE
cd /home/winsen/medlight-graphrag-id
mkdir -p logs results/runs_id

source /home/winsen/medlight-graphrag/.env 2>/dev/null || true
source /home/winsen/medlight-graphrag/.venv/bin/activate
export PYTHONPATH="/home/winsen/medlight-graphrag-id:/home/winsen/medlight-graphrag-id/src"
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
PORT=8382

vllm serve "$MODEL_ID" \
    --tensor-parallel-size 1 \
    --dtype auto \
    --max-model-len 16384 \
    --enable-prefix-caching \
    --gpu-memory-utilization 0.68 \
    --trust-remote-code \
    --host 127.0.0.1 \
    --port "$PORT" > "logs/vllm-id-p4b-${SLURM_JOB_ID}.log" 2>&1 &
VLLM_PID=$!
trap "kill $VLLM_PID 2>/dev/null || true; rm -rf $TMPDIR 2>/dev/null || true" EXIT

until curl -sf "http://127.0.0.1:${PORT}/health" >/dev/null; do
    if ! kill -0 "$VLLM_PID" 2>/dev/null; then
        echo "[ERROR] vLLM exited unexpectedly!"
        tail -n 40 "logs/vllm-id-p4b-${SLURM_JOB_ID}.log" || true
        exit 1
    fi
    sleep 10
done

export OPENAI_BASE_URL="http://127.0.0.1:${PORT}/v1"
export OPENAI_API_KEY="EMPTY"

echo "[$(date)] [1/3] Running medlight_id_dual_tier2 on FULL Global-MMLU-Med ID (1,089)..."
python scripts/run_indonesian_benchmark_suite.py \
    --system medlight_id_dual_tier2 \
    --dataset global_mmlu_med_id \
    --model "$MODEL_ID" \
    --token-budget 2000 \
    --resume

echo "[$(date)] [2/3] Running all 4 Indonesian systems on Alodokter Held-Out Long-Form QA (200)..."
for SYS in naive_rag_id medlight_id_phase1_crosslingual medlight_id_phase2_native medlight_id_dual_tier2; do
    python scripts/run_indonesian_benchmark_suite.py \
        --system "$SYS" \
        --dataset alodokter_longform_id \
        --model "$MODEL_ID" \
        --token-budget 2000 \
        --resume
done

echo "[$(date)] [3/3] Running P5_CLINICAL_JUDGE_ID (N=200 x 3 pairs) & Full-Scale McNemar Report..."
python scripts/run_indonesian_judge_and_stats.py \
    --runs-dir results/runs_id \
    --judge-model "$MODEL_ID" \
    --budget 2000 \
    --max-eval 200

echo "[$(date)] Phase-4 Part 2/2 (Dual-Tier2 + Alodokter-200 + Judge ID + McNemar) SELESAI!"
