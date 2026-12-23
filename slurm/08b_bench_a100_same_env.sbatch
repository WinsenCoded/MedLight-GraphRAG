#!/bin/bash
#SBATCH --job-name=medlight-gpu-a100
#SBATCH --account=student
#SBATCH --partition=a100-short
#SBATCH --qos=a100_1gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=00:45:00
#SBATCH --output=logs/slurm-%x-%j.out
#SBATCH --error=logs/slurm-%x-%j.err

# ==============================================================================
# GPU Benchmark Part 2/2: NVIDIA A100-SXM4-40GB on node `a100`
# Reuses the EXACT same .venv_gpu_cmp (PyTorch 2.5.1+cu121) & Qwen3-8B FP16
# as 08a (mahoni01 V100) for a 100% fair hardware-only comparison!
# Automatically generates results/gpu_comparison/comparison_table.md at the end.
# ==============================================================================
set -euo pipefail
cd /home/winsen/medlight-graphrag
mkdir -p logs results/gpu_comparison

source .env 2>/dev/null || true
source .venv_gpu_cmp/bin/activate
export HF_HOME="/home/winsen/medlight-graphrag/hf_cache"
export TMPDIR="/tmp/${USER}_job_${SLURM_JOB_ID}"
mkdir -p "$TMPDIR"
trap "rm -rf $TMPDIR 2>/dev/null || true" EXIT
export OPENBLAS_NUM_THREADS=4

nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv

echo "[$(date)] Running MedLight-GraphRAG GPU Benchmark on node a100 (NVIDIA A100-SXM4-40GB)..."
python scripts/benchmark_gpu_comparison.py \
    --tag a100 \
    --model Qwen/Qwen3-8B \
    --embed-chunks 2048 \
    --n-medqa 20

echo "[$(date)] A100 GPU Benchmark SELESAI! Lihat results/gpu_comparison/comparison_table.md"
