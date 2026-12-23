#!/bin/bash
#SBATCH --job-name=medlight-gpu-v100
#SBATCH --account=student
#SBATCH --partition=interactive
#SBATCH --qos=interactive_gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:tesla:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=01:30:00
#SBATCH --output=logs/slurm-%x-%j.out
#SBATCH --error=logs/slurm-%x-%j.err

# ==============================================================================
# GPU Benchmark Part 1/2: Tesla V100-PCIE-32GB on mahoni01 (partition: interactive)
# Builds an ISOLATED .venv_gpu_cmp (PyTorch 2.5.1+cu121) so main .venv is untouched!
# Same exact .venv_gpu_cmp will be reused on node `a100` in 08b for 100% fair comparison.
# ==============================================================================
set -euo pipefail
cd /home/winsen/medlight-graphrag
mkdir -p logs results/gpu_comparison

source .env 2>/dev/null || true
export HF_HOME="/home/winsen/medlight-graphrag/hf_cache"
export TMPDIR="/tmp/${USER}_job_${SLURM_JOB_ID}"
mkdir -p "$TMPDIR"
trap "rm -rf $TMPDIR 2>/dev/null || true" EXIT
export OPENBLAS_NUM_THREADS=4

nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv

if [[ ! -d ".venv_gpu_cmp" ]]; then
    echo "[$(date)] Creating isolated .venv_gpu_cmp (PyTorch cu121 compatible with V100 CUDA 12.3 & A100 CUDA 13.0)..."
    ~/.local/bin/uv venv .venv_gpu_cmp --python 3.11
    source .venv_gpu_cmp/bin/activate
    ~/.local/bin/uv pip install --index-url https://download.pytorch.org/whl/cu121 torch==2.5.1 torchvision==0.20.1
    ~/.local/bin/uv pip install --no-deps -e .
    ~/.local/bin/uv pip install transformers accelerate sentence-transformers faiss-cpu pydantic pyyaml httpx tiktoken networkx numpy scipy pandas openai python-dotenv
else
    source .venv_gpu_cmp/bin/activate
fi

echo "[$(date)] Running MedLight-GraphRAG GPU Benchmark on mahoni01 (Tesla V100-PCIE-32GB)..."
python scripts/benchmark_gpu_comparison.py \
    --tag v100_mahoni01 \
    --model Qwen/Qwen3-8B \
    --embed-chunks 2048 \
    --n-medqa 20

echo "[$(date)] V100 (mahoni01) GPU Benchmark SELESAI!"
