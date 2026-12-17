#!/bin/bash
#SBATCH --job-name=medlight-install-hpc
#SBATCH --account=student
#SBATCH --partition=interactive          # Partisi interactive kosong (idle) — langsung jalan tanpa antre!
#SBATCH --qos=interactive_gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=logs/slurm-%x-%j.out
#SBATCH --error=logs/slurm-%x-%j.err

# ==============================================================================
# Install paket berat GPU (torch, vllm, transformers, sentence-transformers, datasets, faiss-cpu)
# di node komputasi ber-RAM 32 GB agar TIDAK terkena OOM Killed di login node!
# Submit: sbatch slurm/00b_install_hpc_deps.sbatch
# ==============================================================================
set -euo pipefail
mkdir -p logs

cd /home/winsen/medlight-graphrag
source .venv/bin/activate

echo "[$(date)] Installing MedLight-GraphRAG [hpc] dependencies on $(hostname)..."
UV_CONCURRENT_DOWNLOADS=4 UV_CONCURRENT_INSTALLS=4 "$HOME/.local/bin/uv" pip install -e ".[hpc,dev]"

echo "[$(date)] Verifying torch & vllm imports..."
python -c "import torch, vllm, transformers, sentence_transformers, datasets, faiss; print('ALL HPC PACKAGES READY! torch=', torch.__version__, 'vllm=', vllm.__version__)"
echo "[$(date)] Instalasi [hpc] selesai!"
