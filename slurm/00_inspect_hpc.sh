#!/usr/bin/env bash
# ==============================================================================
# MedLight-GraphRAG — HPC / Slurm Preflight Inspection Script
# Jalankan di login node HPC Anda:
#   bash slurm/00_inspect_hpc.sh
# Salin outputnya agar konfigurasi #SBATCH (--partition, --gres, --time, HF_HOME)
# bisa disesuaikan 100% akurat dengan klaster server Anda.
# ==============================================================================

set -u

echo "=========================================================================="
echo " 1. INFORMASI HOST & PENGGUNA"
echo "=========================================================================="
echo "Hostname : $(hostname)"
echo "User     : $USER"
echo "Home     : $HOME"
echo "Date     : $(date)"

echo ""
echo "=========================================================================="
echo " 2. DAFTAR PARTISI SLURM, TIPE GPU (GRES), WALLTIME & RAM"
echo "=========================================================================="
if command -v sinfo >/dev/null 2>&1; then
    sinfo -o "%20P %8a %14l %6D %24G %12m %8c %10T"
    echo ""
    echo "--- Detail GPU Node (scontrol show node | grep Gres) ---"
    scontrol show node | grep -E "NodeName=|Gres=|RealMemory=|CPUTot=|Partitions=" | head -n 40
else
    echo "[WARNING] Command 'sinfo' tidak ditemukan. Pastikan Anda berada di login node Slurm."
fi

echo ""
echo "=========================================================================="
echo " 3. AKUN, QOS & BATAS KUOTA SLURM ANDA"
echo "=========================================================================="
if command -v sacctmgr >/dev/null 2>&1; then
    sacctmgr -n show assoc user="$USER" format=Account%20,Partition%20,QOS%25,GrpTRES%25,MaxJobs%8 2>/dev/null || true
fi
if command -v squeue >/dev/null 2>&1; then
    echo "--- Antrean Job Anda Saat Ini ---"
    squeue -u "$USER" || true
fi

echo ""
echo "=========================================================================="
echo " 4. ENVIRONMENT SOFTWARE (Module, Conda, Python, Apptainer/Singularity)"
echo "=========================================================================="
for tool in python3 conda mamba uv apptainer singularity docker nvidia-smi; do
    if command -v "$tool" >/dev/null 2>&1; then
        echo "[FOUND] $tool -> $(command -v "$tool")"
    else
        echo "[NONE ] $tool"
    fi
done

if type module >/dev/null 2>&1; then
    echo ""
    echo "--- Module CUDA / Python / Conda / Apptainer yang Tersedia ---"
    module avail cuda 2>&1 | head -n 25 || true
    module avail python 2>&1 | head -n 15 || true
    module avail conda anaconda miniconda 2>&1 | head -n 15 || true
    module avail apptainer singularity 2>&1 | head -n 15 || true
else
    echo "[INFO] Environment Modules ('module') tidak aktif di shell ini."
fi

echo ""
echo "=========================================================================="
echo " 5. STORAGE & SCRATCH SPACE (PENTING UNTUK BOBOT 235B-671B ~500GB-1TB)"
echo "=========================================================================="
df -h "$HOME" /tmp /scratch /work /data 2>/dev/null | sort -u || df -h | head -n 20
echo ""
echo "Variabel environment scratch yang terdeteksi:"
env | grep -iE "SCRATCH|WORK|PROJECT|DATA|HF_HOME|CUDA" || echo "(Tidak ada variabel khusus)"

echo ""
echo "=========================================================================="
echo " SELESAI! Kirimkan output di atas agar skrip slurm/*.sbatch dapat di-tune."
echo "=========================================================================="
