#!/bin/bash
#SBATCH --job-name=msf-endpoints
#SBATCH --partition=gpu
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=04:00:00
#SBATCH --output=/share/lws/projects/xdeeph/experiments/module-swap-fourier-pilot-20261105-v1/control/endpoints-%A_%a.out
#SBATCH --error=/share/lws/projects/xdeeph/experiments/module-swap-fourier-pilot-20261105-v1/control/endpoints-%A_%a.err
#SBATCH --array=0-47%6
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES="" JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
exec /share/lws/environments/deeph/bin/python -B /share/lws/projects/xdeeph/experiments/module-swap-fourier-pilot-20261105-v1/control/workflow.py task endpoints
