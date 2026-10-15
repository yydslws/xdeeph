#!/bin/bash
#SBATCH --job-name=supercell-pilot
#SBATCH --partition=gpu
#SBATCH --exclude=qdd10nb24a01g1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=04:00:00
set -euo pipefail
export CUDA_VISIBLE_DEVICES='' JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=8
cd /share/lws/projects/xdeeph
exec /share/lws/environments/deeph-xlafix/bin/python -B experiments/supercell-size-test-20261015-v1/control/workflow.py pilot
