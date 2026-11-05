#!/bin/bash
#SBATCH --job-name=msf-final-report
#SBATCH --partition=gpu
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=/share/lws/projects/xdeeph/experiments/module-swap-fourier-pilot-20261105-v1/control/final-report-%j.out
#SBATCH --error=/share/lws/projects/xdeeph/experiments/module-swap-fourier-pilot-20261105-v1/control/final-report-%j.err
set -euo pipefail
export CUDA_VISIBLE_DEVICES="" JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
exec /share/lws/environments/deeph/bin/python -B /share/lws/projects/xdeeph/experiments/module-swap-fourier-pilot-20261105-v1/control/workflow.py report
