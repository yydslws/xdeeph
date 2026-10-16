#!/bin/bash
#SBATCH --job-name=onsite-corr-pilot
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --exclude=qdd10nb24a01g1
#SBATCH --output=/share/lws/projects/xdeeph/experiments/onsite-shift-correction-20261017-v1/control/pilot-%j.log
#SBATCH --error=/share/lws/projects/xdeeph/experiments/onsite-shift-correction-20261017-v1/control/pilot-%j.err
set -euo pipefail
export CUDA_VISIBLE_DEVICES='' JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
exec /share/lws/environments/deeph/bin/python -B /share/lws/projects/xdeeph/experiments/onsite-shift-correction-20261017-v1/control/pilot.py
