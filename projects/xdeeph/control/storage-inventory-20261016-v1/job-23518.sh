#!/bin/bash
#SBATCH --partition=gpu
#SBATCH --job-name=accuracy-paper-pilot
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --exclude=qdd10nb24a01g1
#SBATCH --chdir=/share/lws/projects/xdeeph
#SBATCH --output=/share/lws/projects/xdeeph/experiments/accuracy-vs-paper-20261016-v1/control/pilot-%j.out
#SBATCH --error=/share/lws/projects/xdeeph/experiments/accuracy-vs-paper-20261016-v1/control/pilot-%j.err
set -euo pipefail
export CUDA_VISIBLE_DEVICES='' JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=8
exec /share/lws/environments/deeph-xlafix/bin/python -B experiments/accuracy-vs-paper-20261016-v1/control/workflow.py pilot
