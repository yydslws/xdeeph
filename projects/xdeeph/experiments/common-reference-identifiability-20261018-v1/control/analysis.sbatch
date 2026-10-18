#!/bin/bash
#SBATCH --job-name=common-ref-analysis
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=04:00:00
#SBATCH --exclude=qdd10nb24a01g1
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
exec /share/lws/environments/deeph/bin/python -B /share/lws/projects/xdeeph/experiments/common-reference-identifiability-20261018-v1/control/analyze.py
