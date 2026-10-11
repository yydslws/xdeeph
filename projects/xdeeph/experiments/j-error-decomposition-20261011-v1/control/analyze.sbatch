#!/bin/bash
#SBATCH --job-name=j-decomp-report
#SBATCH --partition=gpu
#SBATCH --nodelist=qdd10nb24a10g1
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=01:00:00
#SBATCH --chdir=/share/lws/projects/xdeeph
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES='' JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
exec > experiments/j-error-decomposition-20261011-v1/control/aggregate.log 2>&1
/share/lws/environments/deeph/bin/python -B experiments/j-error-decomposition-20261011-v1/control/aggregate.py
/share/lws/environments/deeph/bin/python -B experiments/j-error-decomposition-20261011-v1/control/report.py
