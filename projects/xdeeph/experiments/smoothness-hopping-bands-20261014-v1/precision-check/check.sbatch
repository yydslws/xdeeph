#!/bin/bash
#SBATCH --job-name=hopping-precision-check
#SBATCH --partition=gpu
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=/share/lws/projects/xdeeph/experiments/smoothness-hopping-bands-20261014-v1/precision-check/slurm-%j.out
#SBATCH --error=/share/lws/projects/xdeeph/experiments/smoothness-hopping-bands-20261014-v1/precision-check/slurm-%j.err
set -euo pipefail
cd /share/lws/projects/xdeeph
export CUDA_VISIBLE_DEVICES="" JAX_PLATFORMS=cpu PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4
export MPLCONFIGDIR=/share/lws/projects/xdeeph/experiments/smoothness-hopping-bands-20261014-v1/precision-check/mpl
export XDG_CACHE_HOME=/share/lws/projects/xdeeph/experiments/smoothness-hopping-bands-20261014-v1/precision-check/cache
/share/lws/environments/deeph/bin/python experiments/smoothness-hopping-bands-20261014-v1/precision-check/check.py
