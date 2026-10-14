#!/bin/bash
#SBATCH --job-name=smoothness-derivative-ranking
#SBATCH --partition=gpu
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=04:00:00
#SBATCH --chdir=/share/lws/projects/xdeeph
#SBATCH --output=/share/lws/projects/xdeeph/experiments/smoothness-derivative-ranking-20261014-v1/control/slurm-%j.out
#SBATCH --error=/share/lws/projects/xdeeph/experiments/smoothness-derivative-ranking-20261014-v1/control/slurm-%j.err
set -euo pipefail
export CUDA_VISIBLE_DEVICES='' JAX_PLATFORMS=cpu PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 MPLBACKEND=Agg
exec /share/lws/environments/deeph/bin/python /share/lws/projects/xdeeph/experiments/smoothness-derivative-ranking-20261014-v1/control/analyze.py
