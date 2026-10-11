#!/bin/bash
#SBATCH --job-name=j-decomp-cpu
#SBATCH --partition=gpu
#SBATCH --nodelist=qdd10nb24a10g1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --array=0-6%2
#SBATCH --chdir=/share/lws/projects/xdeeph
#SBATCH --output=/share/lws/projects/xdeeph/experiments/j-error-decomposition-20261011-v1/control/infer-%A-%a.log
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES='' JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
exec /share/lws/environments/deeph/bin/python -B experiments/j-error-decomposition-20261011-v1/control/worker.py "$SLURM_ARRAY_TASK_ID"
