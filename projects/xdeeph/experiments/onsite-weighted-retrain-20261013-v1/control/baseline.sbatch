#!/bin/bash
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=2-00:00:00
#SBATCH --chdir=/share/lws/projects/xdeeph/experiments/onsite-weighted-retrain-20261013-v1
#SBATCH --output=/share/lws/projects/xdeeph/experiments/onsite-weighted-retrain-20261013-v1/control/%x-%A-%a.log
#SBATCH --error=/share/lws/projects/xdeeph/experiments/onsite-weighted-retrain-20261013-v1/control/%x-%A-%a.err
set -euo pipefail
exec > "/share/lws/projects/xdeeph/experiments/onsite-weighted-retrain-20261013-v1/control/${SLURM_JOB_NAME}-${SLURM_JOB_ID}-${SLURM_ARRAY_TASK_ID:-main}.log" 2> "/share/lws/projects/xdeeph/experiments/onsite-weighted-retrain-20261013-v1/control/${SLURM_JOB_NAME}-${SLURM_JOB_ID}-${SLURM_ARRAY_TASK_ID:-main}.err"
export PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES='' JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export MPLCONFIGDIR=/share/lws/projects/xdeeph/experiments/onsite-weighted-retrain-20261013-v1/control/mpl
exec /share/lws/environments/deeph/bin/python -B control/evaluate.py baseline "$SLURM_ARRAY_TASK_ID"
