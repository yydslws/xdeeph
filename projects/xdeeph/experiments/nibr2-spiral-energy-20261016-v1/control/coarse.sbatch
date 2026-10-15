#!/bin/bash
#SBATCH --job-name=nibr2-spiral-coarse
#SBATCH --partition=gpu
#SBATCH --exclude=qdd10nb24a01g1
#SBATCH --cpus-per-task=12
#SBATCH --mem=10G
#SBATCH --time=92
#SBATCH --output=/dev/null
#SBATCH --error=/dev/null
#SBATCH --array=0-131
set -euo pipefail
cd /share/lws/projects/xdeeph
exec >/share/lws/projects/xdeeph/experiments/nibr2-spiral-energy-20261016-v1/control/coarse-${SLURM_JOB_ID}_${SLURM_ARRAY_TASK_ID:-0}.out 2>/share/lws/projects/xdeeph/experiments/nibr2-spiral-energy-20261016-v1/control/coarse-${SLURM_JOB_ID}_${SLURM_ARRAY_TASK_ID:-0}.err
export CUDA_VISIBLE_DEVICES='' JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=12
exec /share/lws/environments/deeph-xlafix/bin/python -B /share/lws/projects/xdeeph/experiments/nibr2-spiral-energy-20261016-v1/control/formal.py task coarse ${SLURM_ARRAY_TASK_ID}
