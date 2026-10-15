#!/bin/bash
#SBATCH --job-name=nibr2-spiral-pilot
#SBATCH --partition=gpu
#SBATCH --exclude=qdd10nb24a01g1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=/dev/null
#SBATCH --error=/dev/null
set -euo pipefail
cd /share/lws/projects/xdeeph
TASK_EXPERIMENT=/share/lws/projects/xdeeph/experiments/nibr2-spiral-energy-20261016-v1
exec >"$TASK_EXPERIMENT/control/pilot-${SLURM_JOB_ID}.out" 2>"$TASK_EXPERIMENT/control/pilot-${SLURM_JOB_ID}.err"
export CUDA_VISIBLE_DEVICES='' JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=8
exec /share/lws/environments/deeph-xlafix/bin/python -B "$TASK_EXPERIMENT/control/workflow.py" pilot
