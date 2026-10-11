#!/bin/bash
#SBATCH --partition=gpu
#SBATCH --nodelist=qdd10nb24a10g1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --chdir=/share/lws/projects/xdeeph/experiments/nibr2-double-long-20261011-v1/control
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES='' JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4
export PYTHONPATH=/share/lws/projects/xdeeph/control/energy-validation-20261009-v1/runtime-deps:/share/lws/projects/xdeeph/code
exec /share/lws/environments/deeph/bin/python -B /share/lws/projects/xdeeph/experiments/nibr2-double-long-20261011-v1/control/evaluate.py mechanism "${SLURM_ARRAY_TASK_ID}"
