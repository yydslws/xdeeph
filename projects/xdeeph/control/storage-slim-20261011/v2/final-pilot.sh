#!/bin/bash
#SBATCH --job-name=storage-v2-final-pilot
#SBATCH --partition=gpu
#SBATCH --nodelist=qdd10nb24a10g1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --chdir=/share/lws/projects/xdeeph
set -euo pipefail
export CUDA_VISIBLE_DEVICES='' JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH=/share/lws/projects/xdeeph/control/energy-validation-20261009-v1/runtime-deps:/share/lws/projects/xdeeph/code
names=(CrI3 NiBr2 checkpoint-point22)
name=${names[${SLURM_ARRAY_TASK_ID}]}
exec /share/lws/environments/deeph/bin/python -B /share/lws/projects/xdeeph/control/storage-slim-20261011/v2/final_pilot.py "$name" > "/share/lws/projects/xdeeph/control/storage-slim-20261011/v2/final-${name}.log" 2>&1
