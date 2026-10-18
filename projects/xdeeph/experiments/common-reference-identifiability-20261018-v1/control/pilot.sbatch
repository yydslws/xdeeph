#!/bin/bash
#SBATCH --job-name=common-ref-pilot
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --exclude=qdd10nb24a01g1
#SBATCH --output=/share/lws/projects/xdeeph/experiments/common-reference-identifiability-20261018-v1/control/pilot-%A-%a.log
#SBATCH --error=/share/lws/projects/xdeeph/experiments/common-reference-identifiability-20261018-v1/control/pilot-%A-%a.err
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES='' JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
exec /share/lws/environments/deeph/bin/python -B /share/lws/projects/xdeeph/experiments/common-reference-identifiability-20261018-v1/control/worker.py pilot "$SLURM_ARRAY_TASK_ID"
