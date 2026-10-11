#!/bin/bash
#SBATCH --job-name=checkpoint-point-stats-v2
#SBATCH --partition=gpu
#SBATCH --nodelist=qdd10nb24a10g1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --chdir=/share/lws/projects/xdeeph
set -euo pipefail
export CUDA_VISIBLE_DEVICES='' JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH=/share/lws/projects/xdeeph/control/energy-validation-20261009-v1/runtime-deps:/share/lws/projects/xdeeph/code
# First generate an experiment record with submit.py checkpoint-task --indices ... --record ...
# Its storage mode defaults to stats-only. To select archives, add explicit lists there:
# --storage-mode compact --storage-models ID... --storage-structures SID...
# --storage-mode audit --storage-models ONE_ID --storage-structures ONE_SID
# Index here is the task's position in that record (not the original plan point index).
# Prefer submit.py --submit, which generates a record-bound sbatch automatically.
exec /share/lws/environments/deeph/bin/python -B /share/lws/projects/xdeeph/control/storage-slim-20261011/v2/run_submission.py "${1:?supply reviewed submission record}" "${SLURM_ARRAY_TASK_ID:?set record task index}"
