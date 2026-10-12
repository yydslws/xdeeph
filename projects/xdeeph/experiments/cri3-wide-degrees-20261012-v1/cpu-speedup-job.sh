#!/bin/bash
#SBATCH --chdir=/share/lws/projects/xdeeph
set -euo pipefail
export TMPDIR=/tmp TMP=/tmp TEMP=/tmp
export CUDA_VISIBLE_DEVICES='' JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH=/share/lws/projects/xdeeph/control/energy-validation-20261009-v1/runtime-deps:/share/lws/projects/xdeeph/code
E=/share/lws/projects/xdeeph/experiments/cri3-wide-degrees-20261012-v1
mkdir -p "$E/control/speedup-telemetry/$SLURM_JOB_ID"
/usr/bin/time -v -o "$E/control/speedup-telemetry/$SLURM_JOB_ID/time.txt" /share/lws/environments/deeph/bin/python -B "$E/cpu-speedup.py" "$1" "$SLURM_ARRAY_TASK_ID"
