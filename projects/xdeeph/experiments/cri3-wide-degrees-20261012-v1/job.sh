#!/bin/bash
#SBATCH --partition=gpu
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --chdir=/share/lws/projects/xdeeph
set -euo pipefail
export TMPDIR=/tmp TMP=/tmp TEMP=/tmp
export CUDA_VISIBLE_DEVICES='' JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH=/share/lws/projects/xdeeph/control/energy-validation-20261009-v1/runtime-deps:/share/lws/projects/xdeeph/code
E=/share/lws/projects/xdeeph/experiments/cri3-wide-degrees-20261012-v1
if [[ "$1" = pilot ]]; then
 /share/lws/environments/deeph/bin/python -B "$E/workflow.py" pilot
 /share/lws/environments/deeph/bin/python -B "$E/submit.py" full
else
 group="$1"
 shard="$2"
 index=$((SLURM_ARRAY_TASK_ID * 2 + shard))
 /share/lws/environments/deeph/bin/python -B "$E/workflow.py" task "$group" "$index"
fi
