#!/bin/bash
#SBATCH --job-name=learn-aggregate-cpu
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --output=/share/lws/projects/xdeeph/control/checkpoint-learning-20261010-v1/pilot-%A_%a.out
#SBATCH --error=/share/lws/projects/xdeeph/control/checkpoint-learning-20261010-v1/pilot-%A_%a.err
#SBATCH --partition=gpu
#SBATCH --nodelist=qdd10nb24a04g1
#SBATCH --chdir=/share/lws/projects/xdeeph
#SBATCH --time=04:00:00
set -euo pipefail
export CUDA_VISIBLE_DEVICES="" JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4
export PYTHONPATH=/share/lws/projects/xdeeph/control/energy-validation-20261009-v1/runtime-deps:/share/lws/projects/xdeeph/code
export JAX_ENABLE_COMPILATION_CACHE=true JAX_COMPILATION_CACHE_MAX_SIZE=1099511627776
export TMPDIR=/share/lws/projects/xdeeph/results/summaries/checkpoint-learning-20261010-v1/tmp/${SLURM_JOB_ID}_${SLURM_ARRAY_TASK_ID:-pilot}
export TMP="$TMPDIR" TEMP="$TMPDIR" XDG_CACHE_HOME="$TMPDIR/cache" PYTHONPYCACHEPREFIX="$TMPDIR/pycache" MPLCONFIGDIR="$TMPDIR/matplotlib"
mkdir -p "$TMPDIR" "$XDG_CACHE_HOME" "$PYTHONPYCACHEPREFIX" "$MPLCONFIGDIR"
/share/lws/environments/deeph/bin/python /share/lws/projects/xdeeph/control/checkpoint-learning-20261010-v1/aggregate.py
/share/lws/environments/deeph/bin/python /share/lws/projects/xdeeph/control/checkpoint-learning-20261010-v1/report.py
