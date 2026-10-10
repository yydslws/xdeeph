#!/bin/bash
#SBATCH --job-name=dtr-wide-cpu
#SBATCH --partition=gpu
#SBATCH --nodelist=qdd10nb24a03g1
#SBATCH --array=0-59%24
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=02:00:00
#SBATCH --chdir=/share/lws/projects/xdeeph
#SBATCH --output=/share/lws/projects/xdeeph/control/dtr-seed-variance-20261010-v1/wide-%A_%a.out
#SBATCH --error=/share/lws/projects/xdeeph/control/dtr-seed-variance-20261010-v1/wide-%A_%a.err
set -euo pipefail
export CUDA_VISIBLE_DEVICES="" JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4
export PYTHONPATH=/share/lws/projects/xdeeph/control/energy-validation-20261009-v1/runtime-deps:/share/lws/projects/xdeeph/code
export JAX_ENABLE_COMPILATION_CACHE=true JAX_COMPILATION_CACHE_MAX_SIZE=1099511627776
export TMPDIR=/share/lws/projects/xdeeph/results/CrI3/dtr-seed-variance-20261010-v1/wide-pilot/tmp/${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}
export TMP="$TMPDIR" TEMP="$TMPDIR" XDG_CACHE_HOME="$TMPDIR/cache" PYTHONPYCACHEPREFIX="$TMPDIR/pycache" MPLCONFIGDIR="$TMPDIR/matplotlib"
mkdir -p "$TMPDIR" "$XDG_CACHE_HOME" "$PYTHONPYCACHEPREFIX" "$MPLCONFIGDIR"
/share/lws/environments/deeph/bin/python /share/lws/projects/xdeeph/control/dtr-seed-variance-20261010-v1/wide.py task "$SLURM_ARRAY_TASK_ID"
