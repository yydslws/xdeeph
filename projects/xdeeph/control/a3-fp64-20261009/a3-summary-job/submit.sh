#!/bin/bash
#SBATCH --job-name=a3-N3-summary
#SBATCH --partition=gpu
#SBATCH --nodelist=qdd10nb24a10g1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --chdir=/share/lws/projects/xdeeph/control/a3-fp64-20261009/a3-summary-job
#SBATCH --output=/share/lws/slurm/%x-%j.out
#SBATCH --error=/share/lws/slurm/%x-%j.err
set -euo pipefail
export JAX_ENABLE_X64=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4
export TMPDIR=/share/lws/projects/xdeeph/tmp
export TMP="$TMPDIR" TEMP="$TMPDIR"
export MPLCONFIGDIR="$TMPDIR/matplotlib" XDG_CACHE_HOME="$TMPDIR/cache"
export PYTHONPYCACHEPREFIX="$TMPDIR/pycache"
mkdir -p "$TMPDIR" "$MPLCONFIGDIR" "$XDG_CACHE_HOME" "$PYTHONPYCACHEPREFIX"
export CUDA_VISIBLE_DEVICES="" JAX_PLATFORMS=cpu
export PYTHONPATH=/share/lws/projects/xdeeph/code
/share/lws/environments/deeph/bin/python /share/lws/projects/xdeeph/code/evaluation/a3_fp64.py a3-summary
