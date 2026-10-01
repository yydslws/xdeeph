#!/bin/bash
# xDeepH directional response benchmark job graph node
#SBATCH --job-name=all-trained-eval
#SBATCH --partition=gpu
#SBATCH --nodelist=qdd10nb24a10g1
#SBATCH --gres=gpu:1
#SBATCH --chdir=/share/lws/projects/xdeeph/experiments/all-trained-evaluation-20261001
#SBATCH --output=/share/lws/slurm/%x-%j.out
#SBATCH --error=/share/lws/slurm/%x-%j.err
#SBATCH --array=0-105%1
set -euo pipefail
export TMPDIR=/share/lws/projects/xdeeph/tmp
export TMP="$TMPDIR" TEMP="$TMPDIR"
export XDG_CACHE_HOME="$TMPDIR/cache" MPLCONFIGDIR="$TMPDIR/matplotlib"
export JAX_COMPILATION_CACHE_DIR="$TMPDIR/jax-cache" PYTHONPYCACHEPREFIX="$TMPDIR/pycache"
mkdir -p "$TMPDIR" "$XDG_CACHE_HOME" "$MPLCONFIGDIR" "$JAX_COMPILATION_CACHE_DIR" "$PYTHONPYCACHEPREFIX"
mkdir -p '/share/lws/projects/xdeeph/experiments/all-trained-evaluation-20261001'
export XDG_CACHE_HOME=/share/lws/projects/xdeeph/tmp/all-trained-evaluation/cache MPLCONFIGDIR=/share/lws/projects/xdeeph/tmp/all-trained-evaluation/mpl
export JAX_COMPILATION_CACHE_DIR=/share/lws/projects/xdeeph/tmp/all-trained-evaluation/jax PYTHONPYCACHEPREFIX=/share/lws/projects/xdeeph/tmp/all-trained-evaluation/pycache
export JAX_ENABLE_COMPILATION_CACHE=false
trap '/share/lws/environments/deeph/bin/python /share/lws/projects/xdeeph/experiments/all-trained-evaluation-20261001/evaluate_all.py report' EXIT
if command -v module >/dev/null 2>&1; then module load cuda/12.9; fi
/share/lws/environments/deeph/bin/python /share/lws/projects/xdeeph/experiments/all-trained-evaluation-20261001/evaluate_all.py evaluate --index "$SLURM_ARRAY_TASK_ID"
