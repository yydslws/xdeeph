#!/bin/bash
#SBATCH --job-name=long-supplement-register
#SBATCH --partition=gpu
#SBATCH --nodelist=qdd10nb24a10g1
#SBATCH --gres=gpu:1
#SBATCH --time=02:00:00
#SBATCH --chdir=/share/lws/projects/xdeeph
#SBATCH --output=/share/lws/slurm/%x-%j.out
#SBATCH --error=/share/lws/slurm/%x-%j.err
set -euo pipefail
export TMPDIR=/share/lws/projects/xdeeph/tmp/long-supplement/runtime-tmp
export TMP=/share/lws/projects/xdeeph/tmp/long-supplement/runtime-tmp
export TEMP=/share/lws/projects/xdeeph/tmp/long-supplement/runtime-tmp
export XDG_CACHE_HOME=/share/lws/projects/xdeeph/tmp/long-supplement/cache
export MPLCONFIGDIR=/share/lws/projects/xdeeph/tmp/long-supplement/mpl
export JAX_COMPILATION_CACHE_DIR=/share/lws/projects/xdeeph/tmp/long-supplement/jax
export PYTHONPYCACHEPREFIX=/share/lws/projects/xdeeph/tmp/long-supplement/pycache
mkdir -p "$TMPDIR" "$XDG_CACHE_HOME" "$MPLCONFIGDIR" "$JAX_COMPILATION_CACHE_DIR" "$PYTHONPYCACHEPREFIX"
exec /share/lws/environments/deeph/bin/python /share/lws/projects/xdeeph/code/evaluation/register_long_supplement.py
