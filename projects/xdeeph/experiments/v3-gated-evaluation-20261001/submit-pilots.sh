#!/bin/bash
#SBATCH --job-name=v3-gated-eval-pilot
#SBATCH --partition=gpu
#SBATCH --nodelist=qdd10nb24a10g1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --time=12:00:00
#SBATCH --chdir=/share/lws/projects/xdeeph/experiments/v3-gated-evaluation-20261001
#SBATCH --output=/share/lws/slurm/%x-%j.out
#SBATCH --error=/share/lws/slurm/%x-%j.err
set -euo pipefail
export TMPDIR=/share/lws/projects/xdeeph/tmp TMP=/share/lws/projects/xdeeph/tmp TEMP=/share/lws/projects/xdeeph/tmp
export XDG_CACHE_HOME=/share/lws/projects/xdeeph/tmp/v3-gated-evaluation/cache MPLCONFIGDIR=/share/lws/projects/xdeeph/tmp/v3-gated-evaluation/mpl
export JAX_COMPILATION_CACHE_DIR=/share/lws/projects/xdeeph/tmp/v3-gated-evaluation/jax PYTHONPYCACHEPREFIX=/share/lws/projects/xdeeph/tmp/v3-gated-evaluation/pycache
export OPENBLAS_NUM_THREADS=8 OMP_NUM_THREADS=8
mkdir -p "$TMPDIR" "$XDG_CACHE_HOME" "$MPLCONFIGDIR" "$JAX_COMPILATION_CACHE_DIR" "$PYTHONPYCACHEPREFIX"
if command -v module >/dev/null 2>&1; then module load cuda/12.9; fi
/share/lws/environments/deeph/bin/python /share/lws/projects/xdeeph/code/v3_gated_evaluation.py evaluate --index 26
/share/lws/environments/deeph/bin/python /share/lws/projects/xdeeph/code/v3_gated_evaluation.py evaluate --index 39
/share/lws/environments/deeph/bin/python /share/lws/projects/xdeeph/code/v3_gated_evaluation.py submit-rest
