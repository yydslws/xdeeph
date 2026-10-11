#!/bin/bash
#SBATCH --job-name=j-decomp-final
#SBATCH --partition=gpu
#SBATCH --nodelist=qdd10nb24a10g1
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=01:00:00
#SBATCH --chdir=/share/lws/projects/xdeeph
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES='' JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
exec > experiments/j-error-decomposition-20261011-v1/control/finalize.log 2>&1
PY=/share/lws/environments/deeph/bin/python
TASK_DIR=experiments/j-error-decomposition-20261011-v1/control
"$PY" -B "$TASK_DIR/validate_final.py"
"$PY" -B "$TASK_DIR/extra_figures.py"
"$PY" -B "$TASK_DIR/conclusions.py"
"$PY" -B "$TASK_DIR/concise_results.py"
