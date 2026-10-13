#!/bin/bash
#SBATCH --partition=gpu
#SBATCH --exclude=qdd10nb24a01g1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=7-00:00:00
#SBATCH --chdir=/share/lws/projects/xdeeph/experiments/nibr2-double-long-20261011-v1/control
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES='' JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4
export PYTHONPATH=/share/lws/projects/xdeeph/control/energy-validation-20261009-v1/runtime-deps:/share/lws/projects/xdeeph/code
/share/lws/environments/deeph/bin/python -B /share/lws/projects/xdeeph/experiments/nibr2-double-long-20261011-v1/control/evaluate.py plan

exec /share/lws/environments/deeph/bin/python -B /share/lws/projects/xdeeph/experiments/j-error-decomposition-20261012-v2/control/double_long.py prepare
