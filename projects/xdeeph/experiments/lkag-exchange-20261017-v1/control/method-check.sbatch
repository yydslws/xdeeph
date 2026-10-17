#!/bin/bash
#SBATCH --job-name=lkag-method
#SBATCH --partition=gpu
#SBATCH --exclude=qdd10nb24a01g1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:10:00
#SBATCH --output=/share/lws/projects/xdeeph/experiments/lkag-exchange-20261017-v1/logs/method-%j.out
#SBATCH --error=/share/lws/projects/xdeeph/experiments/lkag-exchange-20261017-v1/logs/method-%j.err
set -euo pipefail
export CUDA_VISIBLE_DEVICES='' JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
/share/lws/environments/deeph/bin/python /share/lws/projects/xdeeph/experiments/lkag-exchange-20261017-v1/control/check_method.py
