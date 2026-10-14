#!/bin/bash
#SBATCH --job-name=robustness-summary-retry
#SBATCH --partition=gpu
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=12:00:00
#SBATCH --chdir=/share/lws/projects/xdeeph
#SBATCH --output=/share/lws/projects/xdeeph/experiments/smoothness-robustness-20261014-v1/control/summary-retry-%A_%a.out
#SBATCH --error=/share/lws/projects/xdeeph/experiments/smoothness-robustness-20261014-v1/control/summary-retry-%A_%a.err
set -euo pipefail
export CUDA_VISIBLE_DEVICES="" JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg
/share/lws/environments/deeph-xlafix/bin/python /share/lws/projects/xdeeph/experiments/smoothness-robustness-20261014-v1/control/finalize.py
