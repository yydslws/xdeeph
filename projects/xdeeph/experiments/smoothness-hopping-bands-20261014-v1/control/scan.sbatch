#!/bin/bash
#SBATCH --job-name=hopping-bands-scan
#SBATCH --partition=gpu
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=24:00:00
#SBATCH --output=/share/lws/projects/xdeeph/experiments/smoothness-hopping-bands-20261014-v1/control/scan-%A_%a.out
#SBATCH --error=/share/lws/projects/xdeeph/experiments/smoothness-hopping-bands-20261014-v1/control/scan-%A_%a.err
#SBATCH --array=0-95
set -euo pipefail
export CUDA_VISIBLE_DEVICES="" JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg
/share/lws/environments/deeph-xlafix/bin/python /share/lws/projects/xdeeph/experiments/smoothness-hopping-bands-20261014-v1/control/workflow.py run "$SLURM_ARRAY_TASK_ID"
