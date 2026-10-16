#!/bin/bash
#SBATCH --job-name=nibr2-paper-collect-final
#SBATCH --partition=gpu
#SBATCH --exclude=qdd10nb24a01g1
#SBATCH --cpus-per-task=12
#SBATCH --mem=9733M
#SBATCH --time=51
#SBATCH --output=/share/lws/projects/xdeeph/experiments/nibr2-spiral-bands-paper-20261016-v1/control/collect-final-%j.out
#SBATCH --error=/share/lws/projects/xdeeph/experiments/nibr2-spiral-bands-paper-20261016-v1/control/collect-final-%j.err
set -euo pipefail
cd /share/lws/projects/xdeeph
export CUDA_VISIBLE_DEVICES="" JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 PYTHONDONTWRITEBYTECODE=1
exec /share/lws/environments/deeph-xlafix/bin/python -B /share/lws/projects/xdeeph/experiments/nibr2-spiral-bands-paper-20261016-v1/control/workflow.py collect
