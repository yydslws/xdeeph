#!/bin/bash
#SBATCH --job-name=nibr2-paper-pilot
#SBATCH --partition=gpu
#SBATCH --exclude=qdd10nb24a01g1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32768M
#SBATCH --time=240
#SBATCH --output=/share/lws/projects/xdeeph/experiments/nibr2-spiral-bands-paper-20261016-v1/control/pilot-%j.out
#SBATCH --error=/share/lws/projects/xdeeph/experiments/nibr2-spiral-bands-paper-20261016-v1/control/pilot-%j.err
set -euo pipefail
cd /share/lws/projects/xdeeph
export CUDA_VISIBLE_DEVICES="" JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 PYTHONDONTWRITEBYTECODE=1
exec /share/lws/environments/deeph-xlafix/bin/python -B /share/lws/projects/xdeeph/experiments/nibr2-spiral-bands-paper-20261016-v1/control/workflow.py pilot
