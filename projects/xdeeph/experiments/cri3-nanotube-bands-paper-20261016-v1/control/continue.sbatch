#!/bin/bash
#SBATCH --job-name=cri3-bands-continue
#SBATCH --partition=gpu
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --exclude=qdd10nb24a01g1
#SBATCH --dependency=afterok:22904
#SBATCH --chdir=/share/lws/projects/xdeeph
set -euo pipefail
export CUDA_VISIBLE_DEVICES="" JAX_PLATFORMS=cpu PYTHONDONTWRITEBYTECODE=1
exec /share/lws/environments/deeph-xlafix/bin/python -B experiments/cri3-nanotube-bands-paper-20261016-v1/control/continue.py
