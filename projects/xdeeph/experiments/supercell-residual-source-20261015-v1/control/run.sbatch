#!/bin/bash
#SBATCH --partition=gpu
#SBATCH --job-name=supercell-residual-source
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --exclude=qdd10nb24a01g1
#SBATCH --output=/share/lws/projects/xdeeph/experiments/supercell-residual-source-20261015-v1/control/slurm-%j.out
#SBATCH --error=/share/lws/projects/xdeeph/experiments/supercell-residual-source-20261015-v1/control/slurm-%j.err
set -euo pipefail
export CUDA_VISIBLE_DEVICES='' JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 PYTHONDONTWRITEBYTECODE=1
cd /share/lws/projects/xdeeph
exec /share/lws/environments/deeph-xlafix/bin/python -B experiments/supercell-residual-source-20261015-v1/control/job.py
