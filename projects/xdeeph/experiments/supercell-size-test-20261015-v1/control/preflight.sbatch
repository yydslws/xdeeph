#!/bin/bash
#SBATCH --job-name=supercell-preflight
#SBATCH --partition=gpu
#SBATCH --exclude=qdd10nb24a01g1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=/share/lws/projects/xdeeph/experiments/supercell-size-test-20261015-v1/control/preflight-%j.out
#SBATCH --error=/share/lws/projects/xdeeph/experiments/supercell-size-test-20261015-v1/control/preflight-%j.err
set -euo pipefail
export CUDA_VISIBLE_DEVICES='' JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 PYTHONDONTWRITEBYTECODE=1
exec /share/lws/environments/deeph-xlafix/bin/python -B /share/lws/projects/xdeeph/experiments/supercell-size-test-20261015-v1/control/preflight.py
