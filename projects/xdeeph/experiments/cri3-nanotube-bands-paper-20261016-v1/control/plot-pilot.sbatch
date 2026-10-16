#!/bin/bash
#SBATCH --job-name=cri3-reference-plot
#SBATCH --partition=gpu
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --exclude=qdd10nb24a01g1
#SBATCH --chdir=/share/lws/projects/xdeeph
#SBATCH --output=/share/lws/projects/xdeeph/experiments/cri3-nanotube-bands-paper-20261016-v1/control/paper-%j.out
#SBATCH --error=/share/lws/projects/xdeeph/experiments/cri3-nanotube-bands-paper-20261016-v1/control/paper-%j.err
set -euo pipefail
export CUDA_VISIBLE_DEVICES="" JAX_PLATFORMS=cpu PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8
/usr/bin/time -v /share/lws/environments/deeph-xlafix/bin/python -B experiments/cri3-nanotube-bands-paper-20261016-v1/control/reference_plot.py
