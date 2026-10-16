#!/bin/bash
#SBATCH --job-name=cri3-bilayer-stageA-pilot
#SBATCH --partition=gpu
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=512M
#SBATCH --time=00:05:00
#SBATCH --exclude=qdd10nb24a01g1
#SBATCH --chdir=/share/lws/projects/xdeeph
#SBATCH --output=/share/lws/projects/xdeeph/experiments/cri3-bilayer-data-train-20261016-v1/pilot-%j.out
#SBATCH --error=/share/lws/projects/xdeeph/experiments/cri3-bilayer-data-train-20261016-v1/pilot-%j.err
export CUDA_VISIBLE_DEVICES=""
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
exec /usr/bin/time -v python3 -B experiments/cri3-bilayer-data-train-20261016-v1/pilot.py "$@"
