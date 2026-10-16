#!/bin/bash
#SBATCH --job-name=cri3-bilayer-final-hash
#SBATCH --partition=gpu
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=109M
#SBATCH --time=00:01:00
#SBATCH --exclude=qdd10nb24a01g1
#SBATCH --chdir=/share/lws/projects/xdeeph
#SBATCH --output=/share/lws/projects/xdeeph/experiments/cri3-bilayer-data-train-20261016-v1/verify-%j.out
#SBATCH --error=/share/lws/projects/xdeeph/experiments/cri3-bilayer-data-train-20261016-v1/verify-%j.err
export CUDA_VISIBLE_DEVICES=""
export PYTHONDONTWRITEBYTECODE=1
exec /usr/bin/time -v python3 -B experiments/cri3-bilayer-data-train-20261016-v1/verify.py
