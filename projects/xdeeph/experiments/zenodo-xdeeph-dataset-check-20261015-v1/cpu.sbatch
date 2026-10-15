#!/bin/bash
#SBATCH --job-name=zenodo-dataset-check
#SBATCH --partition=gpu
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --exclude=qdd10nb24a01g1
#SBATCH --chdir=/share/lws/projects/xdeeph
#SBATCH --output=/share/lws/projects/xdeeph/experiments/zenodo-xdeeph-dataset-check-20261015-v1/cpu-%j.out
#SBATCH --error=/share/lws/projects/xdeeph/experiments/zenodo-xdeeph-dataset-check-20261015-v1/cpu-%j.err
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
export PYTHONDONTWRITEBYTECODE=1
export CUDA_VISIBLE_DEVICES=""
exec /share/lws/environments/deeph/bin/python -B experiments/zenodo-xdeeph-dataset-check-20261015-v1/cpu_driver.py
