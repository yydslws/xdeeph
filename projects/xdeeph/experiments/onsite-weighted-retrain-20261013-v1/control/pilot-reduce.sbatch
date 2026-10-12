#!/bin/bash
#SBATCH --job-name=onsite-weight-pilot-reduce
#SBATCH --partition=gpu
#SBATCH --nodelist=qdd10nb24a10g1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=1-00:00:00
#SBATCH --chdir=/share/lws/projects/xdeeph/experiments/onsite-weighted-retrain-20261013-v1
#SBATCH --output=/share/lws/projects/xdeeph/experiments/onsite-weighted-retrain-20261013-v1/control/pilot-%j.log
#SBATCH --error=/share/lws/projects/xdeeph/experiments/onsite-weighted-retrain-20261013-v1/control/pilot-%j.err
set -euo pipefail
exec > /share/lws/projects/xdeeph/experiments/onsite-weighted-retrain-20261013-v1/control/pilot-reduce-${SLURM_JOB_ID}.log 2> /share/lws/projects/xdeeph/experiments/onsite-weighted-retrain-20261013-v1/control/pilot-reduce-${SLURM_JOB_ID}.err
export PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES='' JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export MPLCONFIGDIR=/share/lws/projects/xdeeph/experiments/onsite-weighted-retrain-20261013-v1/control/mpl
exec /share/lws/environments/deeph/bin/python -B control/evaluate.py pilot-reduce
