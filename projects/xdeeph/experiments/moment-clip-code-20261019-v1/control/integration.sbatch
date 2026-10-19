#!/bin/bash
#SBATCH --job-name=moment-clip-regression
#SBATCH --partition=gpu
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=/share/lws/projects/xdeeph/experiments/moment-clip-code-20261019-v1/integration-tests.log
set -euo pipefail
cd /share/lws/projects/xdeeph
export CUDA_VISIBLE_DEVICES='' JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=code RUN_MOMENT_CLIP_SLOW=1
exec srun --cpu-bind=cores /share/lws/environments/deeph/bin/python -B -m unittest discover -s code/tests/current -p test_moment_clip.py -k MomentClipSlowTests -v
