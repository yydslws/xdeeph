#!/bin/bash
#SBATCH --job-name=se-wide-v1-cpu
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --exclude=qdd10nb24a[01,05-08,10]g1
#SBATCH --array=0-339%128
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --chdir=/share/lws/projects/xdeeph
#SBATCH --output=/share/lws/projects/xdeeph/control/se-taylor-wide-v1/%A_%a.out
#SBATCH --error=/share/lws/projects/xdeeph/control/se-taylor-wide-v1/%A_%a.err
set -euo pipefail
export CUDA_VISIBLE_DEVICES="" JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4
export PYTHONPATH=/share/lws/projects/xdeeph/control/energy-validation-20261009-v1/runtime-deps:/share/lws/projects/xdeeph/code
export JAX_ENABLE_COMPILATION_CACHE=true JAX_COMPILATION_CACHE_MAX_SIZE=1099511627776
/share/lws/environments/deeph/bin/python /share/lws/projects/xdeeph/control/se-taylor-wide-v1/run.py task "$SLURM_ARRAY_TASK_ID"
