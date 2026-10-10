#!/bin/bash
#SBATCH --job-name=cri-compat-basis-report
#SBATCH --partition=gpu
#SBATCH --nodelist=qdd10nb24a10g1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=02:00:00
#SBATCH --chdir=/share/lws/projects/xdeeph
#SBATCH --output=/share/lws/projects/xdeeph/control/basis-seeds-followup-20261010-v1/%x-%A_%a.out
#SBATCH --error=/share/lws/projects/xdeeph/control/basis-seeds-followup-20261010-v1/%x-%A_%a.err
set -euo pipefail
export BASIS_MODELS_PLAN=/share/lws/projects/xdeeph/control/basis-seeds-followup-20261010-v1/seed-resumption-20261010/effective-models-plan.json
export CUDA_VISIBLE_DEVICES='' JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export PYTHONPATH=/share/lws/projects/xdeeph/control/energy-validation-20261009-v1/runtime-deps:/share/lws/projects/xdeeph/code
export PYTHONPYCACHEPREFIX=/share/lws/projects/xdeeph/control/basis-seeds-followup-20261010-v1/pycache
export JAX_ENABLE_COMPILATION_CACHE=true JAX_COMPILATION_CACHE_MAX_SIZE=8589934592
/share/lws/environments/deeph/bin/python /share/lws/projects/xdeeph/control/basis-seeds-followup-20261010-v1/report.py basis
