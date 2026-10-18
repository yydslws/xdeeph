#!/bin/bash
#SBATCH --job-name=common-ref-finish
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=02:00:00
#SBATCH --nodelist=qdd10nb24a02g1
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
exec /share/lws/environments/deeph/bin/python -B /share/lws/projects/xdeeph/experiments/common-reference-identifiability-20261018-v1/control/recover_finish.py
