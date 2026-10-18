#!/bin/bash
#SBATCH --job-name=common-ref-report
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=01:00:00
#SBATCH --exclude=qdd10nb24a01g1
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
exec /share/lws/environments/deeph/bin/python -B /share/lws/projects/xdeeph/experiments/common-reference-identifiability-20261018-v1/control/write_report.py
