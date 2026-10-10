#!/bin/bash
#SBATCH --job-name=dtr-wide-report-cpu
#SBATCH --partition=gpu
#SBATCH --nodelist=qdd10nb24a03g1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --chdir=/share/lws/projects/xdeeph
set -euo pipefail
export CUDA_VISIBLE_DEVICES="" JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4
export PYTHONPATH=/share/lws/projects/xdeeph/code
export PYTHONPYCACHEPREFIX=/share/lws/projects/xdeeph/results/CrI3/dtr-seed-variance-20261010-v1/wide-pilot/tmp/report-pycache
/share/lws/environments/deeph/bin/python /share/lws/projects/xdeeph/control/dtr-seed-variance-20261010-v1/wide.py aggregate
/share/lws/environments/deeph/bin/python /share/lws/projects/xdeeph/control/dtr-seed-variance-20261010-v1/report.py
