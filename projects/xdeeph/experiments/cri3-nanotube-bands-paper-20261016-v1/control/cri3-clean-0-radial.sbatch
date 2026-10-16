#!/bin/bash
set -euo pipefail
export CUDA_VISIBLE_DEVICES="" JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 PYTHONDONTWRITEBYTECODE=1
export I_MPI_ROOT=/data/apps/intel/2025.3.1/mpi/2021.17 I_MPI_FABRICS=shm I_MPI_PIN=0
export LD_LIBRARY_PATH=/data/apps/intel/2025.3.1/mpi/2021.17/lib:/data/apps/intel/2025.3.1/mkl/2025.3/lib:/data/apps/intel/2025.3.1/compiler/2025.3/lib:${LD_LIBRARY_PATH:-}
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK" OPENBLAS_NUM_THREADS="$SLURM_CPUS_PER_TASK" MKL_NUM_THREADS="$SLURM_CPUS_PER_TASK"
cd /share/lws/projects/xdeeph
/usr/bin/time -v /share/lws/environments/deeph-xlafix/bin/python -B /share/lws/projects/xdeeph/experiments/cri3-nanotube-bands-paper-20261016-v1/control/bands_workflow.py cleanup /share/lws/projects/xdeeph/experiments/cri3-nanotube-bands-paper-20261016-v1/inference/CrI3-G160-short-seed42/radial/receipt.json
