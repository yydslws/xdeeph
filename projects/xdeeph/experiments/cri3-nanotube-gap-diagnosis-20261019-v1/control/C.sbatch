#!/bin/bash
set -euo pipefail
export CUDA_VISIBLE_DEVICES="" JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 PYTHONDONTWRITEBYTECODE=1
export I_MPI_ROOT=/data/apps/intel/2025.3.1/mpi/2021.17 I_MPI_FABRICS=shm I_MPI_PIN=0
export LD_LIBRARY_PATH=/data/apps/intel/2025.3.1/mpi/2021.17/lib:/data/apps/intel/2025.3.1/mkl/2025.3/lib:/data/apps/intel/2025.3.1/compiler/2025.3/lib:${LD_LIBRARY_PATH:-}
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8
cd /share/lws/projects/xdeeph
/usr/bin/time -v /share/lws/environments/deeph-xlafix/bin/python -B experiments/cri3-nanotube-gap-diagnosis-20261019-v1/control/run_c.py
