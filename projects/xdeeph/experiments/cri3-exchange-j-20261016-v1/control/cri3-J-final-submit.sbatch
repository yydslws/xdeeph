#!/bin/bash
#SBATCH --job-name=cri3-J-final-submit
#SBATCH --partition=gpu
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=1024M
#SBATCH --time=00:10:00
#SBATCH --exclude=qdd10nb24a01g1
#SBATCH --chdir=/share/lws/projects/xdeeph
#SBATCH --output=/share/lws/projects/xdeeph/experiments/cri3-exchange-j-20261016-v1/control/step2-pilot-%j.out
#SBATCH --error=/share/lws/projects/xdeeph/experiments/cri3-exchange-j-20261016-v1/control/step2-pilot-%j.err
set -euo pipefail
exec >"/share/lws/projects/xdeeph/experiments/cri3-exchange-j-20261016-v1/control/cri3-J-final-submit-${SLURM_JOB_ID}_${SLURM_ARRAY_TASK_ID:-main}.out" 2>"/share/lws/projects/xdeeph/experiments/cri3-exchange-j-20261016-v1/control/cri3-J-final-submit-${SLURM_JOB_ID}_${SLURM_ARRAY_TASK_ID:-main}.err"
scontrol show job "$SLURM_JOB_ID" >"/share/lws/projects/xdeeph/experiments/cri3-exchange-j-20261016-v1/control/slurm-${SLURM_JOB_ID}.txt"
/share/lws/environments/deeph-xlafix/bin/python -B experiments/cri3-exchange-j-20261016-v1/control/relocate_logs.py
export CUDA_VISIBLE_DEVICES="" JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK OPENBLAS_NUM_THREADS=$SLURM_CPUS_PER_TASK MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK
export I_MPI_ROOT=/data/apps/intel/2025.3.1/mpi/2021.17 I_MPI_FABRICS=shm I_MPI_PIN=0
export LD_LIBRARY_PATH=/data/apps/intel/2025.3.1/mpi/2021.17/lib:/data/apps/intel/2025.3.1/mkl/2025.3/lib:/data/apps/intel/2025.3.1/compiler/2025.3/lib:${LD_LIBRARY_PATH:-}
/usr/bin/time -v /share/lws/environments/deeph-xlafix/bin/python -B /share/lws/projects/xdeeph/experiments/cri3-exchange-j-20261016-v1/control/advance.py step3
