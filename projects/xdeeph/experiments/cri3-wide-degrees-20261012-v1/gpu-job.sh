#!/bin/bash
#SBATCH --partition=gpu
#SBATCH --nodelist=qdd10nb24a10g1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --chdir=/share/lws/projects/xdeeph
set -euo pipefail
export TMPDIR=/tmp TMP=/tmp TEMP=/tmp
export JAX_ENABLE_X64=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1
export JAX_PLATFORMS=cuda
unset JAX_PLATFORM_NAME
export XLA_FLAGS='--xla_gpu_enable_command_buffer= --xla_gpu_enable_cublaslt=false'
export PYTHONPATH=/share/lws/projects/xdeeph/control/energy-validation-20261009-v1/runtime-deps:/share/lws/projects/xdeeph/code
if command -v module >/dev/null 2>&1; then module load cuda/12.9; fi
E=/share/lws/projects/xdeeph/experiments/cri3-wide-degrees-20261012-v1
if [[ "$1" = pilot ]]; then
 nvidia-smi --query-gpu=index,name,memory.total,memory.used --format=csv,noheader > "$E/gpu-pilot-device.txt"
 /share/lws/environments/deeph/bin/python -B "$E/gpu-workflow.py" pilot
else
 /share/lws/environments/deeph/bin/python -B "$E/gpu-workflow.py" "$1" "$SLURM_ARRAY_TASK_ID"
fi
