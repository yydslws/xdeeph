#!/bin/bash
#SBATCH --job-name=xDeepH-smoke-CrI3-bessel-n32-no-fallback
#SBATCH --partition=gpu
#SBATCH --nodelist=qdd10nb24a10g1
#SBATCH --gres=gpu:1
#SBATCH --account=deeph
#SBATCH --qos=normal
#SBATCH --time=50:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --chdir=/share/lws/projects/xdeeph/runs/CrI3/runs-v3/retrain-20261001-basis-bessel-n32
#SBATCH --output=/share/lws/slurm/%x-%j.out
#SBATCH --error=/share/lws/slurm/%x-%j.err
#SBATCH --no-requeue
set -euo pipefail
export XLA_FLAGS="${XLA_FLAGS:-} --xla_gpu_cublas_fallback=false"
exec /share/lws/environments/deeph/bin/python /share/lws/projects/xdeeph/control/smoke-cri3-b32-cublas-fallback-20261004/monitor.py
