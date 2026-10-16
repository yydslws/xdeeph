#!/bin/bash
#SBATCH --partition=gpu
#SBATCH --exclude=qdd10nb24a01g1
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=00:15:00
#SBATCH --job-name=accuracy-paper-dispatch
#SBATCH --chdir=/share/lws/projects/xdeeph
#SBATCH --output=/share/lws/projects/xdeeph/experiments/accuracy-vs-paper-20261016-v1/control/dispatch-%j.out
#SBATCH --error=/share/lws/projects/xdeeph/experiments/accuracy-vs-paper-20261016-v1/control/dispatch-%j.err
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=''
exec /share/lws/environments/deeph-xlafix/bin/python -B experiments/accuracy-vs-paper-20261016-v1/control/submit_formal.py
