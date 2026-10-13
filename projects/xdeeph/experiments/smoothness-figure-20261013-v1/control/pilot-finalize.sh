#!/bin/bash
#SBATCH --job-name=smoothness-pilot-finalize
#SBATCH --partition=gpu
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=24:00:00
#SBATCH --output=/share/lws/projects/xdeeph/experiments/smoothness-figure-20261013-v1/control/pilot-finalize-%j.out
#SBATCH --error=/share/lws/projects/xdeeph/experiments/smoothness-figure-20261013-v1/control/pilot-finalize-%j.err
#SBATCH --nodelist=qdd10nb24a02g1
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg
/share/lws/environments/deeph-xlafix/bin/python /share/lws/projects/xdeeph/experiments/smoothness-figure-20261013-v1/control/finalize-pilot.py
