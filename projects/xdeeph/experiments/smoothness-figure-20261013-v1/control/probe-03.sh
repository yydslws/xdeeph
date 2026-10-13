#!/bin/bash
#SBATCH --job-name=smoothness-probe-03
#SBATCH --partition=gpu
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=24:00:00
#SBATCH --output=/share/lws/projects/xdeeph/experiments/smoothness-figure-20261013-v1/control/probe-03-%j.out
#SBATCH --error=/share/lws/projects/xdeeph/experiments/smoothness-figure-20261013-v1/control/probe-03-%j.err
#SBATCH --nodelist=qdd10nb24a03g1
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg
/share/lws/environments/deeph-xlafix/bin/python /share/lws/projects/xdeeph/experiments/smoothness-figure-20261013-v1/control/node-probe.py
