#!/bin/bash
#SBATCH --job-name=spec-s3-gate
#SBATCH --partition=gpu
#SBATCH --nodelist=qdd10nb24a10g1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --chdir=/share/lws/projects/xdeeph/control/spec-rough-v1-s3/conditional-controller
#SBATCH --output=/share/lws/slurm/%x-%j.out
#SBATCH --error=/share/lws/slurm/%x-%j.err
set -euo pipefail
export TMPDIR=/share/lws/projects/xdeeph/tmp
export TMP="$TMPDIR" TEMP="$TMPDIR"
export MPLCONFIGDIR="$TMPDIR/matplotlib" XDG_CACHE_HOME="$TMPDIR/cache"
export PYTHONPYCACHEPREFIX="$TMPDIR/pycache"
mkdir -p "$TMPDIR" "$MPLCONFIGDIR" "$XDG_CACHE_HOME" "$PYTHONPYCACHEPREFIX"
export PYTHONPATH=/share/lws/projects/xdeeph/code
/share/lws/environments/deeph/bin/python /share/lws/projects/xdeeph/code/evaluation/spectral_s3.py submit
