#!/bin/bash
# xDeepH directional response benchmark job graph node
#SBATCH --job-name=basis-DTR-NiBr2-B12-long
#SBATCH --partition=gpu
#SBATCH --nodelist=qdd10nb24a10g1
#SBATCH --gres=gpu:1
#SBATCH --chdir=/share/lws/projects/xdeeph/control/evaluations/basis-dependencies-20261003/NiBr2/capacity-scan-bessel-n12-long
#SBATCH --output=/share/lws/slurm/%x-%j.out
#SBATCH --error=/share/lws/slurm/%x-%j.err
#SBATCH --time=02:00:00
set -euo pipefail
unset JAX_PLATFORMS JAX_PLATFORM_NAME
export TMPDIR=/share/lws/projects/xdeeph/tmp
export TMP="$TMPDIR" TEMP="$TMPDIR"
export XDG_CACHE_HOME="$TMPDIR/cache" MPLCONFIGDIR="$TMPDIR/matplotlib"
export JAX_COMPILATION_CACHE_DIR="$TMPDIR/jax-cache" PYTHONPYCACHEPREFIX="$TMPDIR/pycache"
mkdir -p "$TMPDIR" "$XDG_CACHE_HOME" "$MPLCONFIGDIR" "$JAX_COMPILATION_CACHE_DIR" "$PYTHONPYCACHEPREFIX"
mkdir -p '/share/lws/projects/xdeeph/control/evaluations/basis-dependencies-20261003/NiBr2/capacity-scan-bessel-n12-long'
/share/lws/environments/deeph/bin/python /share/lws/projects/xdeeph/code/evaluation/register_long_supplement.py --material NiBr2 --run-id capacity-scan-bessel-n12-long --stage long --basis-type bessel --basis-num 12
