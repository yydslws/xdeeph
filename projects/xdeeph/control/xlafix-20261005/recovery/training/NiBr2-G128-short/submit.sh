#!/bin/bash
#SBATCH --job-name=xDeepH-recovery-NiBr2-G128-short
#SBATCH --partition=gpu
#SBATCH --nodelist=qdd10nb24a10g1
#SBATCH --gres=gpu:1
#SBATCH --account=deeph
#SBATCH --qos=normal
#SBATCH --time=50:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --chdir=/share/lws/projects/xdeeph/runs/NiBr2/runs-v3/retrain-20261002-basis-gaussian-default128
#SBATCH --output=/share/lws/slurm/%x-%j.out
#SBATCH --error=/share/lws/slurm/%x-%j.err
#SBATCH --no-requeue
set -euo pipefail
export JAX_COMPILATION_CACHE_DIR=/share/lws/cache/jax-deeph-xlafix/runs/NiBr2-G128-short
export JAX_PERSISTENT_CACHE_ENABLE_XLA_CACHES=none
export XLA_FLAGS='--xla_gpu_enable_command_buffer= --xla_gpu_enable_cublaslt=false'
export PYTHONPATH="/share/lws/projects/xdeeph/tmp/smoke-g128-xlafix-20261005/runtime${PYTHONPATH:+:$PYTHONPATH}"
export TMPDIR=/share/lws/projects/xdeeph/tmp/xlafix-recovery-NiBr2-G128-short
export TMP="$TMPDIR"
export TEMP="$TMPDIR"
export XDG_CACHE_HOME="$TMPDIR/cache"
export MPLCONFIGDIR="$TMPDIR/matplotlib"
export PYTHONPYCACHEPREFIX="$TMPDIR/pycache"
export MPLBACKEND=Agg
mkdir -p "$TMPDIR" "$XDG_CACHE_HOME" "$MPLCONFIGDIR" "$PYTHONPYCACHEPREFIX" "$JAX_COMPILATION_CACHE_DIR"
echo "JAX_COMPILATION_CACHE_DIR=$JAX_COMPILATION_CACHE_DIR"
echo "JAX_PERSISTENT_CACHE_ENABLE_XLA_CACHES=$JAX_PERSISTENT_CACHE_ENABLE_XLA_CACHES"
echo "XLA_FLAGS=$XLA_FLAGS"
if command -v module >/dev/null 2>&1; then module load cuda/12.9; fi
 /share/lws/environments/deeph-xlafix/bin/python - <<'PY'
import jax
print("jax_compilation_cache_dir=", jax.config.jax_compilation_cache_dir)
print("jax_persistent_cache_enable_xla_caches=", jax.config.jax_persistent_cache_enable_xla_caches)
PY
exec /share/lws/environments/deeph-xlafix/bin/deeph train "/share/lws/projects/xdeeph/runs/NiBr2/runs-v3/retrain-20261002-basis-gaussian-default128/config.toml"
