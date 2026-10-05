#!/bin/bash
#SBATCH --job-name=xDeepH-recovery-CrI3-G128-short
#SBATCH --partition=gpu
#SBATCH --nodelist=qdd10nb24a10g1
#SBATCH --gres=gpu:1
#SBATCH --account=deeph
#SBATCH --qos=normal
#SBATCH --time=50:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --chdir=/share/lws/projects/xdeeph/runs/CrI3/runs-v3/retrain-20261002-basis-gaussian-default128
#SBATCH --output=/share/lws/slurm/%x-%j.out
#SBATCH --error=/share/lws/slurm/%x-%j.err
#SBATCH --no-requeue
set -euo pipefail
export JAX_COMPILATION_CACHE_DIR=/share/lws/cache/jax-deeph-xlafix/runs/CrI3-G128-short
export JAX_ENABLE_COMPILATION_CACHE=true
export JAX_PERSISTENT_CACHE_ENABLE_XLA_CACHES=none
export XLA_FLAGS='--xla_gpu_enable_command_buffer= --xla_gpu_enable_cublaslt=false'
export PYTHONPATH="/share/lws/projects/xdeeph/tmp/smoke-g128-xlafix-20261005/runtime${PYTHONPATH:+:$PYTHONPATH}"
export TMPDIR=/share/lws/projects/xdeeph/tmp/xlafix-recovery-CrI3-G128-short
export TMP="$TMPDIR"
export TEMP="$TMPDIR"
export XDG_CACHE_HOME="$TMPDIR/cache"
export MPLCONFIGDIR="$TMPDIR/matplotlib"
export PYTHONPYCACHEPREFIX="$TMPDIR/pycache"
export MPLBACKEND=Agg
mkdir -p "$TMPDIR" "$XDG_CACHE_HOME" "$MPLCONFIGDIR" "$PYTHONPYCACHEPREFIX" "$JAX_COMPILATION_CACHE_DIR"
if command -v module >/dev/null 2>&1; then module load cuda/12.9; fi
/share/lws/environments/deeph-xlafix/bin/python -u - <<'PY'
import jax, os, sys
print('python=', sys.executable, flush=True)
print('jax_enable_compilation_cache=', jax.config.jax_enable_compilation_cache, flush=True)
print('jax_compilation_cache_dir=', jax.config.jax_compilation_cache_dir, flush=True)
print('jax_persistent_cache_enable_xla_caches=', jax.config.jax_persistent_cache_enable_xla_caches, flush=True)
print('XLA_FLAGS=', os.environ['XLA_FLAGS'], flush=True)
PY
exec /share/lws/environments/deeph-xlafix/bin/deeph train "/share/lws/projects/xdeeph/runs/CrI3/runs-v3/retrain-20261002-basis-gaussian-default128/config.toml"
