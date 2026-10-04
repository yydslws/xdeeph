#!/bin/bash
#SBATCH --job-name=xDeepH-xlafix-build
#SBATCH --partition=gpu
#SBATCH --nodelist=qdd10nb24a10g1
#SBATCH --account=deeph
#SBATCH --qos=normal
#SBATCH --cpus-per-task=32
#SBATCH --mem=192G
#SBATCH --time=24:00:00
#SBATCH --output=/share/lws/projects/xdeeph/control/xlafix-20261005/build-%j.out
#SBATCH --error=/share/lws/projects/xdeeph/control/xlafix-20261005/build-%j.err
#SBATCH --no-requeue
set -euo pipefail
task_root=/share/lws/projects/xdeeph/control/xlafix-20261005
cd "$task_root/jax-jax-v0.11.0"
export PYTHONDONTWRITEBYTECODE=1
unset XLA_FLAGS
exec /share/uv-python/cpython-3.12.12-linux-x86_64-gnu/bin/python3.12 build/build.py build \
  --wheels=jaxlib,jax-cuda-plugin,jax-cuda-pjrt \
  --bazel_path="$task_root/bazel-7.7.0-gcs" \
  --local_xla_path="$task_root/xla-131bf41acb4650e4391a640c3f1859c1c86ad74b" \
  --python_version=3.12 \
  --cuda_version=12.9.1 \
  --cudnn_version=9.8.0 \
  --bazel_startup_options=--output_user_root=/tmp/lws-xlafix-bazel-15624 \
  --bazel_options=--jobs=32 \
  --bazel_options="--distdir=$task_root/build-distfiles" \
  --bazel_options=--repo_env=ML_WHEEL_TYPE=release \
  --output_path="$task_root/wheels"
