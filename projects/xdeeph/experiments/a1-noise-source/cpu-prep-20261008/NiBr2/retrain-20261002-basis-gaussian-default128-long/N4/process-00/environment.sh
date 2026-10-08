# Preparation only. GPU cases inherit scheduler CUDA_VISIBLE_DEVICES.
export XLA_FLAGS='--xla_gpu_enable_command_buffer= --xla_gpu_enable_cublaslt=false'
export JAX_ENABLE_X64=0
export JAX_PLATFORMS=cpu
unset JAX_PLATFORM_NAME
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export JAX_COMPILATION_CACHE_DIR=/share/lws/projects/xdeeph/experiments/a1-noise-source/cpu-prep-20261008/NiBr2/retrain-20261002-basis-gaussian-default128-long/N4/jax-cache
export JAX_PERSISTENT_CACHE_ENABLE_XLA_CACHES=none
export PYTHONPATH=/share/lws/projects/xdeeph/tmp/smoke-g128-xlafix-20261005/runtime:/share/lws/projects/xdeeph/code
export CUDA_VISIBLE_DEVICES=''
