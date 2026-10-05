"""Apply this campaign's runtime settings to the existing DTR workflow."""
import json
import os
from pathlib import Path
import sys

ROOT = Path('/share/lws/projects/xdeeph')
ENV = Path('/share/lws/environments/deeph-xlafix')
WRAPPER = Path(__file__).resolve()
GUARD = ROOT / 'tmp/smoke-g128-xlafix-20261005/runtime'
sys.path.insert(0, str(ROOT / 'code'))

from evaluation import submit_basis_size_smoothness as smooth

smooth.PYTHON = ENV / 'bin/python'
smooth.DEEPh = ENV / 'bin/deeph'
_benchmark_script = smooth.benchmark_script


def benchmark_script(destination, material, run_id, node, command):
    command = command.replace(
        str(ROOT / 'code/evaluation/submit_basis_size_smoothness.py'),
        str(WRAPPER) + ' controller',
    ).replace(
        str(ROOT / 'code/evaluation/basis_size_infer.py'),
        str(WRAPPER) + ' infer',
    )
    lines = _benchmark_script(destination, material, run_id, node, command).splitlines()
    exports = [
        'export JAX_ENABLE_COMPILATION_CACHE=true',
        'export JAX_COMPILATION_CACHE_DIR=' + os.environ['JAX_COMPILATION_CACHE_DIR'],
        'export JAX_PERSISTENT_CACHE_ENABLE_XLA_CACHES=none',
        "export XLA_FLAGS='--xla_gpu_enable_command_buffer= --xla_gpu_enable_cublaslt=false'",
        'export PYTHONPATH="' + str(GUARD) + '${PYTHONPATH:+:$PYTHONPATH}"',
        'export PYTHONPYCACHEPREFIX="$TMPDIR/pycache"',
    ]
    output = []
    for line in lines:
        if line.startswith('export JAX_COMPILATION_CACHE_DIR='):
            output.extend(exports)
        else:
            output.append(line)
    return '\n'.join(output) + '\n'


smooth.benchmark_script = benchmark_script
mode = sys.argv.pop(1)
if mode == 'controller':
    smooth.main()
elif mode == 'infer':
    from evaluation import basis_size_infer
    basis_size_infer.DEEPh = str(ENV / 'bin/deeph')
    basis_size_infer.main()
elif mode == 'register':
    from evaluation import register_long_supplement as register
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--material', required=True)
    parser.add_argument('--run-id', required=True)
    parser.add_argument('--stage', required=True)
    parser.add_argument('--basis-type', required=True)
    parser.add_argument('--basis-num', type=int, required=True)
    args = parser.parse_args()
    targets = [(args.material, args.run_id, args.basis_type, args.basis_num)]
    registered = register.register(targets, args.stage)
    roots = register.prepare_roots(targets, args.stage)
    jobs = register.submit_scoring(roots, args.stage)
    print(json.dumps({'registered': registered, 'jobs': jobs}, indent=2))
else:
    raise SystemExit('Unknown DTR runtime mode: ' + mode)
