"""Gate the authorized recovery on the canary's first normal loss."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import re
import subprocess
import time

ROOT = Path('/share/lws/projects/xdeeph')
BASE = Path(__file__).resolve().parent
OLD = ROOT / 'control/xlafix-20261005/recovery'
CACHE = Path('/share/lws/cache/jax-deeph-xlafix/runs')
LOSS = re.compile(r'Epoch (\d+) .*Train-Loss ([\deE+.\-]+) .*Val-Loss ([\deE+.\-]+)')
ERROR = 'Algorithm index is out of range'


def command(*args):
    return subprocess.run(args, check=True, text=True, capture_output=True).stdout.strip()


def save(record):
    (BASE / 'submissions.json').write_text(json.dumps(record, indent=2) + '\n')


def cache_script(spec, dtr=False):
    category = 'dtr' if dtr else 'training'
    key = spec['key']
    source = (OLD / category / key / 'submit.sh').read_text()
    cache = CACHE / key / 'DTR' if dtr else CACHE / key
    source = re.sub(r'^export JAX_COMPILATION_CACHE_DIR=.*$',
                    f'export JAX_COMPILATION_CACHE_DIR={cache}\n'
                    'export JAX_ENABLE_COMPILATION_CACHE=true\n'
                    'export JAX_PERSISTENT_CACHE_ENABLE_XLA_CACHES=none',
                    source, flags=re.M)
    if dtr:
        source = source.replace(str(ROOT / 'code/evaluation/register_long_supplement.py'),
                                str(BASE / 'dtr-runtime.py') + ' register')
    directory = BASE / category / key
    directory.mkdir(parents=True, exist_ok=True)
    if dtr:
        source = re.sub(r'^#SBATCH --chdir=.*$', f'#SBATCH --chdir={directory}', source, flags=re.M)
    if not dtr:
        probe = '''/share/lws/environments/deeph-xlafix/bin/python -u - <<'PY'
import jax, os, sys
print('python=', sys.executable, flush=True)
print('jax_enable_compilation_cache=', jax.config.jax_enable_compilation_cache, flush=True)
print('jax_compilation_cache_dir=', jax.config.jax_compilation_cache_dir, flush=True)
print('jax_persistent_cache_enable_xla_caches=', jax.config.jax_persistent_cache_enable_xla_caches, flush=True)
print('XLA_FLAGS=', os.environ['XLA_FLAGS'], flush=True)
PY
'''
        source = source.replace('exec /share/lws/environments/deeph-xlafix/bin/deeph train',
                                probe + 'exec /share/lws/environments/deeph-xlafix/bin/deeph train')
    script = directory / 'submit.sh'
    script.write_text(source)
    command('bash', '-n', str(script))
    return script, str(cache)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--canary', required=True)
    parser.add_argument('--log', type=Path, required=True)
    args = parser.parse_args()
    specs = json.loads((OLD / 'training-specs.json').read_text())
    canary_key = 'NiBr2-G128-short'
    record = {'status': 'waiting_for_canary', 'training': {canary_key: args.canary},
              'dtr': {}, 'specs': specs, 'cache': {s['key']: str(CACHE / s['key']) for s in specs}}
    save(record)
    last_status = 0
    err = Path('/share/lws/slurm') / f'xDeepH-recovery-{canary_key}-{args.canary}.err'
    while True:
        text = args.log.read_text() if args.log.exists() else ''
        native = err.read_text() if err.exists() else ''
        if ERROR in text + native:
            command('scancel', args.canary)
            record.update(status='canary_failed', error=native, log=str(args.log))
            save(record)
            print('CANARY_FAIL', flush=True)
            return
        match = LOSS.search(text)
        if match and all(math.isfinite(float(value)) for value in match.groups()[1:]):
            record['canary_loss'] = match.group(0)
            print('CANARY_SUCCESS ' + match.group(0), flush=True)
            break
        queued = command('squeue', '-h', '-j', args.canary, '-o', '%T|%M|%N')
        if not queued:
            record['status'] = 'canary_exited_without_loss'
            save(record)
            raise RuntimeError('Canary exited without a normal loss; recovery withheld')
        if time.time() - last_status >= 60:
            print('WAIT ' + queued, flush=True)
            last_status = time.time()
        time.sleep(5)
    # Verify actual completion markers and registry before any remaining submission.
    registry = json.loads((ROOT / 'control/mappings/models.json').read_text())['models']
    record['skipped'] = []
    record['config_sha256'] = {}
    for spec in specs:
        key = spec['key']
        config = ROOT / spec['config']
        record['config_sha256'][key] = hashlib.sha256(config.read_bytes()).hexdigest()
        if key == canary_key:
            continue
        completed = [str(log) for log in config.parent.glob('outputs/*/deepx.log')
                     if re.search(r'\[done\] Training completed!|Use-Best-Epoch.*Test-Loss', log.read_text())]
        registered = [value for value in registry.values()
                      if value.get('material') == spec['material'] and value.get('run_id') == spec['run_id']]
        if completed or registered:
            record['skipped'].append({'key': key, 'completed': completed, 'registry': registered})
            save(record)
            continue
        script, cache = cache_script(spec)
        job = command('sbatch', '--parsable', str(script)).split(';')[0]
        record['training'][key] = job
        save(record)
        print(f'TRAIN {key} {job} {cache}', flush=True)
    for spec in specs:
        key = spec['key']
        if key not in record['training']:
            continue
        script, cache = cache_script(spec, dtr=True)
        parent = record['training'][key]
        job = command('sbatch', '--parsable', f'--dependency=afterok:{parent}',
                      '--kill-on-invalid-dep=yes', str(script)).split(';')[0]
        record['dtr'][key] = job
        save(record)
        print(f'DTR {key} {job} afterok:{parent}', flush=True)
    record['status'] = 'submitted'
    save(record)
    print('RECOVERY_SUBMITTED', flush=True)


if __name__ == '__main__':
    main()
