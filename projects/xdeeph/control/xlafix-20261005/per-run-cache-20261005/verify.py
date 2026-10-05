"""Check recovery dependencies and the first two newly started trainings."""
import json
import math
from pathlib import Path
import re
import subprocess
import time

BASE = Path(__file__).resolve().parent
ROOT = Path('/share/lws/projects/xdeeph')
SLURM = Path('/share/lws/slurm')
LOSS = re.compile(r'Epoch (\d+) .*Train-Loss ([\deE+.\-]+) .*Val-Loss ([\deE+.\-]+)')


def command(*args):
    return subprocess.run(args, text=True, capture_output=True, check=True).stdout.strip()


def main():
    record = json.loads((BASE / 'submissions.json').read_text())
    assert record['status'] == 'submitted'
    paths = list(record['cache'].values())
    assert len(set(paths)) == len(paths)
    result = {'dependencies': {}, 'runtime': {}, 'first_losses': {}, 'algorithm_error': None}
    for key, job in record['dtr'].items():
        control = command('scontrol', 'show', 'job', job, '-o')
        expected = 'afterok:' + record['training'][key]
        assert expected in control, (key, expected, control)
        result['dependencies'][job] = expected
    targets = [key for key in record['training'] if key != 'NiBr2-G128-short'][:2]
    last_status = 0
    while True:
        for spec in record['specs']:
            key = spec['key']
            if key not in record['training']:
                continue
            job = record['training'][key]
            prefix = f'xDeepH-recovery-{key}-{job}'
            err = SLURM / (prefix + '.err')
            stdout = SLURM / (prefix + '.out')
            native = err.read_text() if err.exists() else ''
            output = stdout.read_text() if stdout.exists() else ''
            if 'Algorithm index is out of range' in native + output:
                command('scancel', *record['training'].values(), *record['dtr'].values())
                result['algorithm_error'] = {'key': key, 'job': job, 'native_log': str(err)}
                (BASE / 'verification.json').write_text(json.dumps(result, indent=2) + '\n')
                print('RECOVERY_ALGORITHM_ERROR ' + key, flush=True)
                return
            if 'jax_persistent_cache_enable_xla_caches= none' in output:
                assert record['cache'][key] in output
                result['runtime'][key] = {'cache': record['cache'][key], 'xla_caches': 'none'}
            if key not in targets or key in result['first_losses']:
                continue
            config_dir = (ROOT / spec['config']).parent
            logs = sorted(config_dir.glob('outputs/*/deepx.log'))
            text = logs[-1].read_text() if logs else ''
            match = LOSS.search(text)
            if match and all(math.isfinite(float(value)) for value in match.groups()[1:]):
                result['first_losses'][key] = match.group(0)
                print(f'FIRST_LOSS {key} {match.group(0)}', flush=True)
            elif not command('squeue', '-h', '-j', job, '-o', '%T'):
                raise RuntimeError(f'{key} job {job} exited before first loss; see {err}')
        (BASE / 'verification.json').write_text(json.dumps(result, indent=2) + '\n')
        if all(key in result['first_losses'] for key in targets):
            print('MINIMAL_VERIFICATION_DONE', flush=True)
            return
        if time.time() - last_status >= 60:
            print('WAIT_FIRST_LOSSES ' + ','.join(targets), flush=True)
            last_status = time.time()
        time.sleep(5)


if __name__ == '__main__':
    main()
