import hashlib
import json
import math
import os
from pathlib import Path
import re
import signal
import subprocess
import time


RUN = Path('/share/lws/projects/xdeeph/runs/CrI3/runs-v3/retrain-20261001-basis-bessel-n32')
JOB_ID = os.environ['SLURM_JOB_ID']
NAME = 'xDeepH-smoke-CrI3-bessel-n32-no-fallback'
STDOUT = Path(f'/share/lws/slurm/{NAME}-{JOB_ID}.out')
STDERR = Path(f'/share/lws/slurm/{NAME}-{JOB_ID}.err')
RESULT = Path(__file__).parent / f'result-{JOB_ID}.json'
before = set((RUN / 'outputs').glob('*/deepx.log'))
config_hash = hashlib.sha256((RUN / 'config.toml').read_bytes()).hexdigest()
loss_pattern = re.compile(r'Train-Loss\s+([^\s|]+)\s*\|\s*Val-Loss\s+([^\s|]+)')
error_pattern = re.compile(
    r'(?m)^(?:[\w.]+(?:Error|Exception):|F\d{4}\s|LLVM ERROR:|.*FATAL)|'
    r'(?i:triton[^\n]*(?:unsupported|not supported)|'
    r'(?:unsupported|not supported)[^\n]*triton|compil(?:e|ation) fail(?:ed|ure))'
)
process = subprocess.Popen(['bash', str(RUN / 'submit.sh')], start_new_session=True)
outcome = None
loss_line = None
logs = set()


def read(path):
    try:
        return path.read_text(errors='replace')
    except FileNotFoundError:
        return ''


def stop(*_):
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except ProcessLookupError:
        pass


def interrupted(signum, _):
    stop()
    raise SystemExit(128 + signum)


signal.signal(signal.SIGTERM, interrupted)
signal.signal(signal.SIGINT, interrupted)
try:
    while outcome is None:
        logs = set((RUN / 'outputs').glob('*/deepx.log')) - before
        stderr = read(STDERR)
        texts = [stderr, read(STDOUT)] + [read(path) for path in sorted(logs)]
        if any('Algorithm index is out of range' in text for text in texts):
            outcome = 'algorithm_index_out_of_range'
        elif any(error_pattern.search(text) for text in texts):
            outcome = 'exception'
        else:
            for text in texts:
                for line in text.splitlines():
                    match = loss_pattern.search(line)
                    if match:
                        try:
                            normal = all(math.isfinite(float(value)) for value in match.groups())
                        except ValueError:
                            normal = False
                        outcome = 'first_normal_loss' if normal else 'invalid_loss'
                        loss_line = line
                        break
                if outcome:
                    break
        if outcome is None and process.poll() is not None:
            outcome = 'unexpected_process_exit'
        if outcome is None:
            time.sleep(0.2)
finally:
    stop()
    try:
        process.wait(timeout=2)
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGKILL)
        process.wait()

stderr = read(STDERR)
traceback_start = stderr.rfind('Traceback (most recent call last):')
traceback = stderr[traceback_start:] if traceback_start >= 0 else stderr
result = {
    'job_id': JOB_ID,
    'outcome': outcome,
    'first_normal_loss': outcome == 'first_normal_loss',
    'loss_line': loss_line,
    'algorithm_index_out_of_range': 'Algorithm index is out of range' in stderr
        or outcome == 'algorithm_index_out_of_range',
    'traceback_last_30_lines': traceback.splitlines()[-30:],
    'deepx_logs': [str(path) for path in sorted(logs)],
    'config_sha256_before': config_hash,
    'config_sha256_after': hashlib.sha256((RUN / 'config.toml').read_bytes()).hexdigest(),
    'child_returncode': process.returncode,
}
RESULT.write_text(json.dumps(result, indent=2) + '\n')
print(json.dumps(result), flush=True)
raise SystemExit(0 if result['first_normal_loss'] else 1)
