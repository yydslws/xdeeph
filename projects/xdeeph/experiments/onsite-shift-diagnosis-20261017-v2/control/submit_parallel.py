"""Submit fine-grained CPU arrays behind the unchanged pilot/equivalence gate."""
import sys
import json
import math
import time
import shlex
import subprocess
from pathlib import Path

R = Path('/share/lws/projects/xdeeph')
E = R/'experiments/onsite-shift-diagnosis-20261017-v2'
C = E/'control'
V = R/'experiments/onsite-shift-correction-20261017-v1'
PY = '/share/lws/environments/deeph/bin/python'


def load(p):
    return json.loads(p.read_text())


def save(p, value):
    p.write_text(json.dumps(value, indent=2, ensure_ascii=False)+'\n')


def submit(name, script, args=(), dep=(), array=None, mem=8000, seconds=7200, afterany=False):
    path = C/(name+'.sbatch')
    path.write_text('#!/bin/bash\nset -euo pipefail\n'
        'export CUDA_VISIBLE_DEVICES="" JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 PYTHONDONTWRITEBYTECODE=1\n'
        'export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1\n'
        'exec '+shlex.join(['srun', '--cpu-bind=cores', PY, '-B', str(C/script), *map(str, args)])+'\n')
    command = ['sbatch', '--parsable', '--job-name='+name, '--cpus-per-task=1',
               '--mem='+str(mem)+'M', '--time='+str(math.ceil(seconds/60)),
               '--exclude=qdd10nb24a01g1', '--kill-on-invalid-dep=yes',
               '--output='+str(E/'logs/%x-%A_%a.out'), '--error='+str(E/'logs/%x-%A_%a.err')]
    if dep:
        command += ['--dependency='+('afterany:' if afterany else 'afterok:')+':'.join(dep)]
    if array:
        command += ['--array='+array]
    job = subprocess.check_output(command+[str(path)], text=True).strip().split(';')[0]
    assert job.isdigit()
    save(C/f'submission-{job}.json', dict(job_id=job, name=name, script=script, args=list(args),
         dependencies=list(dep), dependency_type='afterany' if afterany else 'afterok', array=array,
         cpus=1, memory_MiB=mem, time_seconds=seconds, CPU_binding='cores', GPU_requested=False,
         submitted_unix=time.time()))
    print(name, job, flush=True)
    return job


def gate():
    import hashlib
    models = load(V/'control/models.json')
    for index in [0, 6]:
        root = E/'models'/models[index]['id']/('pilot-tasks' if index == 0 else 'pilot-rank-tasks')/'000'
        r = load(root/'comparison.json')
        assert r['passed'] and r['max_J_difference'] <= 1e-8 and r['max_energy_difference'] <= 1e-8
        assert load(root/'run/receipt.json')['status'] == 'done'
    assert load(E/'parallel-check/completion.json')['done']
    assert load(E/'window-preflight/completion.json')['done']
    for p, expected in load(C/'sha256-parallel-before.json').items():
        assert hashlib.sha256(Path(p).read_bytes()).hexdigest() == expected, p
    save(C/'parallel-gate.json', dict(passed=True, pilot_tolerance=1e-8,
         parallel_equivalence_passed=True, band_window_check_passed=True))
    print('PARALLEL_GATE_PASSED', flush=True)


def launch():
    assert not (C/'parallel-submission.json').exists(), 'Parallel pipeline already submitted'
    assert not (C/'full-submission.json').exists(), 'Old full pipeline must not be launched'
    models = load(V/'control/models.json')
    jobs, records = [], []
    check = submit('osp-equivalence', 'check_parallel.py', mem=4000, seconds=7200)
    gatejob = submit('osp-gate', 'submit_parallel.py', ['gate'],
                     dep=['25116', '25118', '25121', check], mem=1000, seconds=600)
    jobs.extend([check, gatejob])
    aggregates = []
    counts = dict(training_preparation=0, learning_shards=0, learning_merge=0,
                  CrI3_decomposition_structures=0, means=0, evaluation_structures=0,
                  per_model_bootstrap=0)
    for index, m in enumerate(models):
        n = len(load(Path(m['split']))['validate'])
        prep = submit('osp-prep-'+str(index), 'learn_parallel.py', ['prepare', index],
                      dep=[gatejob], mem=4000, seconds=3600)
        nshards = 30 if index < 6 else 18
        fit = submit('osp-fit-'+str(index), 'learn_parallel.py', ['shard', index],
                     dep=[prep], array='0-'+str(nshards-1), mem=2048 if index < 6 else 8000, seconds=14400)
        merge = submit('osp-merge-'+str(index), 'learn_parallel.py', ['merge', index],
                       dep=[fit], mem=4000, seconds=3600)
        decomposition, means = None, None
        if index >= 6:
            # Oracle diagnosis does not depend on the learned correction.
            decomposition = submit('osp-oracle-'+str(index), 'diagnosis_parallel.py',
                        ['decomposition', index], dep=[gatejob], array='0-'+str(n-1), mem=10000, seconds=10800)
            means = submit('osp-means-'+str(index), 'diagnosis_parallel.py', ['means', index],
                           dep=[merge, decomposition], mem=4000, seconds=3600)
            jobs.extend([decomposition, means])
            counts['CrI3_decomposition_structures'] += n
            counts['means'] += 1
        evaluate = submit('osp-eval-'+str(index), 'diagnosis_parallel.py', ['evaluate', index],
                          dep=[means or merge], array='0-'+str(n-1), mem=8000, seconds=7200)
        aggregate = submit('osp-bootstrap-'+str(index), 'finish_parallel.py', ['model', index],
                           dep=[evaluate], mem=8000, seconds=7200)
        jobs.extend([prep, fit, merge, evaluate, aggregate])
        aggregates.append(aggregate)
        records.append(dict(model=m['id'], preparation=prep, learning_array=fit,
                            learning_shards=nshards, learning_merge=merge,
                            oracle_array=decomposition, means=means,
                            evaluation_array=evaluate, evaluation_structures=n,
                            bootstrap=aggregate))
        counts['training_preparation'] += 1
        counts['learning_shards'] += nshards
        counts['learning_merge'] += 1
        counts['evaluation_structures'] += n
        counts['per_model_bootstrap'] += 1
    final = submit('osp-final', 'finish_parallel.py', ['assemble'], dep=aggregates+['25119'],
                   afterany=True, mem=4000, seconds=7200)
    value = dict(models=records, jobs=jobs, final_job=final, equivalence_job=check,
                 gate_job=gatejob, task_counts=counts, CPU_only=True, CPUs_per_task=1,
                 unlimited_array_concurrency=True, user_requested_parallel=True)
    save(C/'parallel-submission.json', value)
    save(E/'completion.json', dict(done=False, status='parallel_submitted_waiting_for_gate',
         **value, replaced_pending_release='25120'))
    print('PARALLEL_SUBMITTED', json.dumps(counts), 'FINAL', final, flush=True)


if __name__ == '__main__':
    {'launch': launch, 'gate': gate}[sys.argv[1]]()
