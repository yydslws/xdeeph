#!/usr/bin/env python3
"""Run the five additional, isolated trajectories and reuse the existing G160 run."""
import argparse
import csv
import fcntl
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import time
import tomllib
from statistics import mean

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'code'))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common.paths import file_sha256, input_path
from evaluation.smoothness import infer, score
import cri3_g160_trajectory as existing

BATCH = ROOT / 'results/summaries/basis-size-comparison/training-trajectories'
PLAN = BATCH / 'plan.json'
PYTHON = Path('/share/lws/environments/deeph-xlafix/bin/python')
DEEPh = PYTHON.parent / 'deeph'
SCRIPT = Path(__file__).resolve()


def read_csv(path):
    with Path(path).open(newline='') as handle:
        return list(csv.DictReader(handle))


def write_json(path, value):
    score.atomic_json(Path(path), value)


def entry_for(key):
    return next(e for e in json.loads(PLAN.read_text())['entries'] if e['key'] == key)


def check_protected():
    expected = json.loads((BATCH / 'protected-hashes.json').read_text())
    assert all(file_sha256(Path(p)) == h for p, h in expected.items()), 'Persistent source data changed'


def configuration_check(entry):
    base = tomllib.loads(Path(entry['source_config']).read_text())
    value = tomllib.loads((Path(entry['run_dir']) / 'config.toml').read_text())
    graph = Path(value['data']['inputs_dir']) / 'graph'
    assert graph.resolve() == (Path(base['data']['inputs_dir']) / 'graph').resolve()
    value['data']['inputs_dir'] = base['data']['inputs_dir']
    value['data']['outputs_dir'] = base['data']['outputs_dir']
    value['process']['train']['checkpoint'] = base['process']['train']['checkpoint']
    assert value == base, 'Training configuration drift'


def prepare_manifest(entry, destination):
    source = Path(entry['source_result_dir'])
    manifest = json.loads((source / 'manifest.json').read_text())
    assert manifest['metric_version'] == 'se-taylor-v1'
    assert manifest['metric']['epsilon'] == 1e-12 and len(manifest['structures']) == 4
    binding_source = Path(entry['input_binding_dir'])
    reference = json.loads((binding_source / 'manifest.json').read_text())
    for key in ('metric_version', 'graph_type', 'sigma_m', 'step_multipliers', 'absolute_steps',
                'radial_step_multipliers', 'tangent_angles_deg', 'zero_replicates'):
        assert manifest.get(key) == reference.get(key), key
    assert manifest['structures'] == reference['structures']
    assert manifest['metric'] == reference['metric']
    for profile in ('zero', 'perturbations'):
        assert manifest['profiles'][profile]['records'] == reference['profiles'][profile]['records']
    bindings = json.loads((binding_source / 'canonical-metadata.json').read_text())['input_bindings']
    hashes = {}
    for profile in ('zero', 'perturbations'):
        graph = input_path(bindings[profile]['path'])
        assert file_sha256(graph) == bindings[profile]['sha256']
        manifest['profiles'][profile]['graph_path'] = str(graph)
        manifest['profiles'][profile]['input_dir'] = str(graph.parent.parent)
        infer.preflight_profile(manifest, entry['material'], profile)
        hashes[profile] = bindings[profile]['sha256']
    if destination:
        write_json(destination / 'manifest.json', manifest)
        write_json(destination / 'input-provenance.json', hashes)
    return manifest


def install_checkpoint_schedule(epochs):
    """Change only latest-checkpoint retention, inside this training process."""
    import orbax.checkpoint as ocp
    epochs = frozenset(epochs)
    original_should_save = ocp.CheckpointManager.should_save
    original_save = ocp.CheckpointManager.save

    def should_save(manager, step):
        if Path(str(manager.directory)).name == 'latest.pytree':
            return int(step) in epochs
        return original_should_save(manager, step)

    def save(manager, step, *args, **kwargs):
        if Path(str(manager.directory)).name == 'latest.pytree' and int(step) not in epochs:
            return False
        return original_save(manager, step, *args, **kwargs)

    ocp.CheckpointManager.should_save = should_save
    ocp.CheckpointManager.save = save


def train_child(entry):
    install_checkpoint_schedule(entry['checkpoint_epochs'])
    from deepx.XmSSfprlrWqK7XV6l.XCgjFctOaCaTS1PCb import cli
    epochs = entry['checkpoint_epochs']
    print('Trajectory latest-checkpoint epochs:', sorted(epochs), flush=True)
    sys.argv = [str(DEEPh), 'train', str(Path(entry['run_dir']) / 'config.toml')]
    cli()


def train_supervisor(entry):
    check_protected()
    configuration_check(entry)
    out = Path(entry['output_dir'])
    out.mkdir(parents=True, exist_ok=True)
    with (out / 'train.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        assert not list((Path(entry['run_dir']) / 'outputs').glob('*/dataset_split.json')), 'Run is not fresh'
        proc = subprocess.Popen([str(PYTHON), str(SCRIPT), 'train-child', entry['key']])
        split_verified = False
        try:
            while proc.poll() is None:
                splits = list((Path(entry['run_dir']) / 'outputs').glob('*/dataset_split.json'))
                if splits and not split_verified:
                    assert len(splits) == 1
                    actual = file_sha256(splits[0])
                    assert actual == entry['source_split_sha256'], 'Dataset split differs from formal run'
                    write_json(out / 'split-verification.json', {'path': str(splits[0]), 'sha256': actual,
                               'source': entry['source_split'], 'matches': True})
                    split_verified = True
                time.sleep(2)
            assert proc.returncode == 0, f'Training failed with exit code {proc.returncode}'
            assert split_verified, 'Training ended without a verified dataset split'
            check_protected()
            write_json(out / 'training-status.json', {'status': 'complete'})
        except BaseException as error:
            if proc.poll() is None:
                proc.terminate()
                proc.wait(timeout=60)
            write_json(out / 'training-status.json', {'status': 'failed', 'error': str(error)})
            raise


def inventory(entry):
    executions = [p.parent for p in (Path(entry['run_dir']) / 'outputs').glob('*/dataset_split.json')]
    assert len(executions) == 1, f'Expected one training execution: {executions}'
    execution = executions[0]
    assert file_sha256(execution / 'dataset_split.json') == entry['source_split_sha256']
    log = (execution / 'deepx.log').read_text()
    assert re.search(r'\[test\] Use-Best-Epoch', log), 'Training not complete'
    history = {int(e): float(v) for e, v in re.findall(r'Epoch\s+(\d+).*?Val-Loss\s+([0-9.eE+-]+)', log)}
    assert max(history) == entry['checkpoint_epochs'][-1], 'Final epoch differs; no automatic retraining'
    model = execution / 'model'
    runtime_model = infer.compatible_model(entry['material'], entry['trajectory_id'], model)
    points = []
    for epoch in entry['checkpoint_epochs']:
        assert existing.checkpoint_ready(model, 'latest', epoch), f'Missing paired checkpoint {epoch}'
        state = model / 'states/latest.pytree' / f'epoch_{epoch}/default'
        result = subprocess.run([str(PYTHON), str(SCRIPT), 'step', str(state)],
                                env={**os.environ, 'JAX_PLATFORMS': 'cpu'},
                                capture_output=True, text=True, check=True)
        counter = json.loads(result.stdout.strip().splitlines()[-1])
        assert counter['step'] == epoch * entry['steps_per_epoch']
        points.append({'epoch': epoch, 'mode': 'latest', **counter, 'validation_mae': history[epoch],
                       'execution': str(execution), 'model_path': str(model),
                       'inference_model_path': str(runtime_model)})
    assert len(points) == 5
    write_json(Path(entry['output_dir']) / 'checkpoint-inventory.json', {'selected': points,
               'final_logged_epoch': max(history), 'last_selected_is_final': True})
    return points


def inference_config(entry, root, manifest, point, sid, profile, model_id):
    import tomli_w
    directory = root / 'jobs' / model_id / profile / f'structure-{sid}'
    source = Path(manifest['profiles'][profile]['graph_path'])
    graph = directory / 'inputs/graph' / source.name
    selected = infer.structure_records(manifest, profile, sid)
    if not graph.exists():
        infer.slice_graph_cache(source, graph, [i for i, _ in selected], [r['state_id'] for _, r in selected])
    infer.preflight_profile(infer.structure_manifest(manifest, profile, sid, graph), entry['material'], profile)
    output = root / 'jobs' / model_id / profile / 'outputs'
    output.mkdir(parents=True, exist_ok=True)
    config = tomllib.loads(infer.config_text(entry['material'], entry['source_run_id'], profile, output,
                         Path(point['inference_model_path']), inputs_dir=graph.parent.parent,
                         dataset=manifest['profiles'][profile]['dataset_name']))
    config['model']['load_model_type'] = point['mode']
    config['model']['load_model_epoch'] = point['epoch']
    path = directory / 'config.toml'
    path.write_text(tomli_w.dumps(config))
    return path


def evaluate(entry, point):
    model_id = f"{entry['trajectory_id']}-epoch-{point['epoch']}"
    root = Path(entry['output_dir']) / 'checkpoints' / model_id
    payload = [p for kind in ('params', 'states')
               for p in (Path(point['model_path']) / kind / f"{point['mode']}.pytree" /
                         f"epoch_{point['epoch']}").rglob('*') if p.is_file()]
    hashes = {str(p): file_sha256(p) for p in payload}
    assert hashes
    manifest = prepare_manifest(entry, root)
    os.environ['SMOOTHNESS_EVALUATION_ROOT'] = str(root)
    os.environ['SMOOTHNESS_SKIP_ACCURACY_GATE'] = '1'
    original_metadata = score.run_metadata
    score.run_metadata = lambda material, run_id: {
        'run_id': model_id, 'basis_type': entry['basis_type'], 'basis_num': str(entry['configured_basis_num']),
        'budget': '202000', 'val_mae': str(point['validation_mae']), 'runtime_id': 'deeph-xlafix',
        'num_blocks': str(entry['num_blocks'])}
    try:
        state = score.load_streaming_state(root, model_id, manifest)
        for structure in manifest['structures']:
            sid = str(structure['structure_id'])
            if sid in state['processed_structures']:
                continue
            paths = {}
            for profile in ('zero', 'perturbations'):
                path = inference_config(entry, root, manifest, point, sid, profile, model_id)
                paths[profile] = path
                expected = {r['state_id'] for _, r in infer.structure_records(manifest, profile, sid)}
                found = set(score.prediction_index(root, model_id, profile)) & expected
                if found != expected:
                    subprocess.run([str(DEEPh), 'infer', '--dry-run', str(path)], check=True)
                    with (path.parent / 'inference.log').open('a') as log:
                        subprocess.run([str(DEEPh), 'infer', str(path)], check=True, stdout=log, stderr=subprocess.STDOUT)
                if profile == 'zero':
                    score.evaluate_zero_structure(root, manifest, model_id, sid)
            score.accumulate_structure(root, manifest, model_id, sid)
            for profile, path in paths.items():
                ids = [r['state_id'] for _, r in infer.structure_records(manifest, profile, sid)]
                score.cleanup_structure_outputs(root, model_id, profile, ids)
                infer.cleanup_structure_cache(path.parent)
            state = score.load_streaming_state(root, model_id, manifest)
        score.finalize_streaming(entry['material'], model_id)
    finally:
        score.run_metadata = original_metadata
    rows = [r for r in read_csv(root / 'metrics-detail.csv') if r['partition'] == 'full_canonical'
            and r['direction'] in ('tangent_1', 'tangent_2')]
    assert len(rows) == 8
    assert {(r['structure_id'], r['direction']) for r in rows} == {
        (str(s['structure_id']), d) for s in manifest['structures'] for d in ('tangent_1', 'tangent_2')}
    details = []
    for row in rows:
        values = dict(zip(('R', 'S', 'DTR', 'zero_repeat'),
                         (float(row[k]) for k in ('residual_norm', 'response_norm', 'se', 'zero_noise_norm'))))
        assert all(math.isfinite(v) and v >= 0 for v in values.values())
        assert math.isclose(values['DTR'], values['R'] / (values['S'] + 1e-12), rel_tol=2e-9)
        details.append({'step': point['step'], 'epoch': point['epoch'], 'validation_mae': point['validation_mae'],
                        'structure_id': row['structure_id'], 'direction': row['direction'], **values})
    summary = {'step': point['step'], 'epoch': point['epoch'], 'validation_mae': point['validation_mae'],
               'metric_version': 'se-taylor-v1', 'directions': 8,
               'evaluation_node': os.environ.get('SLURMD_NODENAME', ''),
               **{k: mean(r[k] for r in details) for k in ('DTR', 'R', 'S', 'zero_repeat')}}
    assert math.isclose(summary['DTR'], float(read_csv(root / 'results.csv')[0]['se_tangent']), rel_tol=2e-9)
    assert hashes == {str(p): file_sha256(p) for p in payload}
    write_json(root / 'checkpoint.json', {**point, 'summary': summary})
    write_json(root / 'checkpoint-hashes.json', hashes)
    score.atomic_csv(root / 'trajectory-details.csv', list(details[0]), details)
    return summary, details


def worker(entry, index):
    out = Path(entry['output_dir'])
    point = json.loads((out / 'checkpoint-inventory.json').read_text())['selected'][index]
    root = out / 'checkpoints' / f"{entry['trajectory_id']}-epoch-{point['epoch']}"
    root.mkdir(parents=True, exist_ok=True)
    with (root / 'worker.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            check_protected()
            write_json(root / 'worker-status.json', {'status': 'running'})
            evaluate(entry, point)
            check_protected()
            write_json(root / 'worker-status.json', {'status': 'complete'})
        except BaseException as error:
            write_json(root / 'worker-status.json', {'status': 'failed', 'error': str(error)})
            raise


def summarize(entry, summaries, details):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    out = Path(entry['output_dir'])
    summaries.sort(key=lambda r: r['step'])
    assert len(summaries) == 5 and len(details) == 40
    score.atomic_csv(out / 'checkpoint-summary.csv', list(summaries[0]), summaries)
    score.atomic_csv(out / 'structure-direction-details.csv', list(details[0]), details)
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.5), constrained_layout=True)
    steps = [r['step'] for r in summaries]
    axes[0].plot(steps, [r['validation_mae'] for r in summaries], 'o-')
    axes[0].set_ylabel('Validation MAE')
    for key in ('DTR', 'R'):
        axes[1].plot(steps, [r[key] / summaries[0][key] for r in summaries], 'o-', label=key)
    axes[1].set_ylabel('Relative to first checkpoint')
    axes[1].legend()
    for ax in axes:
        ax.set_xlabel('Training step (optimizer count)')
        ax.grid(alpha=.2)
    fig.suptitle(f"{entry['material']} {entry['basis_type']} {entry['absolute_basis_num']}: one training run")
    for extension in ('png', 'pdf'):
        fig.savefig(out / f'trajectory.{extension}', dpi=180)
    plt.close(fig)
    intervals = [{'from_step': a['step'], 'to_step': b['step'],
                  'MAE_decreases': b['validation_mae'] < a['validation_mae'],
                  'R_increases': b['R'] > a['R'], 'DTR_increases': b['DTR'] > a['DTR']}
                 for a, b in zip(summaries, summaries[1:])]
    write_json(out / 'sampled-intervals.json', intervals)
    lines = [f"# {entry['key']} training trajectory", '',
             'Five checkpoints from one run; unchanged se-taylor-v1 and eight-point arithmetic mean. '
             'MAE is the validation loss at that exact checkpoint. Raw values are retained in CSV. '
             'The horizontal axis uses actual optimizer counters; the unchanged stopping rule may end before 202000.', '',
             '| Step | MAE | DTR | R | S | Zero-repeat |', '|---:|---:|---:|---:|---:|---:|']
    for r in summaries:
        lines.append('| ' + str(r['step']) + ' | ' + ' | '.join(f"{r[k]:.8e}" for k in
                     ('validation_mae', 'DTR', 'R', 'S', 'zero_repeat')) + ' |')
    n = sum(r['MAE_decreases'] and r['DTR_increases'] for r in intervals)
    lines += ['', f'MAE decreases while DTR increases in {n}/4 sampled intervals. '
              'This describes the sampled points only; no extra mechanism or physical nonlinearity claim is made.']
    (out / 'results.md').write_text('\n'.join(lines) + '\n')


def controller(entry):
    out = Path(entry['output_dir'])
    with (out / 'controller.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        check_protected()
        points = inventory(entry)
        job_path = out / 'evaluation-submission.json'
        if not job_path.exists():
            script = Path(entry['run_dir']) / 'evaluate-point.sh'
            subprocess.run(['sbatch', '--test-only', '--array=0-4', str(script)], check=True)
            result = subprocess.run(['sbatch', '--parsable', '--array=0-4', str(script)],
                                    capture_output=True, text=True, check=True)
            job = result.stdout.strip().split(';')[0]
            assert job.isdigit()
            write_json(job_path, {'array_job_id': job, 'checkpoints': 5})
        job = json.loads(job_path.read_text())['array_job_id']
        while True:
            roots = [out / 'checkpoints' / f"{entry['trajectory_id']}-epoch-{p['epoch']}" for p in points]
            statuses = [json.loads((r / 'worker-status.json').read_text()) if (r / 'worker-status.json').exists()
                        else {} for r in roots]
            assert all(s.get('status') != 'failed' for s in statuses), statuses
            write_json(out / 'status.json', {'status': 'evaluating', 'completed_checkpoints':
                       sum(s.get('status') == 'complete' for s in statuses), 'array_job_id': job})
            if all(s.get('status') == 'complete' for s in statuses):
                summaries = [json.loads((r / 'checkpoint.json').read_text())['summary'] for r in roots]
                details = [row for r in roots for row in read_csv(r / 'trajectory-details.csv')]
                for row in details:
                    for key in ('step', 'epoch'):
                        row[key] = int(row[key])
                    for key in ('validation_mae', 'DTR', 'R', 'S', 'zero_repeat'):
                        row[key] = float(row[key])
                summarize(entry, summaries, details)
                check_protected()
                write_json(out / 'status.json', {'status': 'complete', 'checkpoints': 5, 'array_job_id': job})
                return
            # Recovery arrays supplement the original jobs; retain their submission history.
            recovery = out / 'evaluation-recovery.json'
            extra = json.loads(recovery.read_text()).get('array_job_ids', []) if recovery.exists() else []
            live_jobs = ','.join([job, *extra])
            result = subprocess.run(['squeue', '-h', '-j', live_jobs, '-o', '%T'], capture_output=True, text=True, check=True)
            if not result.stdout.strip():
                raise RuntimeError('Evaluation array ended without five complete checkpoint results')
            time.sleep(45)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('command', choices=('preflight', 'train', 'train-child', 'controller', 'point', 'step', 'collect'))
    parser.add_argument('key', nargs='?')
    parser.add_argument('index', nargs='?', type=int)
    args = parser.parse_args()
    if args.command == 'step':
        print(json.dumps(existing.checkpoint_step(Path(args.key))))
        return
    if args.command == 'collect':
        collect()
        return
    entry = entry_for(args.key)
    if args.command == 'preflight':
        check_protected()
        configuration_check(entry)
        prepare_manifest(entry, Path(entry['output_dir']) / 'preflight')
        print('Preflight passed:', entry['key'])
    elif args.command == 'train':
        train_supervisor(entry)
    elif args.command == 'train-child':
        train_child(entry)
    elif args.command == 'controller':
        try:
            controller(entry)
        except BaseException as error:
            write_json(Path(entry['output_dir']) / 'status.json', {'status': 'failed', 'error': str(error)})
            raise
    elif args.command == 'point':
        worker(entry, args.index)


def collect():
    """Wait for all six existing controllers, then copy only their small summaries."""
    plan = json.loads(PLAN.read_text())
    while True:
        ready = []
        for e in plan['entries']:
            out = Path(e['output_dir'])
            status = json.loads((out / 'status.json').read_text()) if (out / 'status.json').exists() else {}
            assert status.get('status') != 'failed', (e['key'], status)
            ready.append(status.get('status') == 'complete')
            if (out / 'training-status.json').exists():
                train_status = json.loads((out / 'training-status.json').read_text())
                assert train_status.get('status') != 'failed', (e['key'], train_status)
            for p in out.glob('checkpoints/*/worker-status.json'):
                s = json.loads(p.read_text())
                assert s.get('status') != 'failed', (e['key'], s)
        write_json(BATCH / 'status.json', {'status': 'running', 'complete_trajectories': sum(ready),
                   'trajectories': {e['key']: r for e, r in zip(plan['entries'], ready)}})
        if all(ready):
            break
        time.sleep(45)
    summaries, details = [], []
    for e in plan['entries']:
        out = Path(e['output_dir'])
        rows = read_csv(out / 'checkpoint-summary.csv')
        expanded = read_csv(out / 'structure-direction-details.csv')
        assert len(rows) == 5 and len(expanded) == 40
        columns = ('step', 'epoch', 'validation_mae', 'DTR', 'R', 'S', 'zero_repeat')
        summaries.extend({'configuration': e['key'], **{k: r[k] for k in columns}} for r in rows)
        details.extend({'configuration': e['key'], **{k: r[k] for k in columns},
                        'structure_id': r['structure_id'], 'direction': r['direction']} for r in expanded)
    score.atomic_csv(BATCH / 'checkpoint-summary.csv', list(summaries[0]), summaries)
    score.atomic_csv(BATCH / 'structure-direction-details.csv', list(details[0]), details)
    check_protected()
    write_json(BATCH / 'status.json', {'status': 'complete', 'trajectories': 6, 'checkpoints': 30, 'directions': 240})


if __name__ == '__main__':
    main()
