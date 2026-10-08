#!/usr/bin/env python3
"""CPU S3a preparation and gated S3b inference; never freezes parameters."""
from __future__ import annotations
import argparse
import csv
import fcntl
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import zipfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from common.paths import checkpoint_binding, file_sha256
from evaluation.directional_benchmark_inputs import choose_sources, read_npy
from evaluation.directional_benchmark_score import graph_geometry
from evaluation.smoothness.infer import compatible_model, config_text
from evaluation.spectral import partition_masks, replicate_spectra
from evaluation.spectral.inputs import write_great_circle
# Reuse read/plot/batch helpers only. Never call any S2 writer or submitter.
from evaluation.spectral_s2 import (
    PARTITIONS, TARGETS as S2_TARGETS, PYTHON, RUNTIME_PYTHON, DEEPh,
    INFER_WRAPPER, batch_script, submit_script, output_index, load_prediction,
    plot_noise, save_json, write_csv,
)

ROOT = Path('/share/lws/projects/xdeeph')
SCRIPT = Path(__file__).resolve()
CONTROL = ROOT / 'control/spec-rough-v1-s3'
METHOD = 'spec-rough-v1-s3'
MODELS = (
    ('CrI3', 'capacity-scan-gaussian-n160-long', ('20_7', '32_6'), '20_7'),
    ('CrI3', 'capacity-scan-bessel-n12-long', ('20_7', '32_6'), None),
    ('NiBr2', 'capacity-scan-gaussian-n96-long', ('256', '181'), '256'),
    ('NiBr2', 'capacity-scan-gaussian-n160-long', ('256', '181'), '256'),
    ('NiBr2', 'retrain-20261002-basis-gaussian-default128-long', ('256', '181'), None),
)


def curve_plan():
    return [{'material': mat, 'model_id': run, 'structure_id': sid,
             'circle': circle, 'reuse_s2': circle == 1 and sid == reuse}
            for mat, run, structures, reuse in MODELS
            for sid in structures for circle in (1, 2)]


def curve_root(c):
    return ROOT / 'results' / c['material'] / METHOD / c['model_id'] / c['structure_id'] / f'circle{c["circle"]}'


def s2_root(material, run):
    return ROOT / 'results' / material / 'spec-rough-v1-s2' / run


def safe_text(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and path.read_text() != content:
        raise ValueError(f'Refusing to alter prepared file: {path}')
    if not path.exists():
        path.write_text(content)


def prepare():
    CONTROL.mkdir(parents=True, exist_ok=True)
    shared = {}
    for c in curve_plan():
        if c['reuse_s2']:
            continue
        key = (c['material'], c['structure_id'], c['circle'])
        if key in shared:
            continue
        mat, sid, circle = key
        graph_type = 'HwithM' if mat == 'CrI3' else 'HSwithM'
        source = ROOT / 'experiments/v3-gated-evaluation-20261001' / mat / 'inputs-formal-preserved/zero' / f'{mat}-magnetic-smoothness-zero.infer-{graph_type}.memory.npz'
        dataset = f'{mat}-spectral-s3-{sid}-circle{circle}'
        directory = ROOT / 'results' / mat / METHOD / 'inputs' / sid / f'circle{circle}'
        manifest_path = directory / 'manifest.json'
        if manifest_path.exists():
            m = json.loads(manifest_path.read_text())
            if file_sha256(m['graph']) != m['graph_sha256'] or file_sha256(source) != m['source_sha256']:
                raise ValueError('Prepared input/source changed')
        else:
            with zipfile.ZipFile(source) as z:
                _, source_index, target = choose_sources(z, [sid])[0]
            graph = directory / 'graph' / f'{dataset}.infer-{graph_type}.memory.npz'
            geometry = write_great_circle(source, graph, source_index, target, circle=circle)
            historical = ROOT / 'results' / mat / 'directional-metric-benchmark-capacity-scan-20260930/capacity-scan/benchmark_manifest.json'
            old = next(r for r in json.loads(historical.read_text())['structures'] if r['structure_id'] == sid)
            if old['target_index'] != target or not np.allclose(old['radial'], geometry['radial'], atol=1e-12, rtol=0) or not np.allclose(old['tangent_1'], geometry['tangent_1'], atol=1e-12, rtol=0):
                raise ValueError('Historical first-circle convention differs')
            m = {**geometry, 'material': mat, 'structure_id': sid,
                 'graph': str(graph), 'graph_sha256': file_sha256(graph),
                 'source_cache': str(source), 'source_sha256': file_sha256(source),
                 'dataset_name': dataset, 'graph_type': graph_type}
            save_json(manifest_path, m)
        shared[key] = m
    prepared = []
    bindings = {}
    for c in curve_plan():
        out = curve_root(c)
        if c['reuse_s2']:
            prepared.append({**c, 's2_source': str(s2_root(c['material'], c['model_id']))})
            continue
        mat, run = c['material'], c['model_id']
        if (mat, run) not in bindings:
            binding = checkpoint_binding(mat, run)
            if binding['stage'] != 'long' or binding['budget'] != 202000:
                raise ValueError('Wrong model stage/budget')
            model = Path(binding['model_path'])
            for kind in ('params', 'states'):
                if not (model / kind / 'best.pytree' / f'epoch_{binding["checkpoint_epoch"]}').is_dir():
                    raise ValueError('Missing matching checkpoint')
            runtime = model if mat != 'NiBr2' else ROOT / 'tmp/runtime-models' / mat / f'{run}-model'
            bindings[(mat, run)] = {**binding, 'runtime_model_path': str(runtime)}
        b = bindings[(mat, run)]
        m = shared[(mat, c['structure_id'], c['circle'])]
        entry = {**c, **m, 'model_id': run, 'checkpoint': b,
                 'replicates': ['a', 'b'], 'same_input_bytes': True,
                 'independent_processes': True, 'K': None, 'plateau_band': None}
        path = out / 'manifest.json'
        if path.exists() and json.loads(path.read_text()) != entry:
            raise ValueError('Prepared manifest differs')
        if not path.exists():
            save_json(path, entry)
        for rep in ('a', 'b'):
            job = out / 'jobs' / rep
            inputs = job / 'inputs'
            inputs.mkdir(parents=True, exist_ok=True)
            link = inputs / 'graph'
            if not link.exists():
                link.symlink_to(Path(m['graph']).parent, target_is_directory=True)
            if link.resolve() != Path(m['graph']).parent:
                raise ValueError('Unexpected input symlink')
            config = job / 'config.toml'
            safe_text(config, config_text(mat, run, 'spectral_s3_' + rep, job / 'outputs',
                      Path(b['runtime_model_path']), inputs_dir=inputs, dataset=m['dataset_name']))
            command = shlex.join([RUNTIME_PYTHON, str(INFER_WRAPPER), 'infer', str(config)])
            label = 'B12' if 'bessel' in run else ('G128' if 'default128' in run else ('G96' if 'n96-' in run else 'G160'))
            safe_text(job / 'submit.sh', batch_script(job, f'spec-s3-{mat}-{label}-{c["structure_id"]}-c{c["circle"]}-{rep}',
                      command, cache=ROOT / 'results' / mat / METHOD / run / 'jax-cache'))
            subprocess.run(['bash', '-n', str(job / 'submit.sh')], check=True)
        prepared.append({**c, 'manifest': str(path), 'graph_sha256': m['graph_sha256']})
    summary = {'status': 'prepared', 'curves': prepared, 'new_curves': 17, 'reused_s2_curves': 3,
               'independent_gpu_jobs': 34, 'new_states': 2482, 'shared_input_graphs': len(shared),
               'S3c_enabled': False, 'candidate_workflow_executed': False, 'K': None, 'plateau_band': None}
    save_json(CONTROL / 'preparation.json', summary)
    return summary


def job_succeeded(job_id):
    # The scheduler's live record is authoritative and does not require the
    # accounting database (which can be unavailable on this cluster).
    live = subprocess.run(['scontrol', 'show', 'job', str(job_id), '-o'],
                          capture_output=True, text=True)
    if live.returncode == 0:
        fields = dict(item.split('=', 1) for item in live.stdout.split() if '=' in item)
        return fields.get('JobId') == str(job_id) and fields.get('JobState') == 'COMPLETED' and fields.get('ExitCode') == '0:0'
    result = subprocess.run(['sacct', '-X', '-n', '-P', '-j', str(job_id), '--format=JobIDRaw,State,ExitCode'],
                            capture_output=True, text=True)
    if result.returncode:
        raise RuntimeError('Cannot verify completed S2 pilot job with scontrol or sacct')
    rows = [r.split('|') for r in result.stdout.splitlines() if r.strip()]
    return any(r[0] == str(job_id) and r[1] == 'COMPLETED' and r[2] == '0:0' for r in rows)


def gate_s2():
    """Read-only gate. Pilot analyzer must exit successfully after S2 advance."""
    material, run, _ = S2_TARGETS[0]
    pilot = s2_root(material, run)
    gate = json.loads((pilot / 'analysis.json').read_text())
    if gate.get('status') != 'done' or gate.get('raw_prediction_count') != 220 or gate.get('full_replicates') != 3 or not gate.get('pseudo_inference') or set(gate.get('partitions', {})) != set(PARTITIONS):
        raise RuntimeError('S2 pilot incomplete')
    receipt = json.loads((pilot / 'submission.json').read_text())
    if not job_succeeded(receipt['analysis_job_id']):
        raise RuntimeError('S2 pilot analyzer/continuation has not completed successfully')
    deps = []
    for mat, model, _ in S2_TARGETS:
        source = s2_root(mat, model)
        r = json.loads((source / 'submission.json').read_text())
        if set(r['jobs']) != {'a', 'b', 'c', 'pseudo'} or not r.get('analysis_job_id'):
            raise RuntimeError('S2 remaining submission receipt incomplete')
        deps.append(str(r['analysis_job_id']))
    # Verify pilot raw files and spectra genuinely exist, not just a done flag.
    for rep in ('a', 'b', 'c', 'pseudo'):
        m = json.loads((pilot / 'manifest.json').read_text())
        expected = [r['state_id'] for r in m['records']] if rep != 'pseudo' else [m['pseudo_state_id']]
        output_index(pilot / 'jobs' / rep, expected)
    with (pilot / 'spectra.csv').open() as h:
        rows = list(csv.DictReader(h))
    if len(rows) != 148 or {(r['partition'], int(r['abs_k'])) for r in rows} != {(p, k) for p in PARTITIONS for k in range(37)}:
        raise RuntimeError('Pilot spectra incomplete')
    for row in rows:
        if any(not np.isfinite(float(row[x])) or float(row[x]) < 0 for x in ('P_ab', 'N_ab', 'N_ac', 'N_bc')):
            raise RuntimeError('Pilot spectrum invalid')
    for part in PARTITIONS:
        for suffix in ('.png', '.svg'):
            if not (pilot / 'figures' / (part + suffix)).is_file():
                raise RuntimeError('Pilot plots missing')
    return deps


def submit():
    CONTROL.mkdir(parents=True, exist_ok=True)
    with (CONTROL / '.submit.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        deps = gate_s2()  # before any GPU submission, even on restart
        state_path = CONTROL / 'submission.json'
        receipt = json.loads(state_path.read_text()) if state_path.exists() else {'jobs': {}, 's2_analysis_dependencies': deps}
        previous = None
        for c in curve_plan():
            if c['reuse_s2']:
                continue
            out = curve_root(c)
            m = json.loads((out / 'manifest.json').read_text())
            if file_sha256(m['graph']) != m['graph_sha256']:
                raise ValueError('Prepared S3 graph changed')
            actual = checkpoint_binding(c['material'], c['model_id'])
            if any(actual[k] != m['checkpoint'][k] for k in ('model_path', 'checkpoint_epoch', 'checkpoint_sha256')):
                raise ValueError('Checkpoint binding changed')
            runtime = compatible_model(c['material'], c['model_id'], Path(actual['model_path']))
            if str(runtime) != m['checkpoint']['runtime_model_path']:
                raise ValueError('Runtime model path differs')
            for rep in ('a', 'b'):
                key = '/'.join([c['material'], c['model_id'], c['structure_id'], str(c['circle']), rep])
                if key in receipt['jobs']:
                    previous = receipt['jobs'][key]['job_id']
                    continue
                job = out / 'jobs' / rep
                environment = {**os.environ, 'JAX_PLATFORMS': 'cpu', 'JAX_PLATFORM_NAME': 'cpu'}
                preflight = subprocess.run([DEEPh, 'infer', '--dry-run', str(job / 'config.toml')],
                                          capture_output=True, text=True, env=environment)
                (job / 'preflight.log').write_text(preflight.stdout + preflight.stderr)
                if preflight.returncode:
                    raise RuntimeError(f'Preflight failed: {job}')
                dependency = 'afterok:' + ':'.join(deps + ([previous] if previous else []))
                job_id = submit_script(job / 'submit.sh', dependency)
                receipt['jobs'][key] = {'job_id': job_id, 'script': str(job / 'submit.sh'),
                                        'dependency': dependency, 'graph_sha256': m['graph_sha256'], 'states': 73}
                previous = job_id
                save_json(state_path, receipt)
        if not receipt.get('analysis_job_id'):
            job = CONTROL / 'analysis-job'
            job.mkdir(exist_ok=True)
            script = job / 'submit.sh'
            script.write_text(batch_script(job, 'spec-s3-analysis', shlex.join([PYTHON, str(SCRIPT), 'analyze']), gpu=False))
            # CPU collection also runs after failed/cancelled jobs so failures
            # become explicit reports, while inference always uses afterok.
            receipt['analysis_job_id'] = submit_script(script, 'afterany:' + ':'.join(deps + [j['job_id'] for j in receipt['jobs'].values()]))
            save_json(state_path, receipt)
        save_json(CONTROL / 'status.json', {'status': 'S3b_submitted', 'new_jobs': len(receipt['jobs']), 'S3c_enabled': False})
        return receipt


def arm():
    """Submit only a CPU controller, after the existing S2 pilot analyzer."""
    path = CONTROL / 'conditional-controller.json'
    if path.exists():
        return json.loads(path.read_text())
    pilot_mat, pilot_run, _ = S2_TARGETS[0]
    receipt = json.loads((s2_root(pilot_mat, pilot_run) / 'submission.json').read_text())
    job = CONTROL / 'conditional-controller'
    job.mkdir(parents=True, exist_ok=True)
    script = job / 'submit.sh'
    script.write_text(batch_script(job, 'spec-s3-gate', shlex.join([PYTHON, str(SCRIPT), 'submit']), gpu=False))
    dep = 'afterok:' + str(receipt['analysis_job_id'])
    controller = {'job_id': submit_script(script, dep), 'dependency': dep, 'gpu_requested': False,
                  'S3b_gpu_submission_requires_complete_pilot': True,
                  'S3b_gpu_jobs_depend_on_all_S2_analysis_jobs': True}
    save_json(path, controller)
    save_json(CONTROL / 'status.json', {'status': 'S3a_complete_S3b_waiting_for_S2_pilot', 'controller': controller})
    return controller


def analyze_new(c):
    out = curve_root(c)
    m = json.loads((out / 'manifest.json').read_text())
    if file_sha256(m['graph']) != m['graph_sha256']:
        raise ValueError('S3 input changed')
    geometry = graph_geometry(Path(m['graph']))
    masks = partition_masks(*geometry[:3], m['target_index'], geometry[3])
    series, provenance = {}, []
    shape_reference = None
    for rep in ('a', 'b'):
        index = output_index(out / 'jobs' / rep, [r['state_id'] for r in m['records']])
        values = {p: [] for p in PARTITIONS}
        for r in m['records']:
            path = index[r['state_id']]
            value, shapes = load_prediction(path, geometry)
            if shape_reference is None:
                shape_reference = shapes
            elif not np.array_equal(shape_reference, shapes):
                raise ValueError('Matrix layout changed across states/replicates')
            for p, mask in masks.items():
                values[p].append(value[mask])
            provenance.append({'replicate': rep, 'angle_deg': r['angle_deg'], 'state_id': r['state_id'],
                               'path': str(path), 'sha256': file_sha256(path)})
        series[rep] = {p: np.stack(v) for p, v in values.items()}
    rows, closures = [], []
    for p in PARTITIONS:
        spectrum = replicate_spectra(series['a'][p], series['b'][p], m['angles_deg'])
        if spectrum['status'] != 'available':
            raise ValueError('Empty S3 partition')
        identity = {k: c[k] for k in ('material', 'model_id', 'structure_id', 'circle')}
        for k in range(37):
            rows.append({**identity, 'partition': p, 'abs_k': k, 'P': float(spectrum['P'][k]),
                         'N': float(spectrum['N'][k]), 'source': str(out / 'manifest.json')})
        closures.append({**identity, 'partition': p, **{k: spectrum[k] for k in
                         ('closure_error_a', 'closure_error_b', 'zero_repeat_difference')}})
        plot_noise(out / 'figures' / p, '/'.join(map(str, identity.values())) + '/' + p,
                   spectrum['P'], {'ab': spectrum['N']})
    write_csv(out / 'spectra.csv', rows)
    write_csv(out / 'closure.csv', closures)
    write_csv(out / 'prediction_provenance.csv', provenance)
    save_json(out / 'analysis.json', {'status': 'done', 'raw_prediction_count': len(provenance),
                                    'figures': 4, 'K': None, 'plateau_band': None})
    return rows, closures


def analyze():
    all_rows, all_closures, sources = [], [], []
    for c in curve_plan():
        if c['reuse_s2']:
            source = s2_root(c['material'], c['model_id'])
            done = json.loads((source / 'analysis.json').read_text())
            if done['status'] != 'done' or done['raw_prediction_count'] != 220:
                raise ValueError('S2 source incomplete')
            original_manifest = json.loads((source / 'manifest.json').read_text())
            binding = checkpoint_binding(c['material'], c['model_id'])
            if original_manifest['structure_id'] != c['structure_id'] or original_manifest['path'] != 'first_great_circle' or original_manifest['checkpoint_sha256'] != binding['checkpoint_sha256']:
                raise ValueError('S2 source structure/path/checkpoint mismatch')
            with (source / 'spectra.csv').open() as h:
                original = list(csv.DictReader(h))
            if any(r['material'] != c['material'] or r['model_id'] != c['model_id'] or r['structure_id'] != c['structure_id'] for r in original):
                raise ValueError('Misaligned reused S2 spectra')
            rows = [{**{k: c[k] for k in ('material', 'model_id', 'structure_id', 'circle')},
                     'partition': r['partition'], 'abs_k': int(r['abs_k']),
                     'P': float(r['P_ab']), 'N': float(r['N_ab']), 'source': str(source / 'spectra.csv')}
                    for r in original]
            with (source / 'closure_comparison.csv').open() as h:
                closures = [{**{k: c[k] for k in ('material', 'model_id', 'structure_id', 'circle')},
                             **{k: r[k] for k in ('partition', 'closure_error_a', 'closure_error_b')},
                             'zero_repeat_difference': r['zero_repeat_difference_ab']} for r in csv.DictReader(h)]
            out = curve_root(c)
            for p in PARTITIONS:
                subset = sorted((r for r in rows if r['partition'] == p), key=lambda r: r['abs_k'])
                plot_noise(out / 'figures' / p, f'{c["material"]}/{c["model_id"]}/{c["structure_id"]}/circle1/{p} (S2 a/b)',
                           np.array([r['P'] for r in subset]), {'ab': np.array([r['N'] for r in subset])})
            sources.append({'path': str(source / 'spectra.csv'), 'sha256': file_sha256(source / 'spectra.csv'), 'reuse_s2': True})
        else:
            rows, closures = analyze_new(c)
            sources.append({'path': str(curve_root(c) / 'spectra.csv'), 'sha256': file_sha256(curve_root(c) / 'spectra.csv'), 'reuse_s2': False})
        all_rows.extend(rows)
        all_closures.extend(closures)
    # Strict coverage validator; computing candidate values remains a separate command.
    from evaluation.spectral_candidates import validate_rows
    validate_rows(all_rows)
    for material in ('CrI3', 'NiBr2'):
        directory = ROOT / 'results' / material / METHOD
        write_csv(directory / 'pilot_spectra.csv', [r for r in all_rows if r['material'] == material])
        write_csv(directory / 'pilot_closure.csv', [r for r in all_closures if r['material'] == material])
    save_json(CONTROL / 'analysis.json', {'status': 'done', 'new_raw_predictions': 2482,
                                        'reused_S2_ab_predictions': 438, 'curves': 20,
                                        'partition_curves': 80, 'sources': sources,
                                        'K': None, 'plateau_band': None, 'candidate_workflow_executed': False})
    save_json(CONTROL / 'status.json', {'status': 'S3b_complete', 'S3c_enabled': False})
    report = ROOT / 'experiments/spectral-smoothness/s3b.md'
    lines = ['# S3b：试点推理完成', '', '| 材料 | 模型数 | 总曲线 | 新推理曲线 | S2 复用曲线 | P/N 分区图 |',
             '| --- | ---: | ---: | ---: | ---: | ---: |',
             '| CrI3 | 2 | 8 | 7 | 1 | 32 |', '| NiBr2 | 3 | 12 | 10 | 2 | 48 |', '',
             'S3b 已完成，保留全部新增原始预测并直接复用 S2 a/b；未运行候选 K 流程、未冻结任何参数，停止于 S3b。', '']
    report.write_text('\n'.join(lines))
    print('\n'.join(lines), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('prepare', 'arm', 'submit', 'analyze'))
    args = parser.parse_args()
    try:
        if args.command == 'prepare':
            print(json.dumps(prepare(), ensure_ascii=False, indent=2))
        elif args.command == 'arm':
            print(json.dumps(arm(), indent=2))
        elif args.command == 'submit':
            print(json.dumps(submit(), indent=2))
        else:
            analyze()
    except Exception as error:
        save_json(CONTROL / 'status.json', {'status': 'blocked' if args.command == 'submit' else 'failed',
                  'command': args.command, 'reason': str(error), 'raw_data_retained': True})
        if args.command in ('submit', 'analyze'):
            report = ROOT / 'experiments/spectral-smoothness/s3b.md'
            reason = str(error).replace('|', '/').replace('\n', ' ')
            report.write_text('# S3b：未完成\n\n| 阶段 | 状态 | 原因 |\n| --- | --- | --- |\n'
                              f'| {args.command} | blocked/failed | {reason} |\n\n'
                              'S3b 未通过完整验收，保留所有原始数据，未冻结参数，未进入 S3c。\n')
        raise


if __name__ == '__main__':
    main()
