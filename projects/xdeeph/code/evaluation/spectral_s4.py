"""S4 preparation, explicit future submission, and CPU-only formal analysis.

prepare writes recipes/configs/scripts only; submit is never called by prepare.
K and plateau bounds have no defaults on submission or analysis interfaces.
"""
from __future__ import annotations
import argparse
import csv
import fcntl
import hashlib
import json
import os
from pathlib import Path
import runpy
import shlex
import socket
import subprocess
import sys
import tomllib
import zipfile

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from common.paths import project_root, checkpoint_binding, file_sha256
from evaluation.directional_benchmark_inputs import read_npy, npy_bytes
from evaluation.directional_benchmark_score import graph_geometry
from evaluation.smoothness.infer import config_text, compatible_model
from evaluation.spectral import aggregate_curves, curve_metrics, partition_masks, replicate_spectra
from evaluation.spectral.inputs import great_circle_moments, write_great_circle
from evaluation.spectral_s2 import batch_script, output_index, load_prediction

ROOT = project_root()
SCRIPT = Path(__file__).resolve()
PYTHON = '/share/lws/environments/deeph/bin/python'
RUNTIME = '/share/lws/environments/deeph-xlafix/bin/python'
FLAGS = '--xla_gpu_enable_command_buffer= --xla_gpu_enable_cublaslt=false'
PARTITIONS = ('full', 'onsite', 'hopping', 'near-target')
STRUCTURES = {'CrI3': ('20_7', '32_6', '74_9', '84_4'), 'NiBr2': ('181', '256', '265', '294')}
BASE_MODELS = ('capacity-scan-gaussian-n96', 'retrain-20261002-basis-gaussian-default128',
               'capacity-scan-gaussian-n160', 'capacity-scan-bessel-n12',
               'capacity-scan-bessel-n16', 'capacity-scan-bessel-n20')
FIELDS = ('protocol_id', 'row_type', 'material', 'model_id', 'stage', 'budget', 'basis_type', 'absolute_basis_num',
          'structure_id', 'path_id', 'partition', 'K', 'plateau_start', 'plateau_end', 'status', 'reason',
          'E', 'E_ci_low', 'E_ci_high', 'rho_candidate', 'rho_candidate_ci_low', 'rho_candidate_ci_high',
          'rho', 'rho_ci_low', 'rho_ci_high', 'rho_status', 'detected', 'gamma', 'gamma_reason',
          'closure_error_a', 'closure_error_b', 'zero_repeat_difference', 'plateau_ratio', 'plateau_flag',
          'low_order_energy_fraction', 'curve_count', 'bootstrap_samples', 'bootstrap_seed',
          'checkpoint_epoch', 'checkpoint_sha256', 'validation_mae', 'dtr', 'validation_reference_sha256')


def safe_text(path, text):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_text() != text:
            raise ValueError(f'Refusing to change retained prepared file: {path}')
    else:
        path.write_text(text)


def save_json(path, value, *, immutable=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n'
    if immutable:
        safe_text(path, text)
    else:
        path.write_text(text)


def csv_write(path, rows, fields=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = fields or list(dict.fromkeys(k for row in rows for k in row))
    with path.open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)


def model_plan():
    return [(mat, base + suffix) for mat in STRUCTURES for suffix in ('', '-long') for base in BASE_MODELS]


def prep_root():
    return ROOT / 'experiments/spectral-smoothness/s4-prepared'


def model_root(material, run):
    return ROOT / 'results' / material / 'spec-rough-v1' / run


def validate_parameters(K, plateau_band):
    curve_metrics(np.ones(37), np.ones(37), K=K, plateau_band=tuple(plateau_band))


def bound_checkpoint(material, run):
    binding = dict(checkpoint_binding(material, run))
    split = Path(binding.get('split_path', str(Path(binding['model_path']).parent / 'dataset_split.json')))
    actual = file_sha256(split)
    if binding.get('split_sha256', actual) != actual:
        raise ValueError('Retained split hash differs from registry')
    binding.update(split_path=str(split), split_sha256=actual)
    return binding


def select_runtime(material, run, binding):
    source = Path(binding['model_path'])
    if material == 'CrI3' or 'vr_focus_size' in tomllib.loads((source / 'train.toml').read_text()).get('model', {}).get('advanced', {}):
        return source
    return ROOT / 'tmp/runtime-models' / material / f'{run}-model'


def verify_checkpoint(binding, runtime_model=None):
    """Compare the exact retained inventory without loading or altering weights."""
    model = Path(binding['model_path'])
    from evaluation.v3_gated_evaluation import checkpoint_digest
    if checkpoint_digest(model, binding['checkpoint_epoch']) != binding['checkpoint_sha256']:
        raise ValueError('Checkpoint content digest differs from retained binding')
    for kind in ('params', 'states'):
        if not (model / kind / 'best.pytree' / f'epoch_{binding["checkpoint_epoch"]}').is_dir():
            raise ValueError('Missing paired checkpoint epoch')
    base = model.parent
    for item in binding.get('full_file_inventory', []):
        if item['path'].startswith(('model/params/', 'model/states/', 'model/variables')):
            if file_sha256(base / item['path']) != item['sha256']:
                raise ValueError('Checkpoint inventory hash mismatch')
            if runtime_model is not None and Path(runtime_model) != model:
                if file_sha256(Path(runtime_model) / item['path'].removeprefix('model/')) != item['sha256']:
                    raise ValueError('Runtime adapter checkpoint mismatch')
    if runtime_model is not None and Path(runtime_model) != model:
        runtime = Path(runtime_model)
        for kind in ('params', 'states'):
            directory = model / kind / 'best.pytree' / f'epoch_{binding["checkpoint_epoch"]}'
            for path in directory.rglob('*'):
                if path.is_file() and file_sha256(path) != file_sha256(runtime / path.relative_to(model)):
                    raise ValueError('Runtime adapter payload differs from retained source')
        expected = tomllib.loads((model / 'train.toml').read_text())
        expected['model']['advanced']['vr_focus_size'] = 256
        if tomllib.loads((runtime / 'train.toml').read_text()) != expected:
            raise ValueError('Runtime adapter configuration differs beyond vr_focus_size')


def prepare():
    out = prep_root()
    if (out / 'preparation.json').exists():
        raise FileExistsError(f'Refusing to overwrite {out}')
    out.mkdir(parents=True, exist_ok=True)
    recipes = {}
    for mat, structures in STRUCTURES.items():
        graph_type = 'HwithM' if mat == 'CrI3' else 'HSwithM'
        source = ROOT / 'experiments/v3-gated-evaluation-20261001' / mat / 'inputs-formal-preserved/zero' / f'{mat}-magnetic-smoothness-zero.infer-{graph_type}.memory.npz'
        with zipfile.ZipFile(source) as z:
            ids = read_npy(z, '__info__:all_structure_id.npy').tolist()
            formal = json.loads((ROOT / 'results' / mat / 'se-taylor-v1/capacity-scan-gaussian-n160-long/manifest.json').read_text())
            for sid in structures:
                index = ids.index(sid + '__zero-a')
                target = next(int(s['target_magnetic_atom']) for s in formal['structures'] if str(s['structure_id']) == sid)
                magmom = read_npy(z, f'{index}:magmom.npy')
                for circle in (1, 2):
                    _, geometry = great_circle_moments(magmom, target, circle=circle)
                    dataset = f'{mat}-spectral-s4-{sid}-circle{circle}'
                    graph = out / 'inputs' / mat / sid / f'circle{circle}/graph/{dataset}.infer-{graph_type}.memory.npz'
                    records = [{'state_id': ids[index] if i == 0 else f'{sid}__circle{circle}-{i:03d}', 'angle_deg': i*5} for i in range(73)]
                    recipe = {**geometry, 'material': mat, 'structure_id': sid, 'source_cache': str(source),
                              'source_sha256': file_sha256(source), 'source_index': index, 'target_index': target,
                              'graph_type': graph_type, 'graph': str(graph), 'dataset_name': dataset, 'records': records,
                              'graph_materialized': False}
                    save_json(graph.parent.parent / 'recipe.json', recipe, immutable=True)
                    recipes[mat, sid, circle] = recipe
    models = []
    for mat, run in model_plan():
        binding = bound_checkpoint(mat, run)
        if binding['budget'] != (202000 if run.endswith('-long') else 44000):
            raise ValueError('Model budget mismatch')
        reference = ROOT / 'results' / mat / 'se-taylor-v1' / run / 'results.csv'
        with reference.open() as h:
            prior = list(csv.DictReader(h))
        if len(prior) != 1 or prior[0]['status'] != 'done' or prior[0]['metric_version'] != 'se-taylor-v1':
            raise ValueError('Missing formal MAE/DTR reference')
        runtime = select_runtime(mat, run, binding)
        directory = out / mat / run
        curves = []
        for sid in STRUCTURES[mat]:
            for circle in (1, 2):
                recipe = recipes[mat, sid, circle]
                curve = {**recipe, 'path_id': f'circle{circle}', 'jobs': {}}
                for rep in ('a', 'b'):
                    job = directory / sid / f'circle{circle}/jobs/{rep}'
                    job.mkdir(parents=True, exist_ok=True)
                    outputs = model_root(mat, run) / 'curves' / sid / f'circle{circle}/jobs/{rep}/outputs'
                    config = job / 'config.toml'
                    safe_text(config, config_text(mat, run, 'spectral_s4_' + rep, outputs, runtime,
                                      inputs_dir=Path(recipe['graph']).parent.parent, dataset=recipe['dataset_name']))
                    tomllib.loads(config.read_text())
                    command = shlex.join([RUNTIME, str(SCRIPT), 'infer', '--config', str(config),
                                          '--receipt', str(outputs.parent / 'provenance.json'),
                                          '--graph', recipe['graph'], '--checkpoint-sha256', binding['checkpoint_sha256']])
                    script = job / 'job.sh'
                    text = batch_script(job, f'spec-s4-{mat}-{run}-{sid}-c{circle}-{rep}', command,
                                        cache=model_root(mat, run) / 'jax-cache')
                    text = text.replace('export JAX_ENABLE_COMPILATION_CACHE=true', 'export JAX_ENABLE_X64=0\nexport JAX_ENABLE_COMPILATION_CACHE=true')
                    safe_text(script, text)
                    subprocess.run(['bash', '-n', str(script)], check=True)
                    curve['jobs'][rep] = {'config': str(config), 'config_sha256': file_sha256(config),
                                          'script': str(script), 'script_sha256': file_sha256(script),
                                          'directory': str(outputs.parent)}
                curves.append(curve)
        manifest = {'protocol_id': 'spec-rough-v1', 'material': mat, 'model_id': run,
                    'stage': binding['stage'], 'budget': binding['budget'], 'basis_type': binding['basis_type'],
                    'absolute_basis_num': binding['absolute_basis_num'], 'checkpoint': {
                        k: binding[k] for k in ('model_path', 'checkpoint_epoch', 'checkpoint_sha256', 'split_path', 'split_sha256')},
                    'runtime_model': str(runtime), 'validation_mae': float(prior[0]['val_mae']), 'dtr': float(prior[0]['se_tangent']),
                    'validation_reference': str(reference), 'validation_reference_sha256': file_sha256(reference),
                    'inference_settings': {'float_type': 'fp32', 'seed': 42, 'diffusion_iterations': 2,
                        'target_symmetrize': True, 'XLA_FLAGS': FLAGS, 'independent_processes': True},
                    'K': None, 'plateau_band': None, 'curves': curves}
        save_json(directory / 'manifest.json', manifest, immutable=True)
        wrapper = directory / 'submit.sh'
        safe_text(wrapper, '#!/bin/bash\nset -euo pipefail\n' +
                           f'exec {shlex.quote(PYTHON)} {shlex.quote(str(SCRIPT))} submit --material {mat} --model {shlex.quote(run)} "$@"\n')
        subprocess.run(['bash', '-n', str(wrapper)], check=True)
        models.append({'material': mat, 'model_id': run, 'manifest': str(directory / 'manifest.json'), 'submit_script': str(wrapper)})
    summary = {'status': 'prepared_only', 'model_count': len(models), 'models': models, 'curve_count': 192,
               'independent_jobs_before_reuse': 384, 'states_including_closure_before_reuse': 28032,
               'shared_input_recipes': 16, 'K': None, 'plateau_band': None, 'slurm_submitted': False,
               'input_materialization': 'Deferred to explicit submit; 16 recipes verified on preserved source arrays'}
    save_json(out / 'preparation.json', summary)
    csv_write(out / 'results-format.csv', [], FIELDS)
    return summary


def expected_payloads(curve):
    source = Path(curve['source_cache'])
    if file_sha256(source) != curve['source_sha256']:
        raise ValueError('Preserved source changed')
    with zipfile.ZipFile(source) as z:
        index = curve['source_index']
        fields = {n.split(':', 1)[1]: z.read(n) for n in z.namelist() if n.startswith(f'{index}:')}
        moments, _ = great_circle_moments(read_npy(z, f'{index}:magmom.npy'), curve['target_index'], circle=curve['circle'])
    return fields, moments


def validate_reuse(manifest, curve, source_manifest):
    """Reject incompatible measurements rather than changing or relabeling them."""
    source_manifest = Path(source_manifest)
    old = json.loads(source_manifest.read_text())
    old_binding = old.get('checkpoint', old)
    old_model = old.get('model_id', old.get('run_id'))
    if (old.get('material') != manifest['material'] or old_model != manifest['model_id']
            or str(old.get('structure_id')) != curve['structure_id']
            or old.get('target_index') != curve['target_index']):
        raise ValueError('Reuse model/structure/target mismatch')
    for key in ('checkpoint_epoch', 'checkpoint_sha256'):
        if old_binding.get(key) != manifest['checkpoint'][key]:
            raise ValueError('Reuse checkpoint mismatch')
    if 'model_path' in manifest['checkpoint'] and Path(old_binding['model_path']).resolve() != Path(manifest['checkpoint']['model_path']).resolve():
        raise ValueError('Reuse checkpoint model path mismatch')
    circle = old.get('circle', 1 if old.get('path') == 'first_great_circle' else None)
    if circle != curve['circle']:
        raise ValueError('Reuse path mismatch')
    records = old['records']
    if [r['angle_deg'] for r in records] != list(range(0, 361, 5)):
        raise ValueError('Reuse angle grid mismatch')
    graph = Path(old['graph'])
    if file_sha256(graph) != old['graph_sha256']:
        raise ValueError('Reuse graph hash mismatch')
    fields, moments = expected_payloads(curve)
    with zipfile.ZipFile(graph) as z:
        if read_npy(z, '__info__:all_structure_id.npy').tolist() != [r['state_id'] for r in records]:
            raise ValueError('Reuse graph record order mismatch')
        for i in range(73):
            found = {n.split(':', 1)[1] for n in z.namelist() if n.startswith(f'{i}:')}
            if found != set(fields):
                raise ValueError('Reuse physical field set mismatch')
            for field, payload in fields.items():
                if field == 'structure_id.npy':
                    continue  # Labels differ; source states are read using their original labels.
                if field == 'magmom.npy' and i not in (0, 72):
                    payload = npy_bytes(moments[i])
                if z.read(f'{i}:{field}') != payload:
                    raise ValueError(f'Reuse physical input mismatch: {i}/{field}')
    directories = {}
    for rep in ('a', 'b'):
        directory = source_manifest.parent / 'jobs' / rep
        conf = tomllib.loads((directory / 'config.toml').read_text())
        # Compare settings while permitting different dataset/output labels.
        desired = tomllib.loads(Path(curve['jobs'][rep]['config']).read_text())
        recorded_runtime = old.get('runtime_model_path', old_binding.get('runtime_model_path'))
        if recorded_runtime is not None and Path(conf['model']['model_dir']).resolve() != Path(recorded_runtime).resolve():
            raise ValueError('Reuse config model path differs from recorded checkpoint')
        if (any(conf['system'][key] != desired['system'][key] for key in ('float_type', 'random_seed', 'device'))
                or conf['model']['load_model_epoch'] != manifest['checkpoint']['checkpoint_epoch']
                or conf['model']['diffusion_iterations'] != 2
                or conf['process']['infer'] != desired['process']['infer']
                or conf['data']['dataloader'] != desired['data']['dataloader']):
            raise ValueError('Reuse inference settings mismatch')
        script = directory / 'submit.sh'
        if f"export XLA_FLAGS='{FLAGS}'" not in script.read_text():
            raise ValueError('Reuse XLA setting evidence missing/mismatch')
        output_index(directory, [r['state_id'] for r in records])
        directories[rep] = str(directory)
    return {'source_manifest': str(source_manifest), 'source_manifest_sha256': file_sha256(source_manifest),
            'graph': str(graph), 'graph_sha256': old['graph_sha256'], 'records': records,
            'jobs': directories, 'input_validation': 'All 73 physical NPY payloads match; labels excluded',
            'settings_evidence': 'Saved configs and submission scripts; runtime logs retained at source'}


def resolve_curve(manifest, curve):
    reasons = []
    candidates = [ROOT / 'results' / manifest['material'] / 'spec-rough-v1-s3' / manifest['model_id'] / curve['structure_id'] / f'circle{curve["circle"]}/manifest.json']
    if curve['circle'] == 1:
        candidates.append(ROOT / 'results' / manifest['material'] / 'spec-rough-v1-s2' / manifest['model_id'] / 'manifest.json')
    for path in candidates:
        if path.exists():
            try:
                reuse = validate_reuse(manifest, curve, path)
                return {**curve, 'graph': reuse['graph'], 'graph_sha256': reuse['graph_sha256'],
                        'records': reuse['records'], 'jobs': reuse['jobs'], 'reuse': reuse}, reasons
            except (ValueError, KeyError, FileNotFoundError) as exc:
                reasons.append({'source': str(path), 'reason': str(exc)})
    return {**curve, 'jobs': {rep: curve['jobs'][rep]['directory'] for rep in ('a', 'b')}, 'reuse': None}, reasons


def read_curve(curve, manifest, *, K, plateau_band):
    validate_parameters(K, plateau_band)
    graph = Path(curve['graph'])
    if curve.get('graph_sha256') and file_sha256(graph) != curve['graph_sha256']:
        raise ValueError('Measurement graph hash mismatch')
    geometry = graph_geometry(graph)
    masks = partition_masks(*geometry[:3], curve['target_index'], geometry[3])
    records = curve['records']
    if [r['angle_deg'] for r in records] != list(range(0, 361, 5)):
        raise ValueError('Invalid curve angle grid')
    series, raw, reference = {}, [], None
    for rep in ('a', 'b'):
        index = output_index(Path(curve['jobs'][rep]), [r['state_id'] for r in records])
        values = {partition: [] for partition in PARTITIONS}
        for record in records:
            path = index[record['state_id']]
            value, shapes = load_prediction(path, geometry)
            if reference is None:
                reference = shapes
            elif not np.array_equal(shapes, reference):
                raise ValueError('Matrix layout changed across states or repeats')
            for partition, mask in masks.items():
                values[partition].append(value[mask])
            raw.append({'material': manifest['material'], 'model_id': manifest['model_id'],
                        'structure_id': curve['structure_id'], 'path_id': curve['path_id'], 'replicate': rep,
                        'angle_deg': record['angle_deg'], 'path': str(path), 'sha256': file_sha256(path)})
        series[rep] = {p: np.stack(v) for p, v in values.items()}
    rows, powers = [], []
    for partition in PARTITIONS:
        spectra = replicate_spectra(series['a'][partition], series['b'][partition], [r['angle_deg'] for r in records])
        if spectra['status'] == 'available':
            metrics = curve_metrics(spectra['P'], spectra['N'], K=K, plateau_band=tuple(plateau_band))
        else:
            metrics = curve_metrics(np.zeros(37), np.zeros(37), K=K, plateau_band=tuple(plateau_band))
            metrics.update(status=spectra['status'], reason=spectra['reason'])
        row = {**metrics, 'material': manifest['material'], 'model_id': manifest['model_id'],
               'structure_id': curve['structure_id'], 'path_id': curve['path_id'], 'partition': partition,
               **{key: spectra.get(key) for key in ('closure_error_a', 'closure_error_b', 'zero_repeat_difference')}}
        rows.append(row)
        if spectra['status'] == 'available':
            powers.extend({k: row[k] for k in ('material', 'model_id', 'structure_id', 'path_id', 'partition')} |
                          {'abs_k': i, 'P': float(spectra['P'][i]), 'N': float(spectra['N'][i])} for i in range(37))
    return rows, powers, raw


def result_rows(manifest, curves, *, samples=10000, seed=42):
    summaries = aggregate_curves(curves, samples=samples, seed=seed)
    common = {k: manifest[k] for k in ('material', 'model_id', 'stage', 'budget', 'basis_type', 'absolute_basis_num',
                                      'validation_mae', 'dtr', 'validation_reference_sha256')}
    common.update({k: manifest['checkpoint'][k] for k in ('checkpoint_epoch', 'checkpoint_sha256')})
    indexed = {s['partition']: s for s in summaries}
    output = []
    for row in curves + summaries:
        aggregate = 'structure_id' not in row
        group = indexed[row['partition']]
        value = {**common, **row, 'row_type': 'aggregate' if aggregate else 'curve',
                 'plateau_start': row['plateau_band'][0], 'plateau_end': row['plateau_band'][1],
                 'rho_status': group['rho_status'], 'detected': group['detected']}
        if not aggregate:
            value.update(rho=row['rho_candidate'] if group['detected'] else None, curve_count=1)
        else:
            members = [r for r in curves if r['partition'] == row['partition']]
            for key in ('gamma', 'closure_error_a', 'closure_error_b', 'zero_repeat_difference', 'plateau_ratio', 'low_order_energy_fraction'):
                values = [r[key] for r in members if r.get(key) is not None]
                value[key] = float(np.median(values)) if values else None
            value['gamma_reason'] = 'median_of_available_curve_gamma' if value['gamma'] is not None else 'no_available_curve_gamma'
            flags = [r['plateau_flag'] for r in members if r.get('plateau_flag') is not None]
            value['plateau_flag'] = any(flags) if flags else None
        for key in ('E', 'rho_candidate', 'rho'):
            ci = row.get(key + '_ci')
            value[key + '_ci_low'], value[key + '_ci_high'] = ci if ci else (None, None)
        output.append(value)
    return output


def analyze_manifest(manifest, curves, output, *, K, plateau_band, samples=10000, seed=42, validation=False):
    validate_parameters(K, plateau_band)
    output = Path(output)
    if (output / 'results.csv').exists():
        raise FileExistsError('Refusing to overwrite spectral results')
    rows, powers, provenance = [], [], []
    if len(curves) != 8 or len({c['structure_id'] for c in curves}) != 4 or {(c['structure_id'], c['path_id']) for c in curves} != {
            (sid, f'circle{circle}') for sid in (sorted({c['structure_id'] for c in curves})) for circle in (1, 2)}:
        raise ValueError('Formal model requires four structures and two circles')
    for curve in curves:
        r, p, raw = read_curve(curve, manifest, K=K, plateau_band=plateau_band)
        rows.extend(r); powers.extend(p); provenance.extend(raw)
    results = result_rows(manifest, rows, samples=samples, seed=seed)
    if len(results) != 36:
        raise ValueError('Expected 32 curve and four aggregate rows')
    csv_write(output / 'results.csv', results, FIELDS)
    csv_write(output / 'spectra.csv', powers)
    csv_write(output / 'prediction_provenance.csv', provenance)
    save_json(output / 'analysis.json', {'status': 'done', 'validation_only': validation, 'protocol_id': 'spec-rough-v1',
              'K': K, 'plateau_band': list(plateau_band), 'bootstrap_samples': samples, 'bootstrap_seed': seed,
              'manifest': manifest, 'curves': curves, 'curve_count': 8, 'raw_prediction_references': len(provenance)})
    return results


def infer(config, receipt, graph, checkpoint_sha256):
    """Only called inside explicitly submitted future inference jobs."""
    env_keys = ('CUDA_VISIBLE_DEVICES', 'JAX_PLATFORMS', 'JAX_ENABLE_X64', 'XLA_FLAGS', 'JAX_COMPILATION_CACHE_DIR')
    data = {'node': socket.gethostname(), 'job_id': os.environ.get('SLURM_JOB_ID'),
            'environment': {k: os.environ.get(k) for k in env_keys}, 'checkpoint_sha256': checkpoint_sha256,
            'config': str(config), 'config_sha256': file_sha256(config), 'input_sha256': file_sha256(graph)}
    save_json(receipt, data)
    cli = '/share/lws/environments/deeph-xlafix/bin/deeph'
    sys.argv = [cli, 'infer', str(config)]
    try:
        runpy.run_path(cli, run_name='__main__')
    finally:
        import jax
        data.update(jax_version=jax.__version__,jax_enable_x64=bool(jax.config.jax_enable_x64),devices=[str(d) for d in jax.devices()])
        save_json(receipt, data)


def submit_model(material, run, *, K, plateau_band, pilot=False, after=None):
    validate_parameters(K, plateau_band)
    manifest_path = prep_root() / material / run / 'manifest.json'
    manifest = json.loads(manifest_path.read_text())
    out = model_root(material, run)
    out.mkdir(parents=True, exist_ok=True)
    # Lock and per-job receipts prevent duplicate submissions after partial failure.
    with (out / 'submission.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        params = {'K': K, 'plateau_band': list(plateau_band)}
        parameter_file = out / 'parameters.json'
        if parameter_file.exists() and json.loads(parameter_file.read_text()) != params:
            raise ValueError('Measurement parameters already recorded and differ')
        if not pilot:
            passed = prep_root() / 'pilot-passed.json'
            if not passed.exists():
                raise ValueError('Run one model with --pilot and pass full analysis before batch submission')
            proof = json.loads(passed.read_text())
            if file_sha256(proof['analysis']) != proof['analysis_sha256']:
                raise ValueError('Pilot analysis changed')
        binding = bound_checkpoint(material, run)
        if any(binding[k] != manifest['checkpoint'][k] for k in ('model_path', 'checkpoint_epoch', 'checkpoint_sha256', 'split_sha256')):
            raise ValueError('Prepared checkpoint binding changed')
        # compatible_model can prepare a private adapter only in this explicit future submission path.
        runtime = compatible_model(material, run, Path(binding['model_path']))
        if str(runtime) != manifest['runtime_model']:
            raise ValueError('Prepared runtime model path differs')
        verify_checkpoint(binding, runtime)
        save_json(parameter_file, params)
        resolved, reuse_rejections, jobs = [], [], []
        dependency = after
        for curve in manifest['curves']:
            actual, rejected = resolve_curve(manifest, curve)
            reuse_rejections.extend(rejected)
            if actual['reuse'] is None:
                graph = Path(curve['graph'])
                if not graph.exists():
                    if file_sha256(curve['source_cache']) != curve['source_sha256']:
                        raise ValueError('Source graph changed')
                    write_great_circle(curve['source_cache'], graph, curve['source_index'], curve['target_index'],
                                       circle=curve['circle'], compression=zipfile.ZIP_DEFLATED)
                actual['graph_sha256'] = file_sha256(graph)
                for rep in ('a', 'b'):
                    job = curve['jobs'][rep]
                    if file_sha256(job['config']) != job['config_sha256'] or file_sha256(job['script']) != job['script_sha256']:
                        raise ValueError('Prepared job/config changed')
                    receipt = Path(job['directory']) / 'submission.json'
                    if receipt.exists():
                        record = json.loads(receipt.read_text())
                    else:
                        command = ['sbatch', '--parsable']
                        if dependency:
                            command.append('--dependency=afterok:' + dependency)
                        command.append(job['script'])
                        proc = subprocess.run(command, capture_output=True, text=True, check=True)
                        jid = proc.stdout.strip().split(';')[0]
                        if not jid.isdigit():
                            raise ValueError('Invalid scheduler receipt')
                        record = {'job_id': jid, 'replicate': rep, 'script': job['script'], 'config_sha256': job['config_sha256'],
                                  'input_sha256': actual['graph_sha256'], 'checkpoint_sha256': binding['checkpoint_sha256']}
                        save_json(receipt, record)
                    jobs.append(record)
                    dependency = record['job_id']
            resolved.append(actual)
        state = {'manifest': str(manifest_path), 'manifest_sha256': file_sha256(manifest_path), **params,
                 'pilot': pilot, 'curves': resolved, 'reuse_rejections': reuse_rejections, 'jobs': jobs}
        save_json(out / 'submission.json', state)
        # CPU collector only, scheduled after all newly requested inference jobs.
        collector = out / 'analyze-job.sh'
        command = shlex.join([PYTHON, str(SCRIPT), 'analyze', '--material', material, '--model', run,
                              '--K', str(K), '--plateau-band', *map(str, plateau_band)])
        text = batch_script(out, f'spec-s4-analyze-{material}-{run}', command, gpu=False)
        text = text.replace('export PYTHONPATH=', "export CUDA_VISIBLE_DEVICES='' JAX_PLATFORMS=cpu OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1\nexport PYTHONPATH=")
        collector.write_text(text)
        if not (out / 'collector-submission.json').exists():
            command = ['sbatch', '--parsable']
            if jobs:
                command.append('--dependency=afterany:' + ':'.join(j['job_id'] for j in jobs))
            command.append(str(collector))
            p = subprocess.run(command, capture_output=True, text=True, check=True)
            save_json(out / 'collector-submission.json', {'job_id': p.stdout.strip().split(';')[0]})
        return state


def analyze(material, run, *, K, plateau_band):
    out = model_root(material, run)
    state = json.loads((out / 'submission.json').read_text())
    if state['K'] != K or state['plateau_band'] != list(plateau_band):
        raise ValueError('Analysis parameters differ from premeasurement parameters')
    if file_sha256(state['manifest']) != state['manifest_sha256']:
        raise ValueError('Prepared manifest changed')
    manifest = json.loads(Path(state['manifest']).read_text())
    binding = checkpoint_binding(material, run)
    if binding['checkpoint_sha256'] != manifest['checkpoint']['checkpoint_sha256']:
        raise ValueError('Checkpoint changed')
    verify_checkpoint(binding)
    if file_sha256(manifest['validation_reference']) != manifest['validation_reference_sha256']:
        raise ValueError('Formal MAE/DTR reference changed')
    results = analyze_manifest(manifest, state['curves'], out, K=K, plateau_band=plateau_band)
    if state['pilot']:
        save_json(prep_root() / 'pilot-passed.json', {'material': material, 'model_id': run,
                  'analysis': str(out / 'analysis.json'), 'analysis_sha256': file_sha256(out / 'analysis.json')})
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    commands.add_parser('prepare')
    p = commands.add_parser('submit-all')
    for mat in ('cri3', 'nibr2'):
        p.add_argument('--K-' + mat, type=int, required=True)
        p.add_argument('--plateau-' + mat, nargs=2, type=int, required=True)
    p.add_argument('--after')
    for name in ('submit', 'analyze'):
        p = commands.add_parser(name)
        p.add_argument('--material', choices=tuple(STRUCTURES), required=True)
        p.add_argument('--model', required=True)
        p.add_argument('--K', type=int, required=True)
        p.add_argument('--plateau-band', nargs=2, type=int, required=True)
        if name == 'submit':
            p.add_argument('--pilot', action='store_true')
            p.add_argument('--after', help='Explicit dependencies on existing jobs; never modifies those jobs')
    p = commands.add_parser('infer')
    for arg in ('config', 'receipt', 'graph'):
        p.add_argument('--' + arg, type=Path, required=True)
    p.add_argument('--checkpoint-sha256', required=True)
    a = parser.parse_args()
    if a.command == 'prepare':
        print(json.dumps(prepare(), ensure_ascii=False))
    elif a.command == 'submit-all':
        parameters = {'CrI3': (a.K_cri3, a.plateau_cri3), 'NiBr2': (a.K_nibr2, a.plateau_nibr2)}
        for K, band in parameters.values():
            validate_parameters(K, band)
        dependency = a.after
        for mat, run in model_plan():
            K, band = parameters[mat]
            state = submit_model(mat, run, K=K, plateau_band=band, after=dependency)
            if state['jobs']:
                dependency = state['jobs'][-1]['job_id']
    elif a.command == 'submit':
        submit_model(a.material, a.model, K=a.K, plateau_band=a.plateau_band, pilot=a.pilot, after=a.after)
    elif a.command == 'analyze':
        analyze(a.material, a.model, K=a.K, plateau_band=a.plateau_band)
    else:
        infer(a.config, a.receipt, a.graph, a.checkpoint_sha256)


if __name__ == '__main__':
    main()
