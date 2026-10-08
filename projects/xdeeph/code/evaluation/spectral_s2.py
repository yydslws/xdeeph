#!/usr/bin/env python3
"""S2 independent repeats, byte-identical pseudo closure and noise calibration.

No S1 dependency or writes, and no K, plateau selection, E or rho evaluation.
"""

from __future__ import annotations

import argparse
import csv
from datetime import datetime
import fcntl
import hashlib
import io
import json
from pathlib import Path
import shlex
import subprocess
import sys
import zipfile
from zoneinfo import ZoneInfo

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from common.paths import checkpoint_binding, file_sha256
from evaluation.directional_benchmark_inputs import (
    choose_sources, from_cartesian, npy_bytes, read_npy, rotate_in_plane,
    tangent_basis, to_cartesian,
)
from evaluation.directional_benchmark_score import graph_geometry, unpack
from evaluation.smoothness.infer import compatible_model, config_text
from evaluation.spectral import partition_masks, replicate_spectra

ROOT = Path('/share/lws/projects/xdeeph')
SCRIPT = Path(__file__).resolve()
PYTHON = '/share/lws/environments/deeph/bin/python'
RUNTIME_PYTHON = '/share/lws/environments/deeph-xlafix/bin/python'
DEEPh = '/share/lws/environments/deeph-xlafix/bin/deeph'
GUARD = ROOT / 'tmp/smoke-g128-xlafix-20261005/runtime'
INFER_WRAPPER = ROOT / 'control/xlafix-20261005/per-run-cache-20261005/dtr-runtime.py'
METHOD = 'spec-rough-v1-s2'
TARGETS = (
    ('NiBr2', 'capacity-scan-gaussian-n96-long', '256'),
    ('CrI3', 'capacity-scan-gaussian-n160-long', '20_7'),
    ('NiBr2', 'capacity-scan-gaussian-n160-long', '256'),
)
PARTITIONS = ('full', 'onsite', 'hopping', 'near-target')
PAIRS = {'ab': ('a', 'b'), 'ac': ('a', 'c'), 'bc': ('b', 'c')}


def save_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.writing')
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n')
    temporary.replace(path)


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def model_root(material, run):
    return ROOT / 'results' / material / METHOD / run


def field_comparison(field, first, second, comparison):
    """Compare exact NPY serialization and numeric values, including headers."""
    a, b = (np.load(io.BytesIO(value), allow_pickle=False) for value in (first, second))
    row = {'comparison': comparison, 'field': field, 'bytes_equal': first == second,
           'sha256_0': hashlib.sha256(first).hexdigest(), 'sha256_other': hashlib.sha256(second).hexdigest(),
           'shape_equal': a.shape == b.shape, 'dtype_equal': a.dtype == b.dtype,
           'different_elements': None, 'max_abs_difference': None, 'frobenius_difference': None}
    if a.shape == b.shape:
        row['different_elements'] = int(np.count_nonzero(a != b))
        if a.dtype.kind in 'biufc' and b.dtype.kind in 'biufc':
            dtype = np.complex128 if np.iscomplexobj(a) or np.iscomplexobj(b) else np.float64
            delta = a.astype(dtype) - b.astype(dtype)
            row['max_abs_difference'] = float(np.max(np.abs(delta))) if delta.size else 0.0
            row['frobenius_difference'] = float(np.linalg.norm(delta.ravel()))
    return row


def write_graph(path, source, source_index, records, moments):
    """Preserve every source graph field, including fields unknown to this tool."""
    if path.exists():
        raise FileExistsError(f'Refusing to overwrite graph: {path}')
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = {name.split(':', 1)[1][:-4]: source.read(name) for name in source.namelist()
              if name.startswith(f'{source_index}:') and name.endswith('.npy')}
    dynamic = {'__num_graphs__.npy', '__info__:node_num_list.npy', '__info__:edge_num_list.npy',
               '__info__:structure_num.npy', '__info__:all_structure_id.npy'}
    node_count = len(read_npy(source, f'{source_index}:x.npy'))
    edge_count = read_npy(source, f'{source_index}:edge_index.npy').shape[1]
    count = len(records)
    with zipfile.ZipFile(path, 'w', compression=zipfile.ZIP_STORED) as target:
        for name in source.namelist():
            if not name.split(':', 1)[0].isdigit() and name not in dynamic:
                target.writestr(name, source.read(name))
        for name, array in (
            ('__num_graphs__.npy', np.asarray(count, dtype=np.int64)),
            ('__info__:structure_num.npy', np.asarray(count, dtype=np.int64)),
            ('__info__:node_num_list.npy', np.full(count, node_count, dtype=np.int64)),
            ('__info__:edge_num_list.npy', np.full(count, edge_count, dtype=np.int64)),
            ('__info__:all_structure_id.npy', np.asarray([r['state_id'] for r in records])),
        ):
            target.writestr(name, npy_bytes(array))
        for i, (record, moment) in enumerate(zip(records, moments)):
            for field, payload in fields.items():
                if field == 'structure_id':
                    payload = npy_bytes(np.asarray(record['state_id']))
                elif field == 'magmom':
                    payload = npy_bytes(moment)
                target.writestr(f'{i}:{field}.npy', payload)
    return sorted(fields)


def prepare(material, run, sid):
    out = model_root(material, run)
    path = out / 'manifest.json'
    if path.exists():
        manifest = json.loads(path.read_text())
        for graph in ('graph', 'pseudo_graph'):
            if file_sha256(manifest[graph]) != manifest[graph + '_sha256']:
                raise ValueError('Recorded S2 inputs changed')
        return manifest
    binding = checkpoint_binding(material, run)
    if binding['stage'] != 'long' or binding['budget'] != 202000:
        raise ValueError('Expected long 202000-budget checkpoint')
    model = compatible_model(material, run, Path(binding['model_path']))
    for kind in ('params', 'states'):
        if not (model / kind / 'best.pytree' / f'epoch_{binding["checkpoint_epoch"]}').is_dir():
            raise ValueError('Missing matching params/states epoch')
    graph_type = 'HwithM' if material == 'CrI3' else 'HSwithM'
    source = ROOT / 'experiments/v3-gated-evaluation-20261001' / material / 'inputs-formal-preserved/zero' / f'{material}-magnetic-smoothness-zero.infer-{graph_type}.memory.npz'
    historical_root = ROOT / 'results' / material / 'directional-metric-benchmark-capacity-scan-20260930/capacity-scan'
    old_manifest = json.loads((historical_root / 'benchmark_manifest.json').read_text())
    old = next(s for s in old_manifest['structures'] if s['structure_id'] == sid)
    dataset = f'{material}-spectral-s2-{sid}'
    graph = out / 'inputs/full/graph' / f'{dataset}.infer-{graph_type}.memory.npz'
    pseudo_dataset = dataset + '-pseudo'
    pseudo_graph = out / 'inputs/pseudo/graph' / f'{pseudo_dataset}.infer-{graph_type}.memory.npz'
    with zipfile.ZipFile(source) as archive:
        _, source_index, target_index = choose_sources(archive, [sid])[0]
        base_magmom = read_npy(archive, f'{source_index}:magmom.npy')
        vectors = to_cartesian(base_magmom)
        base = vectors[target_index]
        radial, tangent, _ = tangent_basis(base)
        if target_index != old['target_index'] or not np.allclose(radial, old['radial'], rtol=0, atol=1e-12) or not np.allclose(tangent, old['tangent_1'], rtol=0, atol=1e-12) or not np.isclose(np.linalg.norm(base), old['moment_magnitude'], rtol=0, atol=1e-12):
            raise ValueError('Source does not match historical first great circle')
        records = [{'state_id': f'{sid}__full-{i:03d}' if i < 72 else f'{sid}__full-closure',
                    'angle_deg': i * 5.0} for i in range(73)]
        moments = []
        for i in range(73):
            changed = vectors.copy()
            changed[target_index] = rotate_in_plane(base, tangent, i * 5.0)
            moment = from_cartesian(base_magmom, changed)
            # Only the chosen atom rotates; preserve all other serialized rows.
            moment[np.arange(len(moment)) != target_index] = base_magmom[np.arange(len(moment)) != target_index]
            if not np.allclose(moment[:, 1], base_magmom[:, 1], rtol=1e-6, atol=0):
                raise ValueError('Rotation changed moment magnitude')
            moments.append(moment)
        fields = write_graph(graph, archive, source_index, records, moments)
    # Copy the exact full-0 record, including its identifier and NPY headers.
    with zipfile.ZipFile(graph) as full:
        pseudo_graph.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(pseudo_graph, 'w', compression=zipfile.ZIP_STORED) as target:
            for name in full.namelist():
                if not name.split(':', 1)[0].isdigit():
                    value = full.read(name)
                    if name in ('__num_graphs__.npy', '__info__:structure_num.npy'):
                        value = npy_bytes(np.asarray(1, dtype=np.int64))
                    elif name in ('__info__:node_num_list.npy', '__info__:edge_num_list.npy', '__info__:all_structure_id.npy'):
                        value = npy_bytes(read_npy(full, name)[:1])
                    target.writestr(name, value)
                elif name.startswith('0:'):
                    target.writestr(name, full.read(name))
        rows = []
        with zipfile.ZipFile(pseudo_graph) as pseudo:
            for field in fields:
                first = full.read(f'0:{field}.npy')
                rows.append(field_comparison(field, first, full.read(f'72:{field}.npy'), '0_vs_real_360'))
                rows.append(field_comparison(field, first, pseudo.read(f'0:{field}.npy'), '0_vs_pseudo_360'))
    if not all(r['bytes_equal'] for r in rows if r['comparison'] == '0_vs_pseudo_360'):
        raise ValueError('Pseudo closure is not a byte-identical copy')
    write_csv(out / 'input_field_comparison.csv', rows)
    old_noise = historical_root / 'models' / run.removesuffix('-long') / 'noise_robustness.csv'
    manifest = {
        'protocol_id': 'spec-rough-v1', 'analysis_id': METHOD, 'material': material, 'run_id': run,
        'stage': 'long', 'budget': 202000, 'structure_id': sid, 'target_index': target_index,
        'path': 'first_great_circle', 'radial': radial.tolist(), 'tangent_1': tangent.tolist(),
        'source_cache': str(source), 'source_sha256': file_sha256(source),
        'graph_type': graph_type, 'graph': str(graph), 'graph_sha256': file_sha256(graph),
        'pseudo_graph': str(pseudo_graph), 'pseudo_graph_sha256': file_sha256(pseudo_graph),
        'dataset_name': dataset, 'pseudo_dataset_name': pseudo_dataset, 'graph_fields': fields,
        'records': records, 'pseudo_state_id': records[0]['state_id'],
        'model_path': binding['model_path'], 'runtime_model_path': str(model),
        'checkpoint_epoch': binding['checkpoint_epoch'], 'checkpoint_sha256': binding['checkpoint_sha256'],
        'runtime_python': RUNTIME_PYTHON, 'runtime_wrapper': str(INFER_WRAPPER),
        'inference_settings': {'float_type': 'fp32', 'seed': 42, 'target_symmetrize': True,
                               'full_replicates': ['a', 'b', 'c'], 'independent_processes': True,
                               'same_input_bytes': True, 'replicate_sequence': 'a -> b -> c -> pseudo',
                               'cache': 'S2 model-specific cache shared by independent processes'},
        'old_noise_csv': str(old_noise), 'old_noise_sha256': file_sha256(old_noise),
        'old_comparison': 'historical_short_checkpoint_and_old_runtime_not_same_long_model',
        'input_comparison': rows, 'K': None, 'plateau_band': None,
    }
    save_json(path, manifest)
    save_json(out / 'status.json', {'status': 'prepared', 'states_planned': 220})
    return manifest


def batch_script(directory, name, command, *, gpu=True, cache=None):
    resources = '#SBATCH --gres=gpu:1\n' if gpu else ''
    text = f'''#!/bin/bash
#SBATCH --job-name={name}
#SBATCH --partition=gpu
#SBATCH --nodelist=qdd10nb24a10g1
{resources}#SBATCH --cpus-per-task=4
#SBATCH --mem={'64G' if gpu else '32G'}
#SBATCH --time={'04:00:00' if gpu else '01:00:00'}
#SBATCH --chdir={directory}
#SBATCH --output=/share/lws/slurm/%x-%j.out
#SBATCH --error=/share/lws/slurm/%x-%j.err
set -euo pipefail
export TMPDIR={ROOT}/tmp
export TMP="$TMPDIR" TEMP="$TMPDIR"
export MPLCONFIGDIR="$TMPDIR/matplotlib" XDG_CACHE_HOME="$TMPDIR/cache"
export PYTHONPYCACHEPREFIX="$TMPDIR/pycache"
mkdir -p "$TMPDIR" "$MPLCONFIGDIR" "$XDG_CACHE_HOME" "$PYTHONPYCACHEPREFIX"
'''
    if gpu:
        text += f'''unset JAX_PLATFORMS JAX_PLATFORM_NAME
export JAX_ENABLE_COMPILATION_CACHE=true
export JAX_COMPILATION_CACHE_DIR={cache}
export JAX_PERSISTENT_CACHE_ENABLE_XLA_CACHES=none
export XLA_FLAGS='--xla_gpu_enable_command_buffer= --xla_gpu_enable_cublaslt=false'
export PYTHONPATH="{GUARD}:${ROOT}/code${{PYTHONPATH:+:$PYTHONPATH}}"
mkdir -p "$JAX_COMPILATION_CACHE_DIR"
if command -v module >/dev/null 2>&1; then module load cuda/12.9; fi
'''
    else:
        text += f'export PYTHONPATH={ROOT}/code\n'
    return text + command + '\n'


def submit_script(path, dependency=None):
    subprocess.run(['bash', '-n', str(path)], check=True)
    subprocess.run(['sbatch', '--test-only', str(path)], check=True, capture_output=True, text=True)
    args = ['sbatch', '--parsable']
    if dependency:
        args.extend(['--dependency=' + dependency, '--kill-on-invalid-dep=yes'])
    job = subprocess.run(args + [str(path)], check=True, text=True, capture_output=True).stdout.strip().split(';')[0]
    if not job.isdigit():
        raise ValueError(f'Invalid submission response: {job}')
    return job


def submit_model(material, run, sid, *, pilot=False):
    m = prepare(material, run, sid)
    out = model_root(material, run)
    receipt_path = out / 'submission.json'
    receipt = json.loads(receipt_path.read_text()) if receipt_path.exists() else {'jobs': {}, 'pilot': pilot}
    label = material + '-' + ('96' if '-n96-' in run else '160')
    previous = None
    for replicate in ('a', 'b', 'c', 'pseudo'):
        if replicate in receipt['jobs']:
            previous = receipt['jobs'][replicate]['job_id']
            continue
        directory = out / 'jobs' / replicate
        inputs = directory / 'inputs'
        inputs.mkdir(parents=True, exist_ok=True)
        graph = Path(m['pseudo_graph'] if replicate == 'pseudo' else m['graph'])
        dataset = m['pseudo_dataset_name'] if replicate == 'pseudo' else m['dataset_name']
        link = inputs / 'graph'
        if not link.exists():
            link.symlink_to(graph.parent, target_is_directory=True)
        text = config_text(material, run, 'spectral_s2_' + replicate, directory / 'outputs',
                           Path(m['runtime_model_path']), inputs_dir=inputs, dataset=dataset)
        config = directory / 'config.toml'
        if config.exists() and config.read_text() != text:
            raise ValueError('Existing configuration differs')
        config.write_text(text)
        preflight = subprocess.run([DEEPh, 'infer', '--dry-run', str(config)], text=True, capture_output=True)
        (directory / 'preflight.log').write_text(preflight.stdout + preflight.stderr)
        if preflight.returncode:
            raise RuntimeError(f'Preflight failed: {directory}/preflight.log')
        script = directory / 'submit.sh'
        command = shlex.join([RUNTIME_PYTHON, str(INFER_WRAPPER), 'infer', str(config)])
        script.write_text(batch_script(directory, f'spec-s2-{label}-{replicate}', command,
                                       cache=out / 'jax-cache'))
        job = submit_script(script, 'afterok:' + previous if previous else None)
        receipt['jobs'][replicate] = {'job_id': job, 'script': str(script), 'config': str(config),
                                     'states': 1 if replicate == 'pseudo' else 73,
                                     'graph_sha256': m['pseudo_graph_sha256'] if replicate == 'pseudo' else m['graph_sha256']}
        previous = job
        save_json(receipt_path, receipt)
        print(material, run, replicate, 'submitted', job, flush=True)
    if 'analysis_job_id' not in receipt:
        directory = out / 'analysis-job'
        directory.mkdir(exist_ok=True)
        args = [PYTHON, str(SCRIPT), 'analyze', '--material', material, '--model', run]
        if pilot:
            args.append('--advance')
        script = directory / 'submit.sh'
        script.write_text(batch_script(directory, f'spec-s2-{label}-analysis', shlex.join(args), gpu=False))
        dependency = 'afterany:' + ':'.join(j['job_id'] for j in receipt['jobs'].values())
        receipt['analysis_job_id'] = submit_script(script, dependency)
        save_json(receipt_path, receipt)
    save_json(out / 'status.json', {'status': 'submitted', 'pilot': pilot, 'submission': receipt})
    update_report()
    return receipt


def verify_inputs(m):
    for key in ('graph', 'pseudo_graph'):
        if file_sha256(m[key]) != m[key + '_sha256']:
            raise ValueError('Input hash changed')
    graph = Path(m['graph'])
    with zipfile.ZipFile(graph) as z:
        if read_npy(z, '__info__:all_structure_id.npy').tolist() != [r['state_id'] for r in m['records']]:
            raise ValueError('Input record ordering changed')
    return graph_geometry(graph)


def load_prediction(path, geometry):
    import h5py
    with h5py.File(path, 'r') as handle:
        shapes = handle['chunk_shapes'][:]
        boundaries = handle['chunk_boundaries'][:]
        if len(shapes) != len(geometry[2]) or len(boundaries) != len(shapes) + 1 or boundaries[0] != 0:
            raise ValueError('Invalid packed Hamiltonian layout')
        if not np.array_equal(np.diff(boundaries), np.prod(shapes, axis=1)) or boundaries[-1] != handle['entries'].size:
            raise ValueError('Invalid packed chunk shapes')
    values, valid, _ = unpack(path, geometry[2], geometry[3])
    if not np.array_equal(valid, np.asarray(geometry[3], dtype=bool)) or not np.all(np.isfinite(values)):
        raise ValueError('Invalid aligned matrix elements')
    return values, shapes


def output_index(directory, expected):
    index = {}
    for path in (directory / 'outputs').rglob('hamiltonian_pred.h5'):
        sid = path.parent.name
        if sid in index:
            raise ValueError(f'Duplicate output for {sid}; do not silently select another attempt')
        index[sid] = path
    if set(index) != set(expected):
        raise ValueError(f'Missing or unexpected outputs: {directory}; found {len(index)}, expected {len(expected)}')
    return index


def ratio(numerator, denominator):
    return float(numerator / denominator) if denominator > 0 else None


def plot_noise(path, title, P, noise):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(8, 5))
    for label, values in [('P (a,b)', P), *[(f'N ({pair})', N) for pair, N in noise.items()]]:
        ax.semilogy(np.arange(1, 37), np.where(values[1:] > 0, values[1:], np.nan), label=label, marker='.')
    ax.set(xlabel='Absolute harmonic order |k|', ylabel='Power', title=title, xlim=(1, 36))
    ax.grid(True, which='both', alpha=.25)
    ax.legend()
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    for extension in ('.png', '.svg'):
        fig.savefig(path.with_suffix(extension), dpi=180)
    plt.close(fig)


def analyze(material, run):
    out = model_root(material, run)
    if (out / 'analysis.json').exists():
        return json.loads((out / 'analysis.json').read_text())
    m = json.loads((out / 'manifest.json').read_text())
    geometry = verify_inputs(m)
    masks = partition_masks(*geometry[:3], m['target_index'], geometry[3])
    series = {rep: {part: [] for part in PARTITIONS} for rep in ('a', 'b', 'c')}
    provenance = []
    reference_shapes = None
    for rep in series:
        index = output_index(out / 'jobs' / rep, [r['state_id'] for r in m['records']])
        for record in m['records']:
            path = index[record['state_id']]
            value, shapes = load_prediction(path, geometry)
            if reference_shapes is None:
                reference_shapes = shapes
            elif not np.array_equal(shapes, reference_shapes):
                raise ValueError('Matrix shapes differ across states/replicates')
            for part, mask in masks.items():
                series[rep][part].append(value[mask])
            provenance.append({'replicate': rep, 'state_id': record['state_id'], 'angle_deg': record['angle_deg'],
                               'path': str(path), 'sha256': file_sha256(path)})
        series[rep] = {part: np.stack(values) for part, values in series[rep].items()}
    pseudo_index = output_index(out / 'jobs/pseudo', [m['pseudo_state_id']])
    pseudo_path = pseudo_index[m['pseudo_state_id']]
    pseudo, shapes = load_prediction(pseudo_path, geometry)
    if not np.array_equal(shapes, reference_shapes):
        raise ValueError('Pseudo closure output layout differs')
    provenance.append({'replicate': 'pseudo', 'state_id': m['pseudo_state_id'], 'angle_deg': 360.0,
                       'path': str(pseudo_path), 'sha256': file_sha256(pseudo_path)})
    if file_sha256(m['old_noise_csv']) != m['old_noise_sha256']:
        raise ValueError('Historical reference changed')
    with Path(m['old_noise_csv']).open() as handle:
        old_rows = list(csv.DictReader(handle))
    power_rows, calibration_rows, closure_rows, summary = [], [], [], {}
    angles = [r['angle_deg'] for r in m['records']]
    for part, mask in masks.items():
        pairs = {pair: replicate_spectra(series[x][part], series[y][part], angles)
                 for pair, (x, y) in PAIRS.items()}
        if any(p['status'] != 'available' for p in pairs.values()):
            raise ValueError('Empty partition')
        P = pairs['ab']['P']
        Ns = {pair: spectrum['N'] for pair, spectrum in pairs.items()}
        for k in range(37):
            power_rows.append({'material': material, 'model_id': run, 'structure_id': m['structure_id'],
                               'partition': part, 'abs_k': k, 'P_ab': float(P[k]),
                               **{f'N_{pair}': float(values[k]) for pair, values in Ns.items()},
                               'N_ac_over_ab': ratio(Ns['ac'][k], Ns['ab'][k]),
                               'N_bc_over_ab': ratio(Ns['bc'][k], Ns['ab'][k])})
        calibration = {'material': material, 'model_id': run, 'structure_id': m['structure_id'], 'partition': part}
        for pair, N in Ns.items():
            calibration[f'non_dc_noise_power_{pair}'] = float(N[1:].sum())
        totals = [calibration[f'non_dc_noise_power_{pair}'] for pair in PAIRS]
        calibration['noise_total_max_over_min'] = ratio(max(totals), min(totals))
        calibration['noise_total_relative_spread'] = ratio(max(totals) - min(totals), float(np.mean(totals)))
        for pair in ('ac', 'bc'):
            calibration[f'total_{pair}_over_ab'] = ratio(Ns[pair][1:].sum(), Ns['ab'][1:].sum())
            valid = Ns['ab'][1:36] > 0
            ratios = Ns[pair][1:36][valid] / Ns['ab'][1:36][valid]
            calibration[f'ordinary_bin_ratio_{pair}_median'] = float(np.median(ratios)) if ratios.size else None
            calibration[f'ordinary_bin_ratio_{pair}_min'] = float(ratios.min()) if ratios.size else None
            calibration[f'ordinary_bin_ratio_{pair}_max'] = float(ratios.max()) if ratios.size else None
        calibration['comparison'] = 'descriptive_ratios_only_shared_replicates_no_independent_CI'
        calibration_rows.append(calibration)
        closure = {'material': material, 'model_id': run, 'structure_id': m['structure_id'], 'partition': part}
        for rep in ('a', 'b', 'c'):
            closure[f'closure_error_{rep}'] = float(np.linalg.norm(series[rep][part][72] - series[rep][part][0]))
            closure[f'pseudo_vs_zero_{rep}'] = float(np.linalg.norm(pseudo[mask] - series[rep][part][0]))
        for pair, (x, y) in PAIRS.items():
            closure[f'zero_repeat_difference_{pair}'] = float(np.linalg.norm(series[x][part][0] - series[y][part][0]))
        real_closures = [closure[f'closure_error_{rep}'] for rep in ('a', 'b', 'c')]
        pseudo_differences = [closure[f'pseudo_vs_zero_{rep}'] for rep in ('a', 'b', 'c')]
        repeat_differences = [closure[f'zero_repeat_difference_{pair}'] for pair in PAIRS]
        closure['median_pseudo_over_median_real_closure'] = ratio(np.median(pseudo_differences), np.median(real_closures))
        closure['median_pseudo_over_median_zero_repeat'] = ratio(np.median(pseudo_differences), np.median(repeat_differences))
        closure['pseudo_exactly_matches_all_zero_repeats'] = all(value == 0 for value in pseudo_differences)
        previous = [r for r in old_rows if r['structure_id'] == m['structure_id'] and r['partition'] == part]
        closure['old_short_closure_error'] = next((float(r['noise_floor']) for r in previous if r.get('diagnostic') == 'rotation_closure_error'), None)
        closure['old_short_zero_noise_floor'] = next((float(r['noise_floor']) for r in previous if not r.get('diagnostic')), None)
        closure['old_comparison'] = m['old_comparison'] if previous else 'near_target_not_in_old_benchmark'
        closure_rows.append(closure)
        plot_noise(out / 'figures' / part, f'{material} {run.removeprefix("capacity-scan-")} / {m["structure_id"]} / {part}', P, Ns)
        summary[part] = {'calibration': calibration, 'closure': closure}
    write_csv(out / 'spectra.csv', power_rows)
    write_csv(out / 'noise_calibration.csv', calibration_rows)
    write_csv(out / 'closure_comparison.csv', closure_rows)
    write_csv(out / 'prediction_provenance.csv', provenance)
    save_json(out / 'analysis.json', {'status': 'done', 'raw_prediction_count': len(provenance),
                                     'full_replicates': 3, 'pseudo_inference': True, 'partitions': summary,
                                     'K': None, 'plateau_band': None, 'formal_roughness_metrics_computed': False})
    save_json(out / 'status.json', {'status': 'done', 'raw_predictions': len(provenance), 'figures': 4})
    update_report()
    print(material, run, 'S2 complete; 220 raw predictions retained', flush=True)
    return json.loads((out / 'analysis.json').read_text())


def advance():
    """Only a successfully analyzed pilot may submit the remaining models."""
    pilot_mat, pilot_run, _ = TARGETS[0]
    gate = json.loads((model_root(pilot_mat, pilot_run) / 'analysis.json').read_text())
    if gate['status'] != 'done' or gate['raw_prediction_count'] != 220 or len(gate['partitions']) != 4:
        raise RuntimeError('Pilot did not pass the complete S2 pipeline')
    for material, run, sid in TARGETS[1:]:
        submit_model(material, run, sid)
    update_report()


def update_report():
    directory = ROOT / 'experiments/spectral-smoothness'
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / '.s2-report.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        lines = ['# S2：三重复噪声谱与闭合诊断', '',
                 '更新：' + datetime.now(ZoneInfo('Asia/Shanghai')).isoformat() + '。', '',
                 '按用户调整后的 S2 执行，与 S1 独立，不等待、读取或修改 S1 结果。',
                 '每模型一个结构、一条历史第一大圆、72 个独立角度加 360° 闭合点。',
                 'a/b/c 使用同一输入文件及相同 fp32/seed42 设置，分别为独立 Slurm job/进程。',
                 '独立进程按 a→b→c→pseudo 顺序运行，共享模型专属 S2 JAX cache；缓存不会复用预测。',
                 'pseudo job 仅推理原样复制的 full-0 记录，包含相同 structure_id，所有图字段字节一致。',
                 'NiBr2 G96-long 为试点，只有其 220 个原始预测、四分区分析和图通过后才提交其余模型。', '',
                 '| 材料 | 模型 | 结构 | 状态 | 原始预测 |',
                 '| --- | --- | --- | --- | ---: |']
        completed = []
        for material, run, sid in TARGETS:
            out = model_root(material, run)
            status = json.loads((out / 'status.json').read_text()) if (out / 'status.json').exists() else {'status': 'awaiting_pilot'}
            lines.append(f'| {material} | {run} | {sid} | {status["status"]} | {status.get("raw_predictions", "—")} |')
            if status['status'] == 'done':
                completed.append((material, run, sid))
        lines += ['', '## 输入的逐字段字节检查', '',
                  'input_field_comparison.csv 对全部图字段（含 NPY 序列化头）保存 SHA-256、',
                  '字节一致性、数值最大差与 Frobenius 差。真实闭合的 structure_id 是不同状态标签，',
                  '单独列出；不能据此声称物理输入不同。pseudo 包含相同标签，所有字段必须一致。', '',
                  '| 材料/模型 | 真实 360° 不同字段 | magmom 最大差 | pseudo 全字段一致 |',
                  '| --- | --- | ---: | --- |']
        for material, run, _ in TARGETS:
            path = model_root(material, run) / 'manifest.json'
            if path.exists():
                m = json.loads(path.read_text())
                rows = m['input_comparison']
                different = ', '.join(r['field'] for r in rows if r['comparison'] == '0_vs_real_360' and not r['bytes_equal']) or '无'
                mag = next(r for r in rows if r['field'] == 'magmom' and r['comparison'] == '0_vs_real_360')
                exact = all(r['bytes_equal'] for r in rows if r['comparison'] == '0_vs_pseudo_360')
                lines.append(f'| {material}/{run} | {different} | {mag["max_abs_difference"]:.3e} | {exact} |')
        lines += ['', '## 噪声谱校准', '',
                  'P_ab=(P_a+P_b)/2；N_xy=P(a_x−a_y)/2，均由 evaluation.spectral 计算。',
                  '谱表保留 DC 到第 36 阶，图仅显示 1–36 阶；第 36 阶 Nyquist 只有一个频率 bin。',
                  '每分区 log 图仅含 P_ab、N_ab、N_ac、N_bc。未选择 K、平台区间或计算正式 E/ρ。',
                  '下表是全部非 DC 阶噪声功率比，不是高阶平台估计；逐阶比值也保存在 spectra.csv。',
                  '三对共享重复，并非三个独立噪声估计样本，不据此宣称统计显著性。', '',
                  '| 材料/模型 | 分区 | 总 N_ac/N_ab | 总 N_bc/N_ab | 1–35阶 N_ac/N_ab 范围 | 1–35阶 N_bc/N_ab 范围 |',
                  '| --- | --- | ---: | ---: | --- | --- |']
        def fmt(x):
            return '不可估计' if x is None else f'{x:.3e}'
        closure_lines = ['', '## 闭合、0°重复与旧数值并列', '',
                         '旧 noise_robustness.csv 来自对应 short 模型与旧运行环境；本次为 long，',
                         '仅作历史量级对照，不能把差值归因于本次输入或推理设置。near-target 无旧分区。',
                         '逐重复/逐配对的完整值在 closure_comparison.csv；表中范围跨 a/b/c 或 ab/ac/bc。', '',
                         '| 材料/模型 | 分区 | 闭合 a/b/c 范围 | 0°重复 ab/ac/bc 范围 | pseudo 对 a/b/c 范围 | 旧 short 闭合 | 旧 short 零噪声 |',
                         '| --- | --- | --- | --- | --- | ---: | ---: |']
        for material, run, _ in completed:
            result = json.loads((model_root(material, run) / 'analysis.json').read_text())
            for part, data in result['partitions'].items():
                c = data['calibration']
                ranges = [fmt(c[f'ordinary_bin_ratio_{p}_min']) + '–' + fmt(c[f'ordinary_bin_ratio_{p}_max']) for p in ('ac', 'bc')]
                lines.append('| ' + ' | '.join([f'{material}/{run}', part, fmt(c['total_ac_over_ab']), fmt(c['total_bc_over_ab']), *ranges]) + ' |')
                row = data['closure']
                def extent(prefix, suffixes):
                    values = [row[prefix + suffix] for suffix in suffixes]
                    return fmt(min(values)) + '–' + fmt(max(values))
                closure_lines.append('| ' + ' | '.join([f'{material}/{run}', part,
                    extent('closure_error_', ('a', 'b', 'c')), extent('zero_repeat_difference_', ('ab', 'ac', 'bc')),
                    extent('pseudo_vs_zero_', ('a', 'b', 'c')), fmt(row['old_short_closure_error']), fmt(row['old_short_zero_noise_floor'])]) + ' |')
        lines += closure_lines + ['', '## 原始数据与 A1 复用', '',
                  '每模型 results/<material>/spec-rough-v1-s2/<run_id>/ 保存：', '',
                  '- manifest.json 与 input_field_comparison.csv：源图、checkpoint epoch/hash、路径、运行设置、逐字段比较。',
                  '- jobs/a、jobs/b、jobs/c：三个完整 73 状态的原始 Hamiltonian HDF5、日志、配置与独立提交回执。',
                  '- jobs/pseudo：单独推理逐字节复制的 0° 输入，保留其原始预测。',
                  '- prediction_provenance.csv：所有 220 个预测的路径与 SHA-256，可供 A1 复用，无需再次推理。',
                  '- spectra.csv、noise_calibration.csv、closure_comparison.csv、figures/：三对噪声谱、闭合对照和四分区图。', '',
                  '重复差不识别三次共同的确定性偏差；输入相同也不保证独立进程输出逐字节相同。',
                  '本次只诊断可重复性和闭合误差，不据无差异证明物理光滑，不开展 S3 或修改旧结果。', '']
        path = directory / 's2.md'
        temporary = path.with_suffix('.md.writing')
        temporary.write_text('\n'.join(lines))
        temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('pilot', 'analyze', 'advance', 'report'))
    parser.add_argument('--material', choices=('CrI3', 'NiBr2'))
    parser.add_argument('--model')
    parser.add_argument('--advance', action='store_true')
    args = parser.parse_args()
    if args.command == 'pilot':
        submit_model(*TARGETS[0], pilot=True)
    elif args.command == 'advance':
        advance()
    elif args.command == 'report':
        update_report()
    else:
        if (args.material, args.model) not in [(m, r) for m, r, _ in TARGETS]:
            parser.error('analyze requires a specified S2 model/material')
        try:
            analyze(args.material, args.model)
        except Exception as error:
            save_json(model_root(args.material, args.model) / 'status.json',
                      {'status': 'failed', 'reason': str(error), 'raw_predictions_retained': True})
            update_report()
            raise
        if args.advance:
            advance()


if __name__ == '__main__':
    main()
