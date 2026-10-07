#!/usr/bin/env python3
"""Two formal checkpoints, one existing circle graph, one onsite matrix element."""
import argparse
import csv
import json
import os
from pathlib import Path
import subprocess
import sys
import tomllib

import numpy as np

PROJECT = Path('/share/lws/projects/xdeeph')
sys.path.insert(0, str(PROJECT / 'code'))
sys.path.insert(0, str(PROJECT / 'code/analysis'))
from common.paths import checkpoint_binding, file_sha256
import plot_rotation_trajectory as rotation
import onsite_circle_model_comparison as circle

OUT = PROJECT / 'results/summaries/basis-size-comparison/onsite-rotation'
PYTHON = Path('/share/lws/environments/deeph-xlafix/bin/python')
DEEPh = PYTHON.parent / 'deeph'
MODELS = {'Gaussian 160': 'capacity-scan-gaussian-n160-long',
          'Bessel 12': 'capacity-scan-bessel-n12-long'}


def save_json(path, value):
    path.write_text(json.dumps(value, indent=2) + '\n')


def source_manifest():
    manifest = rotation.load_manifest()
    assert manifest['orbital_index'] == 11
    assert [manifest['spin_up_index'], manifest['spin_down_index']] == [11, 25]
    assert len(manifest['records']) == 73 and manifest['step_deg'] == 5
    return manifest


def graph_check(graph, manifest):
    """Read the existing graph without creating or changing any input states."""
    with np.load(graph, allow_pickle=False) as data:
        ids = [str(v) for v in data['__info__:all_structure_id']]
        assert ids == [r['state_id'] for r in manifest['records']], 'Circle state IDs differ'
        assert str(data['__info__:dataset_name']) == 'CrI3-magnetic-onsite-circle'
        # The existing generator preserves this metadata from the training graph.
        assert str(data['__info__:graph_type']) in ('HwithM', 'infer-HwithM', 'train-HwithM')
        base = data['0:magmom']
        assert np.array_equal(base, data['72:magmom']), '360° does not return exactly to 0°'
        static_fields = ('lattice', 'x', 'pos', 'edge_index', 'edge_attr', 'edge_key',
                         'label', 'shape_mask', 'mask')
        static = {f: data[f'0:{f}'] for f in static_fields}
        assert int(static['x'][0]) == 24, 'Target is not Cr(0)'
        radius = manifest['moment_magnitude']
        for i, record in enumerate(manifest['records']):
            for field in static_fields:
                assert np.array_equal(data[f'{i}:{field}'], static[field]), (i, field)
            moment = data[f'{i}:magmom']
            assert np.array_equal(moment[1:], base[1:]), 'Non-target moments changed'
            assert np.isclose(moment[0, 1], radius, rtol=1e-6), 'Moment magnitude changed'
            magnitude, theta, phi = moment[0, 1:4]
            theta, phi = np.deg2rad([theta, phi])
            vector = magnitude * np.array([np.sin(theta)*np.cos(phi), np.sin(theta)*np.sin(phi), np.cos(theta)])
            angle = np.deg2rad(record['angle_deg'])
            expected = radius * (np.cos(angle)*np.array(manifest['radial_unit']) +
                                 np.sin(angle)*np.array(manifest['tangent_unit']))
            assert np.allclose(vector, expected, rtol=1e-5, atol=2e-6), (i, 'rotation geometry')


def protect():
    hashes = json.loads((OUT / 'protected-hashes.json').read_text())
    assert all(file_sha256(Path(p)) == h for p, h in hashes.items()), 'Persistent source data changed'


def prepare(graph):
    import tomli_w
    manifest = source_manifest()
    OUT.mkdir(parents=True, exist_ok=True)
    if not graph.is_file():
        save_json(OUT / 'status.json', {'status': 'blocked_missing_existing_graph', 'missing_graph': str(graph)})
        raise FileNotFoundError(f'Existing 73-state graph unavailable: {graph}')
    graph_check(graph, manifest)
    inputs = OUT / 'inputs/graph'
    inputs.mkdir(parents=True, exist_ok=True)
    alias = inputs / 'CrI3-magnetic-onsite-circle.infer-HwithM.memory.npz'
    if alias.is_symlink() or alias.exists():
        assert alias.resolve() == graph.resolve()
    else:
        alias.symlink_to(graph.resolve())
    sys.path.insert(0, str(PROJECT / 'code/tools'))
    import cri3_g160_trajectory as trajectory
    protected = trajectory.protected_hashes()
    protected[str(rotation.MANIFEST)] = file_sha256(rotation.MANIFEST)
    protected[str(graph.resolve())] = file_sha256(graph)
    metadata = {'source_manifest': str(rotation.MANIFEST), 'source_graph': str(graph.resolve()),
                'source_graph_sha256': file_sha256(graph), 'models': {}}
    reconstruction = OUT / 'reconstruction-verification.json'
    if reconstruction.exists():
        metadata['reconstruction'] = json.loads(reconstruction.read_text())
        protected[str(reconstruction)] = file_sha256(reconstruction)
        protected[metadata['reconstruction']['training_graph']] = metadata['reconstruction']['training_graph_sha256']
    circle.BASE = OUT
    for label, run_id in MODELS.items():
        binding = checkpoint_binding('CrI3', run_id)
        model = Path(binding['model_path'])
        epoch = binding['checkpoint_epoch']
        for p in model.rglob('*'):
            if p.is_file():
                protected[str(p)] = file_sha256(p)
        result = PROJECT / f'results/CrI3/se-taylor-v1/{run_id}/results.csv'
        with result.open() as handle:
            formal = next(csv.DictReader(handle))
        work = OUT / run_id
        work.mkdir(exist_ok=True)
        config = tomllib.loads(circle.config(model, work / 'outputs', run_id))
        config['model']['load_model_epoch'] = epoch
        (work / 'infer.toml').write_text(tomli_w.dumps(config))
        metadata['models'][label] = {'run_id': run_id, 'model_path': str(model), 'epoch': epoch,
                                    'MAE': float(formal['val_mae']), 'DTR': float(formal['se_tangent'])}
        subprocess.run([str(DEEPh), 'infer', '--dry-run', str(work / 'infer.toml')], check=True)
    assert np.isclose(metadata['models']['Gaussian 160']['MAE'], 4.743669e-5, rtol=1e-9)
    assert np.isclose(metadata['models']['Bessel 12']['MAE'], 4.807457e-5, rtol=1e-9)
    save_json(OUT / 'provenance.json', metadata)
    save_json(OUT / 'protected-hashes.json', protected)
    manifest['original_graph_path'] = manifest['graph_path']
    manifest['graph_path'] = str(graph.resolve())
    save_json(OUT / 'manifest.json', manifest)
    save_json(OUT / 'status.json', {'status': 'prepared'})


def predictions(run_id, manifest):
    root = OUT / run_id / 'outputs'
    paths = list(root.rglob('hamiltonian_pred.h5'))
    by_id = {p.parent.name: p for p in paths}
    assert len(paths) == len(by_id), 'Ambiguous duplicate predictions'
    expected = {r['state_id'] for r in manifest['records']}
    if set(by_id) != expected:
        raise RuntimeError(f'{run_id}: expected 73 predictions, found {len(by_id)}')
    return by_id


def infer_model(run_id):
    assert run_id in MODELS.values()
    protect()
    save_json(OUT / run_id / 'status.json', {'status': 'running'})
    manifest = source_manifest()
    try:
        predictions(run_id, manifest)
    except RuntimeError:
        # Partial inference is retained; do not overwrite or infer a second execution.
        assert not list((OUT / run_id / 'outputs').glob('*')), 'Partial output exists; inspect before resubmitting'
        subprocess.run([str(DEEPh), 'infer', str(OUT / run_id / 'infer.toml')], check=True)
    predictions(run_id, manifest)
    protect()
    save_json(OUT / run_id / 'status.json', {'status': 'complete', 'predictions': 73})


def draw():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    protect()
    manifest = source_manifest()
    metadata = json.loads((OUT / 'provenance.json').read_text())
    angles = np.array([r['angle_deg'] for r in manifest['records']])
    colors = {'Gaussian 160': '#0072B2', 'Bessel 12': '#D55E00'}
    markers = {'Gaussian 160': 'o', 'Bessel 12': 's'}
    rows, values = [], {}
    for label, run_id in MODELS.items():
        paths = predictions(run_id, manifest)
        values[label] = np.array([rotation.hamiltonian_block(paths[r['state_id']], 0)[11, 25]
                                  for r in manifest['records']])
        assert np.isfinite(values[label]).all()
        for angle, value in zip(angles, values[label]):
            rows.append({'model': run_id, 'angle_deg': int(angle), 'real': float(value.real),
                         'minus_imag': float(-value.imag), 'abs': float(abs(value))})
    with (OUT / 'onsite-rotation.csv').open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=['model', 'angle_deg', 'real', 'minus_imag', 'abs'])
        writer.writeheader()
        writer.writerows(rows)
    plt.rcParams.update({'font.size': 10, 'pdf.fonttype': 42})
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.6))
    fig.subplots_adjust(top=.73, bottom=.17, left=.075, right=.98, wspace=.3)
    for label, value in values.items():
        color = colors[label]
        axes[0].plot(angles, value.real, color=color, lw=1.8)
        axes[0].plot(angles, -value.imag, color=color, lw=1.8, ls='--')
        axes[1].plot(value.real, -value.imag, color=color, lw=1.8, label=label)
        for angle in (0, 90, 180, 270):
            i = int(np.flatnonzero(angles == angle)[0])
            axes[1].scatter(value[i].real, -value[i].imag, s=32, marker=markers[label], color=color, zorder=3)
            offset = (5, 6) if label == 'Gaussian 160' else (5, -13)
            axes[1].annotate(f'{angle}°', (value[i].real, -value[i].imag), xytext=offset,
                             textcoords='offset points', color=color, fontsize=8)
    axes[0].set(xlabel='Magnetic rotation angle θ (degrees)', ylabel='Onsite matrix element (stored units)',
                title='A  Angle response', xlim=(0, 360), xticks=[0, 90, 180, 270, 360])
    axes[0].legend(handles=[Line2D([], [], color=colors[l], label=l) for l in MODELS] +
                   [Line2D([], [], color='.3', label='Re(H↑↓)'),
                    Line2D([], [], color='.3', ls='--', label='−Im(H↑↓)')], fontsize=8, ncol=2)
    axes[1].set(xlabel='Re(H↑↓)', ylabel='−Im(H↑↓)', title='B  Complex-plane trajectory')
    axes[1].set_aspect('equal', adjustable='datalim')
    axes[1].legend(fontsize=8)
    for ax in axes:
        ax.grid(alpha=.2)
    fig.suptitle('CrI3 32_6 · Cr(0) · fixed |m| · onsite H↑↓ = H[11,25]', y=.98, fontsize=12)
    for i, label in enumerate(MODELS):
        spec = metadata['models'][label]
        fig.text(.09 + .47*i, .855, f"{label}: MAE = {spec['MAE']:.6e}\nDTR = {spec['DTR']:.12f}",
                 color=colors[label], fontsize=10)
    fig.text(.075, .045, 'Single-element visualization only; DTR annotations are the existing formal se-taylor-v1 results.',
             fontsize=9, color='.3')
    for extension in ('png', 'pdf'):
        fig.savefig(OUT / f'onsite-rotation.{extension}', dpi=200)
    plt.close(fig)
    notes = ['# Onsite magnetic rotation', '',
             'Two formal long checkpoints on the rebuilt 73-state circle: structure 32_6, Cr atom 0, '
             'fixed |m|, 0–360° at 5° intervals. The existing onsite extraction function reads the 28×28 '
             'block and selects [11,25], orbital_index=11.', '',
             'Panel A shows Re(H_up_down) and −Im(H_up_down); Panel B shows the complex-plane trajectory '
             'with quarter-turn markers. The measured 360° point is retained rather than forced to equal 0°. '
             'Values use the units stored in hamiltonian_pred.h5.', '',
             'MAE and DTR annotations are the unchanged formal results, not metrics recomputed from this element. '
             'This visualization does not establish relative smoothness or replace se-taylor-v1. No PCA, '
             'new smoothness score, training, or HANDOFF update was performed.', '',
             'Source graph/checkpoint identities and hashes are recorded in provenance.json and protected-hashes.json.']
    if 'reconstruction' in metadata:
        notes += ['', 'The circle was regenerated from the current CrI3 HwithM training graph using '
                  'make_onsite_circle.py. Moment magnitude, radial/tangent units, 73 state IDs, fixed |m|, '
                  'static graph fields and exact 0°/360° closure were checked against the old manifest. '
                  'Non-target magnetic moments are preserved exactly; the old manifest is unchanged.']
    (OUT / 'README.md').write_text('\n'.join(notes) + '\n')
    protect()
    save_json(OUT / 'status.json', {'status': 'complete', 'models': 2, 'angles_per_model': 73, 'csv_rows': 146})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('command', choices=('prepare', 'infer', 'plot'))
    parser.add_argument('--graph', type=Path)
    parser.add_argument('--model', choices=list(MODELS.values()))
    args = parser.parse_args()
    if args.command == 'prepare':
        graph = args.graph or Path(source_manifest()['graph_path'])
        prepare(graph)
    elif args.command == 'infer':
        assert args.model
        try:
            infer_model(args.model)
        except BaseException as error:
            save_json(OUT / args.model / 'status.json', {'status': 'failed', 'error': str(error)})
            raise
    else:
        draw()


if __name__ == '__main__':
    main()
