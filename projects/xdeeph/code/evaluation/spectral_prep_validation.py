"""Synthetic end-to-end S4/S5 preparation acceptance and read-only S2 validation."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import zipfile

import h5py
import numpy as np
from common.paths import file_sha256
from evaluation import spectral_s4 as s4, spectral_s5 as s5
from evaluation.directional_benchmark_inputs import npy_bytes
from evaluation.spectral.inputs import write_great_circle


def synthetic_curves(root, *, amplitude=.2, noise=.01, empty_hopping=False):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    source = root / 'source.npz'
    keys = np.array([[0, 0, 0, 0, 0], [0, 0, 0, 1, 1], [0, 0, 0, 0, 1], [0, 0, 0, 1, 0]])
    shape = np.ones((4, 4), bool)
    if empty_hopping:
        shape[2:] = False
    with zipfile.ZipFile(source, 'x') as z:
        z.writestr('__info__:all_structure_id.npy', npy_bytes(np.array([f's{i}__zero-a' for i in range(4)])))
        for i in range(4):
            values = {'structure_id': np.asarray(f's{i}__zero-a'), 'magmom': np.array([[1., 2., 48., 13.], [1., 1.4, 90., 0.]], dtype=np.float32),
                      'x': np.array([24, 53]), 'pos': np.array([[0., 0., 0.], [1., 0., 0.]]),
                      'lattice': np.eye(3), 'edge_index': keys[:, 3:].T, 'edge_key': keys,
                      'edge_attr': np.array([[0.], [0.], [1.], [1.]]), 'shape_mask': shape,
                      'mask': shape, 'label': np.zeros((4, 4), complex), 'unknown_extra': np.array([123.])}
            for name, value in values.items():
                z.writestr(f'{i}:{name}.npy', npy_bytes(value))
    curves, original_hashes = [], []
    for i in range(4):
        for circle in (1, 2):
            directory = root / f's{i}/circle{circle}'
            graph = directory / 'graph.npz'
            geo = write_great_circle(source, graph, i, 0, circle=circle)
            curve = {**geo, 'source_cache': str(source), 'source_sha256': file_sha256(source),
                     'source_index': i, 'structure_id': f's{i}', 'path_id': f'circle{circle}', 'graph': str(graph),
                     'graph_sha256': file_sha256(graph), 'target_index': 0, 'jobs': {}}
            for rep, sign in (('a', 1), ('b', -1)):
                job = directory / 'jobs' / rep
                curve['jobs'][rep] = str(job)
                for record in curve['records']:
                    theta = np.deg2rad(record['angle_deg'])
                    signal = (1+2j)*np.cos(theta) + .3*np.sin(2*theta) + amplitude*np.sin(8*theta) + sign*noise*np.sin(9*theta)
                    path = job / 'outputs/synthetic/dft' / record['state_id'] / 'hamiltonian_pred.h5'
                    path.parent.mkdir(parents=True)
                    entries = np.full(int(shape.sum()), signal, dtype=np.complex128)
                    with h5py.File(path, 'x') as h:
                        h['atom_pairs'] = keys
                        h['entries'] = entries
                        # Empty blocks are represented by zero rows and two columns.
                        h['chunk_shapes'] = np.array([[2, 2] if count else [0, 2] for count in shape.sum(axis=1)])
                        h['chunk_boundaries'] = np.r_[0, np.cumsum(shape.sum(axis=1))]
                    original_hashes.append((str(path), file_sha256(path)))
            curves.append(curve)
    return curves, original_hashes


def synthetic_manifest(model='synthetic', *, stage='short', budget=44000, basis=96, mae=.001, dtr=.02):
    return {'protocol_id': 'spec-rough-v1', 'material': 'CrI3', 'model_id': model,
            'stage': stage, 'budget': budget, 'basis_type': 'gaussian', 'absolute_basis_num': basis,
            'validation_mae': mae, 'dtr': dtr, 'validation_reference_sha256': 'synthetic-only',
            'checkpoint': {'checkpoint_epoch': 1, 'checkpoint_sha256': 'synthetic-only'}}


def validate_s2(output):
    """One real curve can be validated, but never expanded into a formal model grid."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    records = []
    for mat, run, sid in (('NiBr2', 'capacity-scan-gaussian-n96-long', '256'),
                          ('CrI3', 'capacity-scan-gaussian-n160-long', '20_7'),
                          ('NiBr2', 'capacity-scan-gaussian-n160-long', '256')):
        path = s4.ROOT / 'results' / mat / 'spec-rough-v1-s2' / run / 'manifest.json'
        if not path.exists():
            records.append({'material': mat, 'model_id': run, 'status': 'pending_real_data', 'reason': 'S2 manifest not yet available'})
            continue
        manifest = json.loads(path.read_text())
        before = {'manifest': file_sha256(path), 'graph': file_sha256(manifest['graph'])}
        curve = {'structure_id': sid, 'path_id': 'circle1', 'circle': 1,
                 'graph': manifest['graph'], 'graph_sha256': manifest['graph_sha256'],
                 'target_index': manifest['target_index'], 'records': manifest['records'],
                 'jobs': {rep: str(path.parent / 'jobs' / rep) for rep in ('a', 'b')}}
        counts = {rep: len(list((Path(directory) / 'outputs').rglob('hamiltonian_pred.h5'))) for rep, directory in curve['jobs'].items()}
        if counts != {'a': 73, 'b': 73}:
            record = {'material': mat, 'model_id': run, 'status': 'pending_real_data',
                      'reason': '完整独立a/b预测尚未就绪；真实数据验证待完成', 'prediction_counts': counts}
        else:
            rows, powers, raw = s4.read_curve(curve, {'material': mat, 'model_id': run}, K=4, plateau_band=(20, 35))
            local = output / mat / run
            s4.csv_write(local / 'curve-metrics.csv', rows)
            s4.csv_write(local / 'spectra.csv', powers)
            s4.csv_write(local / 'prediction_provenance.csv', raw)
            record = {'material': mat, 'model_id': run, 'status': 'real_curve_validated', 'raw_predictions': len(raw),
                      'formal_aggregate_computed': False, 'formal_S5_run': False,
                      'parameters_are_test_only': True, 'K': 4, 'plateau_band': [20, 35]}
        if before != {'manifest': file_sha256(path), 'graph': file_sha256(manifest['graph'])}:
            raise ValueError('S2 source changed during read-only validation')
        record['source_hashes'] = before
        records.append(record)
    s4.save_json(output / 'validation.json', records)
    return records


def run(output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    high, high_hashes = synthetic_curves(output / 'synthetic-high', amplitude=.2)
    low, low_hashes = synthetic_curves(output / 'synthetic-low', amplitude=0.)
    models = [('synthetic-g96', high, synthetic_manifest('synthetic-g96')),
              ('synthetic-g128', low, synthetic_manifest('synthetic-g128', basis=128, mae=.0008, dtr=.01)),
              ('synthetic-g96-long', high, synthetic_manifest('synthetic-g96-long', stage='long', budget=202000, mae=.0007, dtr=.015))]
    paths = []
    for model, curves, manifest in models:
        directory = output / 's4' / model
        s4.analyze_manifest(manifest, curves, directory, K=4, plateau_band=(20, 35), validation=True)
        paths.append(directory / 'results.csv')
    summary = s5.analyze(paths, output / 's5', validation=True)
    if not all(file_sha256(p) == digest for p, digest in high_hashes + low_hashes):
        raise ValueError('Raw synthetic predictions were modified')
    # CLI checks reject missing/invalid parameters without constructing inputs or submitting anything.
    checks = []
    for args in (['submit', '--material', 'CrI3', '--model', 'any'],
                 ['submit-all', '--K-cri3', '4'],
                 ['analyze', '--material', 'CrI3', '--model', 'any', '--K', '4']):
        proc = subprocess.run([sys.executable, str(s4.SCRIPT)] + args, capture_output=True, text=True)
        if proc.returncode != 2:
            raise ValueError('Missing formal parameters not rejected')
        checks.append({'args': args, 'returncode': proc.returncode})
    real = validate_s2(output / 's2-readonly')
    receipt = {'synthetic_end_to_end': 'passed', 'parameters_are_test_only': True, 'K': 4, 'plateau_band': [20, 35],
               'synthetic_models': len(models), 'synthetic_raw_predictions_retained': len(high_hashes) + len(low_hashes),
               's5': summary, 'cli_required_parameters': checks, 'real_S2': real,
               'inference_executed': False, 'slurm_submitted': False}
    s4.save_json(output / 'acceptance.json', receipt)
    print(json.dumps(receipt, ensure_ascii=False))
    return receipt


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    run(parser.parse_args().output)
