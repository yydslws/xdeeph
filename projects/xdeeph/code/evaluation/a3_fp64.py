#!/usr/bin/env python3
"""Isolated fp64 follow-up; retained inputs, models and results are read-only."""
from __future__ import annotations
import argparse
import csv
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import tomllib
import zipfile
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import h5py
import numpy as np
from common.paths import checkpoint_binding, file_sha256, input_path
from evaluation import spectral_jitter as jitter
from evaluation.spectral_s2 import (ROOT, PYTHON, RUNTIME_PYTHON, DEEPh, batch_script,
    submit_script, save_json, write_csv, write_graph, output_index)
from evaluation.directional_benchmark_inputs import read_npy, to_cartesian, from_cartesian, rotate_in_plane
from evaluation.smoothness import noise_source as ns
from evaluation.smoothness import score
from evaluation.smoothness.infer import config_text

SCRIPT = Path(__file__).resolve()
CONTROL = ROOT/'control/a3-fp64-20261009'
MICRO = ROOT/'results/NiBr2/s2-jitter-n3-fp64-v1'/jitter.MODEL/'256'
SUMMARY = ROOT/'results/summaries/se-taylor-v1-fp64'
PROTOCOL = 'se-taylor-v1-fp64'
CENTERS = (0, 90, 200, 20, 10, 185)


def read(path):
    return json.loads(Path(path).read_text())


def rows(path):
    with Path(path).open() as h:
        return list(csv.DictReader(h))


def protect(paths):
    path = CONTROL/'protected-hashes.json'
    saved = read(path) if path.exists() else {}
    for source in paths:
        source = Path(source)
        digest = file_sha256(source)
        if str(source) in saved and saved[str(source)] != digest:
            raise ValueError(f'Protected source changed: {source}')
        saved[str(source)] = digest
    save_json(path, saved)


def verify():
    for path, digest in read(CONTROL/'protected-hashes.json').items():
        if file_sha256(path) != digest:
            raise ValueError(f'Protected source changed: {path}')
    return {'protected_files': len(read(CONTROL/'protected-hashes.json')), 'unchanged': True}


def job_script(directory, name, command, cache, gpu=True):
    text = batch_script(directory, name, command, cache=cache, gpu=gpu)
    text = text.replace(f':${ROOT}/code', f':{ROOT}/code')
    text = text.replace('set -euo pipefail\n', 'set -euo pipefail\nexport JAX_ENABLE_X64=1\nexport OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4\n')
    if not gpu:
        text = text.replace('export PYTHONPATH=', 'export CUDA_VISIBLE_DEVICES="" JAX_PLATFORMS=cpu\nexport PYTHONPATH=')
    path = directory/'submit.sh'
    path.write_text(text)
    return path


def infer_config(directory, material, run, model, graph, dataset):
    inputs = directory/'inputs'
    inputs.mkdir(parents=True, exist_ok=True)
    (inputs/'graph').symlink_to(Path(graph).parent, target_is_directory=True)
    config = directory/'config.toml'
    config.write_text(config_text(material, run, 'N3', directory/'outputs', Path(model),
        inputs_dir=inputs, dataset=dataset).replace('float_type = "fp32"', 'float_type = "fp64"'))
    parsed = tomllib.loads(config.read_text())
    assert parsed['data']['dataloader']['batch_size'] == 1
    assert parsed['system']['float_type'] == 'fp64'
    check = subprocess.run([DEEPh, 'infer', '--dry-run', str(config)], capture_output=True, text=True)
    (directory/'preflight.log').write_text(check.stdout+check.stderr)
    if check.returncode:
        raise RuntimeError(f'Preflight failed: {directory}')
    return config


def micro_submit():
    if (MICRO/'submission.json').exists():
        return read(MICRO/'submission.json')
    base = jitter.source_manifest()
    protect([ROOT/'HANDOFF.md', jitter.SCRIPT, jitter.SOURCE/'manifest.json',
        jitter.OUT/'manifest.json', jitter.OUT/'submission.json', jitter.REPORT,
        ROOT/'control/spec-rough-v1-s3/submission.json'])
    records, moments, audit = [], [], []
    graph = MICRO/'inputs/micro/graph/NiBr2-jitter-n3-fp64.infer-HSwithM.memory.npz'
    with zipfile.ZipFile(base['graph']) as z:
        original = read_npy(z, '0:magmom.npy')
        vectors = to_cartesian(original)
        for theta in CENTERS:
            for delta in jitter.DELTAS:
                pair = []
                for sign in (-1, 1):
                    changed = vectors.copy()
                    changed[base['target_index']] = rotate_in_plane(vectors[base['target_index']], np.asarray(base['tangent_1']), theta+sign*delta)
                    converted = from_cartesian(original, changed)
                    moment = original.copy()
                    moment[base['target_index'], 2:4] = converted[base['target_index'], 2:4]
                    assert np.array_equal(moment[:, 1], original[:, 1])
                    assert np.array_equal(np.delete(moment, base['target_index'], 0), np.delete(original, base['target_index'], 0))
                    moments.append(moment)
                    pair.append(to_cartesian(moment)[base['target_index']])
                    records.append({'state_id': f'256__micro-t{theta}-d{delta:g}-s{sign:+d}', 'theta_deg': theta,
                        'delta_deg': delta, 'sign': sign, 'angle_deg': theta+sign*delta})
                sep = float(np.rad2deg(np.arctan2(np.linalg.norm(np.cross(*pair)), np.dot(*pair))))
                assert sep > 0
                audit.append({'theta_deg': theta, 'delta_deg': delta, 'requested_separation_deg': 2*delta,
                    'serialized_separation_deg': sep, 'magmom_dtype': str(original.dtype)})
        write_graph(graph, z, 0, records, moments)
    protect([Path(base['graph']), Path(base['runtime_model_path'])/'train.toml'])
    save_json(MICRO/'manifest.json', {'protocol_id': 's2-jitter-n3-fp64-v1', 'source': base,
        'micro_graph': str(graph), 'micro_graph_sha256': file_sha256(graph), 'records': records,
        'centers_deg': CENTERS, 'repeats': 1, 'batch_size': 1, 'float_type': 'fp64', 'JAX_ENABLE_X64': 1})
    write_csv(MICRO/'input-audit.csv', audit)
    configs = {}
    for name, path, dataset in [('micro', graph, 'NiBr2-jitter-n3-fp64'),
        ('full', Path(base['graph']), base['dataset_name'])]:
        directory = MICRO/'jobs'/name
        configs[name] = infer_config(directory, 'NiBr2', jitter.MODEL, base['runtime_model_path'], path, dataset)
    subprocess.run(['scancel', '16473', '16475', '16477', '16479'], check=True)
    receipt = {'cancelled_chain': ['16473','16475','16477','16479'], 'jobs': {}}
    previous = None
    for name in ('micro', 'full'):
        directory = configs[name].parent
        command = shlex.join([RUNTIME_PYTHON, str(ns.SCRIPT), 'infer', '--config', str(configs[name]), '--receipt', str(directory/'runtime.json')])
        script = job_script(directory, 'jitter-N3-'+name, command, MICRO/'jax-cache')
        dependency = 'afterok:'+previous if previous else None
        previous = submit_script(script, dependency)
        receipt['jobs'][name] = {'job_id': previous, 'dependency': dependency, 'states': 48 if name=='micro' else 73}
        save_json(MICRO/'submission.json', receipt)
    directory = MICRO/'analysis-job'
    directory.mkdir()
    script = job_script(directory, 'jitter-N3-analysis', shlex.join([PYTHON, str(SCRIPT), 'micro-analyze']), None, False)
    receipt['analysis_job_id'] = submit_script(script, 'afterok:'+previous)
    save_json(MICRO/'submission.json', receipt)
    return receipt


def cancel_s3():
    path = CONTROL/'s3b-cancellation.json'
    if path.exists():
        return read(path)
    s3 = read(ROOT/'control/spec-rough-v1-s3/submission.json')
    ids = [r['job_id'] for r in s3['jobs'].values()]+[s3['analysis_job_id']]
    assert len(ids)==34 and len(set(ids))==34
    before = subprocess.check_output(['squeue', '-h', '-j', ','.join(ids), '-o', '%i|%T|%r'], text=True)
    active = [line.split('|')[0] for line in before.splitlines()]
    assert len(active)==34 and all('|PENDING|JobHeldUser' in line for line in before.splitlines())
    protect([Path(r['script']) for r in s3['jobs'].values()])
    subprocess.run(['scancel', *ids], check=True)
    receipt = {'fp32_inference_jobs_cancelled': 33, 'summary_jobs_cancelled': 1, 'ids': ids,
        'state_before': before, 'resubmitted': False, 'inputs_and_scripts_preserved': True}
    save_json(path, receipt)
    return receipt


def micro_analyze():
    m = read(MICRO/'manifest.json')
    base = m['source']
    geometry = jitter.graph_geometry(Path(m['micro_graph']))
    index = output_index(MICRO/'jobs/micro', [r['state_id'] for r in m['records']])
    values, provenance, layout = [], [], None
    for record in m['records']:
        path = index[record['state_id']]
        value, layout = jitter.read_packed(path, geometry, reference=layout, precision='fp64')
        values.append(value)
        provenance.append({'state_id': record['state_id'], 'path': str(path), 'sha256': file_sha256(path), 'dtype': str(value.dtype)})
    values = np.stack(values)
    positions = jitter.packed_partition_positions(geometry, base['target_index'], layout)
    result = []
    for theta in CENTERS:
        for delta in jitter.DELTAS:
            inds = {r['sign']: i for i,r in enumerate(m['records']) if r['theta_deg']==theta and r['delta_deg']==delta}
            for part, where in positions.items():
                norm = float(np.linalg.norm(values[inds[1],where]-values[inds[-1],where]))
                result.append({'theta_deg': theta, 'delta_deg': delta, 'partition': part,
                    'difference_norm': norm, 'difference_per_2delta': norm/(2*delta), 'repeat_noise': None})
    write_csv(MICRO/'micro-response.csv', result)
    index = output_index(MICRO/'jobs/full', [r['state_id'] for r in base['records']])
    full = []
    for record in base['records']:
        path = index[record['state_id']]
        value,_ = jitter.read_packed(path, geometry, reference=layout, precision='fp64')
        full.append(value)
        provenance.append({'state_id': record['state_id'], 'path': str(path), 'sha256': file_sha256(path), 'dtype': str(value.dtype)})
    full = np.stack(full)
    comparison = {}
    old = read(jitter.OUT/'cpu/summary.json')['partitions']
    for part,where in positions.items():
        spec = jitter.power_spectrum(full[:,where], np.arange(73)*5)
        high = float(spec['power'][20:].sum())
        comparison[part] = {'high_P_fp64': high, 'high_P_fp32': old[part]['high_P'],
            'fp64_over_fp32': high/old[part]['high_P'], 'repeat_noise_fp64': None}
    write_csv(MICRO/'prediction-provenance.csv', provenance)
    for name in ('micro','full'):
        assert read(MICRO/'jobs'/name/'runtime.json')['jax_enable_x64'] is True
    done = {'status': 'done', 'micro_states': 48, 'micro_repeats': 1, 'full_states': 73,
        'precision': 'complex128', 'high_power': comparison, 'protection': verify()}
    save_json(MICRO/'analysis.json', done)
    return done


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=['micro-submit','cancel-s3','micro-analyze'])
    args = parser.parse_args()
    print(json.dumps({'micro-submit': micro_submit, 'cancel-s3': cancel_s3,
        'micro-analyze': micro_analyze}[args.action](), indent=2))
