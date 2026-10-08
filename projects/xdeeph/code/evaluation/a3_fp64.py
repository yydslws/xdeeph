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
from evaluation.fp64_noise_validation import merge_graph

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
    assert len(set(ids))==len(ids)
    before = subprocess.check_output(['squeue', '-h', '-j', ','.join(ids), '-o', '%i|%T|%r'], text=True)
    active = [line.split('|')[0] for line in before.splitlines()]
    assert len(active)==34 and all('|PENDING|JobHeldUser' in line for line in before.splitlines())
    protect([Path(r['script']) for r in s3['jobs'].values()])
    subprocess.run(['scancel', *active], check=True)
    receipt = {'fp32_inference_jobs_cancelled': 33, 'summary_jobs_cancelled': 1, 'ids': active,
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


def a3_submit():
    path = CONTROL/'a3-submission.json'
    if path.exists():
        return read(path)
    plan = []
    for material in ('CrI3', 'NiBr2'):
        source_table = ROOT/'results/summaries/basis-size-comparison'/f'{material}.csv'
        protect([source_table])
        candidates = rows(source_table)
        assert len(candidates)==12
        for row in candidates:
            run = row['run_id']
            assert row['status']=='done' and row['metric_version']=='se-taylor-v1'
            formal = Path(row['manifest_path'])
            m = read(formal)
            binding = checkpoint_binding(material, run)
            model = Path(binding['model_path'])
            if material=='NiBr2' and 'vr_focus_size' not in tomllib.loads((model/'train.toml').read_text())['model']['advanced']:
                model = ROOT/'tmp/runtime-models'/material/f'{run}-model'
                if not model.exists():
                    raise FileNotFoundError(f'Existing runtime adapter required: {model}')
                for kind in ('params','states'):
                    source = Path(binding['model_path'])/kind/'best.pytree'/f'epoch_{binding["checkpoint_epoch"]}'
                    for source_file in source.rglob('*'):
                        if source_file.is_file():
                            assert file_sha256(source_file)==file_sha256(model/source_file.relative_to(binding['model_path']))
            out = ROOT/'results'/material/PROTOCOL/run
            dataset = f'{material}-a3-fp64'
            graph = out/'inputs/combined/graph'/f'{dataset}.infer-{m["graph_type"]}.memory.npz'
            groups = []
            sources = [formal, Path(row['result_path']), formal.parent/'metrics-detail.csv', model/'train.toml']
            for profile in ('zero','perturbations'):
                source = input_path(m['profiles'][profile]['graph_path'])
                sources.append(source)
                records = m['profiles'][profile]['records']
                assert len(records)==(12 if profile=='zero' else 72)
                groups.append((source, [(i,dict(r,profile=profile)) for i,r in enumerate(records)]))
            protect(sources)
            records = merge_graph(graph, groups)
            # Verify the physical graph payloads were copied exactly, including magmom dtype.
            with zipfile.ZipFile(graph) as merged:
                offset = 0
                for source, selected in groups:
                    with zipfile.ZipFile(source) as original:
                        for i, record in selected:
                            for field in [s.split(':',1)[1] for s in original.namelist() if s.startswith(f'{i}:')]:
                                assert original.read(f'{i}:{field}')==merged.read(f'{offset}:{field}')
                            offset += 1
            manifest = {**m, 'metric_version': PROTOCOL, 'source_protocol': 'se-taylor-v1',
                'inference': {'float_type':'fp64','batch_size':1,'JAX_ENABLE_X64':1},
                'formal_manifest': str(formal), 'formal_manifest_sha256': file_sha256(formal),
                'checkpoint': binding, 'runtime_model': str(model), 'combined_graph': str(graph),
                'combined_graph_sha256': file_sha256(graph), 'combined_records': records,
                'formal_row': row, 'scoring_code_sha256': file_sha256(Path(score.__file__))}
            manifest['metric'] = {**m['metric'], 'version': PROTOCOL}
            save_json(out/'manifest.json', manifest)
            directory = out/'jobs'/run/'combined'
            config = infer_config(directory, material, run, model, graph, dataset)
            command = shlex.join([RUNTIME_PYTHON,str(ns.SCRIPT),'infer','--config',str(config),'--receipt',str(directory/'runtime.json')])
            command += '\n'+shlex.join([PYTHON,str(SCRIPT),'a3-score','--material',material,'--run',run])
            script = job_script(directory, f'a3-N3-{material}-{run}', command, out/'jax-cache')
            plan.append({'material':material,'run_id':run,'out':str(out),'script':str(script),'states':84})
    assert len(plan)==24
    save_json(CONTROL/'a3-plan.json', {'protocol_id':PROTOCOL,'models':plan})
    receipt = {'protocol_id':PROTOCOL,'jobs':[]}
    dep = None
    for item in plan:
        job = submit_script(Path(item['script']), dep)
        receipt['jobs'].append({**item,'job_id':job,'dependency':dep})
        save_json(path, receipt)
        print(item['material'],item['run_id'],job,flush=True)
    directory = CONTROL/'a3-summary-job'
    directory.mkdir()
    script = job_script(directory,'a3-N3-summary',shlex.join([PYTHON,str(SCRIPT),'a3-summary']),None,False)
    receipt['summary_job_id'] = submit_script(script,'afterok:'+':'.join(item['job_id'] for item in receipt['jobs']))
    save_json(path,receipt)
    return receipt


def a3_score(material, run):
    out = ROOT/'results'/material/PROTOCOL/run
    m = read(out/'manifest.json')
    assert file_sha256(m['combined_graph'])==m['combined_graph_sha256']
    assert file_sha256(score.__file__)==m['scoring_code_sha256']
    directory = out/'jobs'/run/'combined'
    runtime = read(directory/'runtime.json')
    assert runtime['jax_enable_x64'] is True and runtime['environment']['JAX_ENABLE_X64']=='1'
    index = output_index(directory,[r['state_id'] for r in m['combined_records']])
    provenance = []
    for sid,path in index.items():
        with h5py.File(path) as h:
            assert h['entries'].dtype==np.dtype('complex128')
            assert np.all(np.isfinite(h['entries'][:]))
        provenance.append({'state_id':sid,'path':str(path),'sha256':file_sha256(path),'dtype':'complex128'})
    zero = {r['state_id']:index[r['state_id']] for r in m['profiles']['zero']['records']}
    perturb = {r['state_id']:index[r['state_id']] for r in m['profiles']['perturbations']['records']}
    details, zeros = [], []
    for structure in m['structures']:
        result = score.score_structure(out,m,run,structure['structure_id'],zero,perturb)
        details.extend(result['details'])
        zeros.extend(result['zero_rows'])
    write_csv(out/'metrics-detail.csv',details)
    write_csv(out/'zero-consistency.csv',zeros)
    write_csv(out/'prediction-provenance.csv',provenance)
    tangent = [r for r in details if r['direction'] in ('tangent_1','tangent_2') and r['partition']=='full_canonical']
    assert len(tangent)==8 and len(provenance)==84
    prior = rows(Path(m['formal_manifest']).parent/'metrics-detail.csv')
    prior = {(r['structure_id'],r['direction']):r for r in prior if r['partition']=='full_canonical' and r['direction'] in ('tangent_1','tangent_2')}
    comparison = []
    for r in tangent:
        old = prior[r['structure_id'],r['direction']]
        comparison.append({'material':material,'run_id':run,'structure_id':r['structure_id'],'direction':r['direction'],
            'DTR_fp32':float(old['se']),'DTR_fp64':float(r['se']),'R_fp32':float(old['residual_norm']),
            'R_fp64':float(r['residual_norm']),'R_fp64_over_R_fp32':float(r['residual_norm'])/float(old['residual_norm']),
            'S_fp32':float(old['response_norm']),'S_fp64':float(r['response_norm'])})
    write_csv(out/'fp32-fp64-directions.csv',comparison)
    R32 = float(np.mean([r['R_fp32'] for r in comparison]))
    R64 = float(np.mean([r['R_fp64'] for r in comparison]))
    row = m['formal_row']
    dtr = float(np.mean([float(r['se']) for r in tangent]))
    result = {'material':material,'run_id':run,'basis_type':row['basis_type'],
        'absolute_basis_num':int(row['absolute_basis_num']),'stage':row['stage'],'budget':int(row['budget']),
        'validation_mae':float(row['validation_mae']),'DTR_fp32':float(row['directional_taylor_residual_mean']),
        'DTR_fp64':dtr,'DTR_fp64_over_fp32':dtr/float(row['directional_taylor_residual_mean']),
        'R_mean_fp32':R32,'R_mean_fp64':R64,'R_fp64_over_R_fp32':R64/R32,
        'R_ratio_min':min(r['R_fp64_over_R_fp32'] for r in comparison),
        'R_ratio_max':max(r['R_fp64_over_R_fp32'] for r in comparison),
        'metric_version':PROTOCOL,'status':'done','direction_count':8,'raw_predictions':84}
    write_csv(out/'results.csv',[result])
    save_json(out/'status.json',result)
    return result


def a3_summary():
    plan = read(CONTROL/'a3-plan.json')['models']
    results = [read(Path(item['out'])/'status.json') for item in plan]
    assert len(results)==24 and all(r['status']=='done' for r in results)
    groups = []
    for material in ('CrI3','NiBr2'):
        for stage,budget in (('short',44000),('long',202000)):
            group = [r for r in results if (r['material'],r['stage'],r['budget'])==(material,stage,budget)]
            assert len(group)==6
            group_summary = {'material':material,'stage':stage,'budget':budget}
            for precision in ('fp32','fp64'):
                metric = 'DTR_'+precision
                ranked = sorted(group,key=lambda r:(r[metric],r['run_id']))
                for rank,r in enumerate(ranked,1):
                    r['DTR_rank_'+precision] = rank
                    r['pareto_'+precision] = not any(other['validation_mae']<=r['validation_mae'] and other[metric]<=r[metric]
                        and (other['validation_mae']<r['validation_mae'] or other[metric]<r[metric]) for other in group)
                group_summary['ranking_'+precision] = [label(r) for r in ranked]
                group_summary['pareto_'+precision] = [label(r) for r in group if r['pareto_'+precision]]
            groups.append(group_summary)
    changes = []
    for short in [r for r in results if r['stage']=='short']:
        long = next(r for r in results if r['material']==short['material'] and r['basis_type']==short['basis_type']
            and r['absolute_basis_num']==short['absolute_basis_num'] and r['stage']=='long')
        change = {'material':short['material'],'configuration':label(short),'short_run':short['run_id'],'long_run':long['run_id'],
            'MAE_short':short['validation_mae'],'MAE_long':long['validation_mae'],
            'MAE_change_pct':100*(long['validation_mae']/short['validation_mae']-1)}
        for precision in ('fp32','fp64'):
            change['DTR_short_'+precision]=short['DTR_'+precision]
            change['DTR_long_'+precision]=long['DTR_'+precision]
            change['DTR_change_pct_'+precision]=100*(long['DTR_'+precision]/short['DTR_'+precision]-1)
            change['DTR_improved_'+precision]=long['DTR_'+precision]<short['DTR_'+precision]
        changes.append(change)
    write_csv(SUMMARY/'models.csv',results)
    write_csv(SUMMARY/'short-to-long.csv',changes)
    all_directions = [r for item in plan for r in rows(Path(item['out'])/'fp32-fp64-directions.csv')]
    write_csv(SUMMARY/'directions.csv',all_directions)
    save_json(SUMMARY/'groups.json',groups)
    lines = ['# A3 fp64 DTR comparison','',f'Protocol: `{PROTOCOL}`; inference: N3, batch_size=1, JAX_ENABLE_X64=1.',
        'Original se-taylor-v1 inputs and score_structure are reused; validation MAE is the retained training value.',
        'Ranking/Pareto use all six candidates within material x stage x budget, with no MAE gate.',
        'DTR is the mean of eight normalized residuals. Model R ratio is mean(R_fp64)/mean(R_fp32) over the same eight directions; individual ratios are in directions.csv.','',
        '| Material | Stage / budget | fp32 DTR ranking | fp64 DTR ranking | fp32 Pareto | fp64 Pareto |',
        '|---|---|---|---|---|---|']
    for g in groups:
        lines.append(f'| {g["material"]} | {g["stage"]} / {g["budget"]} | '+ ' | '.join(', '.join(g[k]) for k in ('ranking_fp32','ranking_fp64','pareto_fp32','pareto_fp64'))+' |')
    lines += ['', '| Material | Model | Stage | DTR fp32 | DTR fp64 | R64/R32 |','|---|---|---|---:|---:|---:|']
    for r in results:
        lines.append(f'| {r["material"]} | {label(r)} | {r["stage"]} | {r["DTR_fp32"]:.9g} | {r["DTR_fp64"]:.9g} | {r["R_fp64_over_R_fp32"]:.9g} |')
    lines += ['', '| Material | Pair | MAE change % | fp32 DTR change % | fp64 DTR change % |','|---|---|---:|---:|---:|']
    for r in changes:
        lines.append(f'| {r["material"]} | {r["configuration"]} | {r["MAE_change_pct"]:.4f} | {r["DTR_change_pct_fp32"]:.4f} | {r["DTR_change_pct_fp64"]:.4f} |')
    (SUMMARY/'results.md').write_text('\n'.join(lines)+'\n')
    status = {'status':'done','models':24,'raw_predictions':2016,'groups':groups,
        'fp64_DTR_improved_pairs':sum(r['DTR_improved_fp64'] for r in changes),
        'R_ratio_range':[min(r['R_fp64_over_R_fp32'] for r in results),max(r['R_fp64_over_R_fp32'] for r in results)],
        'protection':verify()}
    save_json(SUMMARY/'status.json',status)
    return status


def label(row):
    return ('G' if row['basis_type']=='gaussian' else 'B')+str(row['absolute_basis_num'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=['micro-submit','cancel-s3','micro-analyze','a3-submit','a3-score','a3-summary'])
    parser.add_argument('--material')
    parser.add_argument('--run')
    args = parser.parse_args()
    print(json.dumps({'micro-submit': micro_submit, 'cancel-s3': cancel_s3,
        'micro-analyze': micro_analyze,'a3-submit':a3_submit,'a3-score':lambda:a3_score(args.material,args.run),
        'a3-summary':a3_summary}[args.action](), indent=2))
