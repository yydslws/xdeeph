#!/usr/bin/env python3
"""Isolated fp64 follow-up; retained inputs, models and results are read-only."""
from __future__ import annotations
import argparse
import csv
import json
import os
from pathlib import Path
import shlex
import shutil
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


def micro_analyze(micro_only=False):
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
    for r in result:
        larger = next((other for other in result if other['theta_deg']==r['theta_deg']
            and other['partition']==r['partition'] and np.isclose(other['delta_deg'],r['delta_deg']*10)),None)
        r['log_slope_to_next_delta'] = (float(np.log10(larger['difference_norm']/r['difference_norm']))
            if larger and larger['difference_norm']>0 and r['difference_norm']>0 else None)
    write_csv(MICRO/'micro-response.csv', result)
    if micro_only:
        return {'status':'micro_complete_full_pending','states':48,'response_rows':len(result),
            'hopping':[r for r in result if r['partition']=='hopping' and r['delta_deg']==1e-4]}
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
    lines = ['# N3 fp64 micro-angle follow-up','',
        'batch_size=1; float_type=fp64; JAX_ENABLE_X64=1. All 121 predictions verified complex128.',
        'Centers: 0, 90, 200, 20, 10, 185 degrees. The repeated request for 200 degrees is deduplicated.',
        'Each center has delta=0.0001, 0.001, 0.01, 0.1 degrees and one prediction for each +/- state.',
        'The original input magmom dtype is retained. Serialized pair separation is recorded in input-audit.csv.',
        'The full circle reuses the exact original 73-point S2 graph. Band 20..36 is the existing diagnostic band.',
        'One inference per state: fp64 repeat noise is unestimated. No spectral protocol parameters are selected.','',
        '| Partition | fp32 high P (a/b/c mean) | fp64 high P (single) | fp64/fp32 |','|---|---:|---:|---:|']
    for part,r in comparison.items():
        lines.append(f'| {part} | {r["high_P_fp32"]:.9g} | {r["high_P_fp64"]:.9g} | {r["fp64_over_fp32"]:.9g} |')
    lines += ['', '| Center (deg) | Partition | Difference at delta=0.0001 | Difference at delta=0.1 |','|---:|---|---:|---:|']
    for theta in CENTERS:
        for part in positions:
            subset = [r for r in result if r['theta_deg']==theta and r['partition']==part]
            lines.append(f'| {theta} | {part} | {subset[0]["difference_norm"]:.9g} | {subset[-1]["difference_norm"]:.9g} |')
    (MICRO/'results.md').write_text('\n'.join(lines)+'\n')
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
            manifest['metric'] = {**m['metric'], 'version': PROTOCOL,
                'comparison_policy':'All six current candidates within material x stage x budget; no MAE gate'}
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


def seed_caches():
    plan = read(CONTROL/'a3-plan.json')['models']
    a1 = read(ROOT/'experiments/a1-noise-source/manifest.json')['models']
    seeded = []
    for item in plan:
        m = read(Path(item['out'])/'manifest.json')
        binding = m['checkpoint']
        match = next((model for model in a1 if model['material']==item['material']
            and model['checkpoint']['basis_type']==binding['basis_type']
            and model['checkpoint']['absolute_basis_num']==binding['absolute_basis_num']),None)
        if match is None:
            continue
        evidence = ROOT/'results'/match['material']/'a1-noise-source-v1'/match['run_id']/'settings/N3/process-00/provenance.json'
        runtime = read(evidence)
        assert runtime['jax_enable_x64'] is True
        source = Path(runtime['jax_cache_dir'])
        destination = Path(item['out'])/'jax-cache'
        if destination.exists():
            raise FileExistsError(f'Cache already initialized: {destination}')
        shutil.copytree(source,destination,copy_function=shutil.copy2)
        seeded.append({'material':item['material'],'run_id':item['run_id'],'source':str(source),
            'destination':str(destination),'policy':'read-only copy; new inference writes only destination'})
    save_json(CONTROL/'cache-seeding.json',seeded)
    return seeded


def paired_caches():
    plan = read(CONTROL/'a3-plan.json')['models']
    changes = []
    for short in plan:
        status = Path(short['out'])/'status.json'
        if not status.exists():
            continue
        result = read(status)
        if result['stage']!='short' or result['status']!='done':
            continue
        long = next(item for item in plan if item['material']==short['material']
            and item['run_id']==short['run_id']+'-long')
        destination = Path(long['out'])/'jax-cache'
        destination.mkdir(exist_ok=True)
        copied = 0
        for source in (Path(short['out'])/'jax-cache').glob('*-cache'):
            target = destination/source.name
            if target.exists():
                continue
            temporary = destination/(source.name+'.a3-copy')
            shutil.copy2(source,temporary)
            try:
                os.link(temporary,target)
                copied += 1
            except FileExistsError:
                pass
            finally:
                temporary.unlink()
        if copied:
            changes.append({'material':short['material'],'short':short['run_id'],'long':long['run_id'],
                'cache_files_copied':copied,'policy':'Only copy missing cache entries from completed new fp64 inference'})
    path = CONTROL/'paired-cache-transfers.json'
    save_json(path,(read(path) if path.exists() else [])+changes)
    return changes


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
            by_mae = sorted(group,key=lambda r:(r['validation_mae'],r['run_id']))
            group_summary['MAE_ranking'] = [label(r) for r in by_mae]
            for rank,r in enumerate(by_mae,1):
                r['MAE_rank'] = rank
            for precision in ('fp32','fp64'):
                metric = 'DTR_'+precision
                ranked = sorted(group,key=lambda r:(r[metric],r['run_id']))
                for rank,r in enumerate(ranked,1):
                    r['DTR_rank_'+precision] = rank
                    r['pareto_'+precision] = not any(other['validation_mae']<=r['validation_mae'] and other[metric]<=r[metric]
                        and (other['validation_mae']<r['validation_mae'] or other[metric]<r[metric]) for other in group)
                group_summary['ranking_'+precision] = [label(r) for r in ranked]
                group_summary['pareto_'+precision] = [label(r) for r in group if r['pareto_'+precision]]
                if precision=='fp32':
                    formal = {r['run_id']:r for r in rows(ROOT/'results/summaries/basis-size-comparison'/f'{material}.csv')}
                    assert all(r['pareto_fp32']==(formal[r['run_id']]['pareto_status']=='pareto') for r in group)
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
        '| Material | Stage / budget | MAE ranking | fp32 DTR ranking | fp64 DTR ranking | fp32 Pareto | fp64 Pareto |',
        '|---|---|---|---|---|---|---|']
    for g in groups:
        lines.append(f'| {g["material"]} | {g["stage"]} / {g["budget"]} | '+ ' | '.join(', '.join(g[k]) for k in ('MAE_ranking','ranking_fp32','ranking_fp64','pareto_fp32','pareto_fp64'))+' |')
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


def coordinates():
    out = SUMMARY/'coordinate-diagnosis'
    source = jitter.source_manifest()
    top = sorted(rows(jitter.OUT/'cpu/edge_power.csv'),key=lambda r:float(r['positive_excess']),reverse=True)[:10]
    packed = np.load(jitter.OUT/'cpu/packed_abc.npy',mmap_mode='r')
    layout = np.load(jitter.OUT/'cpu/layout.npz')
    bounds = layout['boundaries']
    protect([jitter.OUT/'cpu/edge_power.csv',jitter.OUT/'cpu/layout.npz',jitter.OUT/'cpu/prediction_provenance.csv',
        jitter.OUT/'cpu/packed_abc.npy'])
    provenance = rows(jitter.OUT/'cpu/prediction_provenance.csv')
    assert len(provenance)==219
    for record in provenance:
        assert file_sha256(record['path'])==record['sha256']
    angles = np.arange(72)*5
    with zipfile.ZipFile(source['graph']) as z:
        lattice = read_npy(z,'0:lattice.npy').reshape(3,3)
        pos = read_npy(z,'0:pos.npy')
        attrs = read_npy(z,'0:edge_attr.npy')
        keys = read_npy(z,'0:edge_key.npy')
        edges = read_npy(z,'0:edge_index.npy')
        moments = np.stack([to_cartesian(read_npy(z,f'{i}:magmom.npy'))[source['target_index']] for i in range(72)])
    references = {'x':np.eye(3)[0],'y':np.eye(3)[1],'z':np.eye(3)[2],
        'lattice_a':lattice[0],'lattice_b':lattice[1],'lattice_c':lattice[2]}
    def angle(vectors,reference):
        n = np.linalg.norm(reference)
        if n<=1e-12:
            return np.full(len(vectors),np.nan)
        cosine = vectors@reference/(np.linalg.norm(vectors,axis=1)*n)
        return np.rad2deg(np.arccos(np.clip(cosine,-1,1)))
    all_rows, peaks, edge_summary, histogram = [], [], [], []
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes = plt.subplots(5,2,figsize=(14,16),sharex=True)
    for rank,entry in enumerate(top,1):
        edge = int(entry['edge_index'])
        i,j = edges[:,edge]
        bond = pos[j]+keys[edge,:3]@lattice-pos[i]
        assert np.allclose(bond,attrs[edge,1:4],rtol=0,atol=1e-9)
        assert np.isclose(np.linalg.norm(bond),attrs[edge,0],rtol=0,atol=1e-9)
        series = np.asarray(packed[:,:72,bounds[edge]:bounds[edge+1]],dtype=np.complex128)
        coefficients = np.fft.fft(series,axis=1)/72
        orders = np.abs(np.rint(np.fft.fftfreq(72)*72).astype(int))
        coefficients[:,orders<20] = 0
        high = np.fft.ifft(coefficients*72,axis=1)
        amplitude = np.sqrt(np.mean(np.sum(np.abs(high)**2,axis=2),axis=0))
        # Circular local maxima above half the edge's largest high-band norm.
        local = (amplitude>=np.roll(amplitude,1)) & (amplitude>np.roll(amplitude,-1))
        selected = np.flatnonzero(local & (amplitude>=0.5*amplitude.max()))
        if len(selected)==0:
            selected = np.array([int(np.argmax(amplitude))])
        refs = {'bond':bond,**references}
        alignment = {name:angle(moments,ref) for name,ref in refs.items()}
        edge_summary.append({'excess_rank':rank,'edge_index':edge,'atom_i':int(i),'atom_j':int(j),
            'R':entry['R'],'species':entry['species'],'positive_excess':float(entry['positive_excess']),
            'bond_length_A':float(np.linalg.norm(bond)),'bond_vector':bond.tolist(),
            'selected_spike_angles_deg':angles[selected].tolist(),'peak_high_norm':float(amplitude.max())})
        for n,theta in enumerate(angles):
            row = {'excess_rank':rank,'edge_index':edge,'angle_deg':int(theta),
                'selected_spike':bool(n in selected),'high_band_norm':float(amplitude[n]),
                'high_norm_over_edge_max':float(amplitude[n]/amplitude.max()),
                'target_moment_x':float(moments[n,0]),'target_moment_y':float(moments[n,1]),'target_moment_z':float(moments[n,2])}
            for name,values in alignment.items():
                v = values[n]
                row['angle_to_'+name+'_deg'] = float(v) if np.isfinite(v) else None
                row['distance_to_parallel_or_antiparallel_'+name+'_deg'] = float(min(v,180-v)) if np.isfinite(v) else None
            all_rows.append(row)
            if n in selected:
                peaks.append(dict(row))
        ax = axes.ravel()[rank-1]
        ax.plot(angles,amplitude,color='black',lw=1,label='High-band edge norm')
        ax.scatter(angles[selected],amplitude[selected],s=25,color='red',label='Selected maxima')
        ax.set_title(f'#{rank} edge {edge} / {entry["species"]} / R={entry["R"]}')
        ax.set_ylabel('Frobenius norm');ax.grid(alpha=.2)
        twin = ax.twinx()
        for name,color in [('bond','tab:blue'),('x','tab:green'),('z','tab:purple')]:
            twin.plot(angles,np.minimum(alignment[name],180-alignment[name]),ls=':',color=color,lw=1,label=name)
        twin.set_ylim(0,90);twin.set_ylabel('Distance to 0 or 180 (deg)')
        if rank==1:
            ax.legend(loc='upper left',fontsize=7);twin.legend(loc='upper right',fontsize=7)
    for ax in axes[-1]:
        ax.set_xlabel('Circle angle (degrees)')
    for reference in ('bond',*references):
        field = 'angle_to_'+reference+'_deg'
        p = np.array([r[field] for r in peaks if r[field] is not None])
        a = np.array([r[field] for r in all_rows if r[field] is not None])
        for threshold in (1,5,10):
            histogram.append({'reference':reference,'threshold_deg':threshold,
                'spike_count':len(p),'spike_parallel':int(np.count_nonzero(p<=threshold)),
                'spike_antiparallel':int(np.count_nonzero(p>=180-threshold)),
                'all_angle_count':len(a),'all_parallel':int(np.count_nonzero(a<=threshold)),
                'all_antiparallel':int(np.count_nonzero(a>=180-threshold)),
                'spike_min_distance_deg':float(np.minimum(p,180-p).min()) if len(p) else None})
    write_csv(out/'all-angles.csv',all_rows)
    write_csv(out/'spike-angles.csv',peaks)
    requested = [r for r in all_rows if r['angle_deg'] in (10,20,185,200)]
    write_csv(out/'jitter-mentioned-angles.csv',requested)
    write_csv(out/'alignment-counts.csv',histogram)
    save_json(out/'edges.json',edge_summary)
    fig.tight_layout();fig.savefig(out/'angles-and-spikes.png',dpi=160);plt.close(fig)
    lines = ['# Coordinate alignment description','',
        'CPU only; existing NiBr2 G96-long / 256 first-circle fp32 a/b/c data. No new inference.',
        'Ten canonical edges ranked by max(0, sum_k20..36(Pedge-Nedge)); closure point excluded.',
        'Spike selection: circular local maxima of sqrt(mean_repeat(sum_element(abs(high reconstruction)^2))) at >=50% of the edge maximum, on the existing 5-degree grid.',
        'All 720 edge/angle observations are retained. Angles use the actual serialized target moment; bond direction is pos[j]+R@lattice-pos[i], verified against edge_attr.',
        'jitter-mentioned-angles.csv separately lists 10, 20, 185, 200 degrees on every selected edge, regardless of the new local-maximum flag.',
        'Lattice vectors are rows of the stored Cartesian lattice matrix. Zero-length bond angles are undefined.',
        'Counts below describe selected maxima and all grid angles; no mechanism or singularity conclusion is assigned.','',
        '| Excess rank | Edge | Species | Selected angles (deg) |','|---:|---:|---|---|']
    for r in edge_summary:
        lines.append(f'| {r["excess_rank"]} | {r["edge_index"]} | {r["species"]} | '+', '.join(map(str,r['selected_spike_angles_deg']))+' |')
    lines += ['', '| Edge | Circle angle | Bond | x | y | z | Lattice a | Lattice b | Lattice c |',
        '|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for r in peaks:
        values = [r['angle_to_'+name+'_deg'] for name in ('bond','x','y','z','lattice_a','lattice_b','lattice_c')]
        lines.append(f'| {r["edge_index"]} | {r["angle_deg"]} | '+' | '.join(f'{v:.4f}' if v is not None else 'undefined' for v in values)+' |')
    lines += ['', '| Reference | Neighborhood (deg) | Spikes parallel / antiparallel | All angles parallel / antiparallel | Minimum spike distance (deg) |',
        '|---|---:|---|---|---:|']
    for r in histogram:
        lines.append(f'| {r["reference"]} | {r["threshold_deg"]} | {r["spike_parallel"]} / {r["spike_antiparallel"]} of {r["spike_count"]} | {r["all_parallel"]} / {r["all_antiparallel"]} of {r["all_angle_count"]} | {r["spike_min_distance_deg"]} |')
    (out/'results.md').write_text('\n'.join(lines)+'\n')
    status = {'status':'done','cpu_only':True,'edge_count':10,'spike_count':len(peaks),
        'inference_count':0,'grid_spacing_deg':5,'alignment_counts':histogram,'protection':verify()}
    save_json(out/'status.json',status)
    return status


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=['micro-submit','cancel-s3','micro-analyze','micro-details','a3-submit','a3-score','a3-summary','coordinates','seed-caches','paired-caches'])
    parser.add_argument('--material')
    parser.add_argument('--run')
    args = parser.parse_args()
    print(json.dumps({'micro-submit': micro_submit, 'cancel-s3': cancel_s3,
        'micro-analyze': micro_analyze,'micro-details':lambda:micro_analyze(True),'a3-submit':a3_submit,'a3-score':lambda:a3_score(args.material,args.run),
        'a3-summary':a3_summary,'coordinates':coordinates,'seed-caches':seed_caches,'paired-caches':paired_caches}[args.action](), indent=2))
