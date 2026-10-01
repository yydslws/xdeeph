#!/share/lws/environments/deeph/bin/python
"""Durable final checks and recovery of only the user-authorized cancelled work."""
import argparse
import collections
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys

from manage import PROJECT, CONTROL, command, digest, file_inventory, phase, read, write, result_copy

sys.path.insert(0, str(PROJECT / 'code'))
from evaluation import v3_gated_evaluation as gated


def gpu_command(args):
    environment = os.environ.copy()
    for name in ('JAX_PLATFORMS', 'JAX_PLATFORM_NAME'):
        environment.pop(name, None)
    result = subprocess.run(args, capture_output=True, text=True, env=environment)
    return {'args': args, 'returncode': result.returncode,
            'stdout': result.stdout, 'stderr': result.stderr,
            'removed_environment': ['JAX_PLATFORMS', 'JAX_PLATFORM_NAME']}


def audit():
    registry = read(PROJECT / 'control/bindings/checkpoints.json')
    verified = {k: r for k, r in registry['models'].items() if r['status'] == 'verified'}
    errors, checked, paths = [], [], {}
    for key, row in verified.items():
        source, target = Path(row['original_retained_path']), Path(row['canonical_target'])
        before, after = file_inventory(source), file_inventory(target)
        if before != after or after != row['full_file_inventory']:
            errors.append({'identity': key, 'issue': 'full_file_inventory_changed'})
        for item in after:
            a, b = (source / item['path']).stat(), (target / item['path']).stat()
            if (a.st_dev, a.st_ino) == (b.st_dev, b.st_ino):
                errors.append({'identity': key, 'issue': 'shared_inode', 'file': item['path']})
        if gated.checkpoint_digest(target / 'model', row['checkpoint_epoch']) != row['checkpoint_sha256']:
            errors.append({'identity': key, 'issue': 'paired_checkpoint_hash_changed'})
        if row['load_verification']['returncode'] != 0:
            errors.append({'identity': key, 'issue': 'load_verification_failed'})
        for model in (source / 'model', target / 'model'):
            paths.setdefault(str(model.resolve()), []).append(key)
        checked.append({'identity': key, 'files': len(after), 'bytes': sum(r['size'] for r in after)})
        print('verified', key, flush=True)
    frozen = []
    for row in read(CONTROL / 'before/frozen-files.json'):
        path = Path(row['path'])
        changed = digest(path) != row['sha256']
        authorized = path.name == 'checkpoint-bindings.json'
        frozen.append({**row, 'changed': changed, 'compatibility_projection': authorized})
        if changed and not authorized:
            errors.append({'path': str(path), 'issue': 'frozen_file_changed'})
    original = read(CONTROL / 'before/prepared.json')
    for name in ('training_directories', 'results_roots'):
        for path in original[name]:
            if not Path(path).exists():
                errors.append({'path': path, 'issue': 'original_path_missing'})
    census = read(CONTROL / 'checkpoint-census.json')
    for row in census['models']:
        identities = paths.get(row['resolved'], [])
        row['canonical_identities'] = identities
        row['verification_status'] = 'verified_source_or_canonical' if identities else row['status']
    write(CONTROL / 'checkpoint-census-verified.json', census)
    additional = read(CONTROL / 'additional-unavailable-records.json')
    result = {'status': 'passed' if not errors else 'failed', 'verified_models': len(verified),
              'verified_by_material': dict(collections.Counter(r['material'] for r in verified.values())),
              'canonical_bytes': sum(r['bytes'] for r in checked), 'models': checked,
              'unavailable_frozen': [k for k, r in registry['models'].items() if r['status'] == 'unavailable'],
              'additional_exclusions': additional, 'exclusion_reasons': dict(collections.Counter(r['reason'] for r in additional)),
              'frozen_files': frozen, 'errors': errors}
    write(CONTROL / 'final-asset-verification.json', result)
    if errors:
        raise RuntimeError(errors)
    print('Asset checks passed:', len(verified), flush=True)


def cancelled_indices(jobs):
    indices = set()
    for job in jobs:
        if job['name'] != gated.JOB_NAME or job.get('cancellation', {}).get('returncode') != 0:
            continue
        for task in job['tasks']:
            suffix = task['id'].split('_', 1)[1].strip('[]').split('%')[0]
            for item in suffix.split(','):
                ends = item.split('-')
                indices.update(range(int(ends[0]), int(ends[-1]) + 1))
    return sorted(indices)


def interrupt():
    if gated.queue():
        raise RuntimeError('Queue must be checked before recording migration interruption')
    jobs = read(CONTROL / 'cancelled-jobs.json')
    indices = cancelled_indices(jobs)
    frozen = gated.plan()
    evidence_path = gated.machine_root() / 'restructure-interruption.json'
    if evidence_path.exists():
        print('Interruption already recorded', flush=True)
        return
    rows = []
    for index in indices:
        record = frozen['records'][index]
        root = gated.model_root(record)
        status = gated.read_json(root / 'status.json', {'status': 'pending', 'stages': {}})
        if status['status'] in {'completed', 'unavailable'}:
            rows.append({'index': index, 'retained_status': status['status']})
            continue
        write(root / 'attempts/pre-restructure/status.json', status)
        interrupted = []
        for name, stage in status.get('stages', {}).items():
            if stage['status'] == 'running':
                stage.update(status='interrupted', reason='user_authorized_structure_migration')
                interrupted.append(name)
        status.update(status='interrupted', interruption_reason='user_authorized_structure_migration')
        write(root / 'status.json', status)
        for kind, profiles in gated.PROFILES.items():
            for profile in profiles:
                directory = root / kind / 'jobs' / record['model_id'] / profile
                output = directory / 'outputs'
                if gated.outputs_complete(root / kind, record['model_id'], profile):
                    continue
                if output.is_symlink():
                    raise RuntimeError(f'Incomplete historical reuse requires review: {output}')
                if output.exists():
                    protected = [p for p in output.rglob('*') if p.name in {'params', 'states', 'variables.json', 'train.toml'} or '.pytree' in p.name]
                    if protected:
                        raise RuntimeError(f'Protected checkpoint inside inference output: {protected}')
                    archive = directory / 'attempts/pre-restructure/outputs'
                    archive.parent.mkdir(parents=True, exist_ok=True)
                    output.rename(archive)
                attempt = directory / 'attempts/restructure-resume/outputs'
                attempt.mkdir(parents=True, exist_ok=True)
                output.parent.mkdir(parents=True, exist_ok=True)
                output.symlink_to(attempt, target_is_directory=True)
        rows.append({'index': index, 'model_id': record['model_id'], 'interrupted_stages': interrupted})
    write(evidence_path, {'plan_sha256': frozen['plan_sha256'], 'indices': indices,
          'cancelled_job_ids': [j['job_id'] for j in jobs if j['name'] == gated.JOB_NAME],
          'reason': 'user_authorized_structure_migration', 'records': rows})
    print('Recorded interruption:', indices, flush=True)


def tests():
    result = subprocess.run(['/share/lws/environments/deeph/bin/python', '-B', '-m', 'unittest',
                             'discover', '-s', 'tests', '-t', '.'], cwd=PROJECT / 'code',
                            capture_output=True, text=True)
    (CONTROL / 'final-tests.log').write_text(result.stdout + result.stderr)
    phase('06-tests', {'returncode': result.returncode, 'log': str(CONTROL / 'final-tests.log')})
    print(result.stdout + result.stderr, flush=True)
    result.check_returncode()


def science():
    path = PROJECT / 'experiments/capacity-scan-20260929/experiment.json'
    original = CONTROL / 'historical-scientific-definitions/capacity-parent-before-state-separation.json'
    if not original.exists():
        shutil.copy2(path, original)
    payload = read(path)
    if not any('job_id' in row or 'path' in row or 'status' in row for row in payload['candidates']):
        print('Scientific state separation already recorded', flush=True)
        return
    removed = []
    for row in payload['candidates']:
        removed.append({'material': row['material'], 'run_id': row['run_id'],
                        **{k: row.pop(k) for k in ('path', 'job_id', 'status') if k in row}})
    write(PROJECT / 'control/bindings/capacity-original-execution.json', removed)
    write(path, payload)
    phase('03-scientific-state-separation', {'removed_execution_fields': removed,
          'scientific_definition': str(path), 'history': str(original)})


def validate_evaluation():
    frozen = gated.plan()
    evidence = read(gated.machine_root() / 'restructure-interruption.json')
    indices = [i for i in evidence['indices'] if gated.read_json(
        gated.model_root(frozen['records'][i]) / 'status.json', {}).get('status') not in {'completed', 'unavailable'}]
    for index in indices:
        record = gated.execution_record(frozen['records'][index])
        gated.verify_mae(record, frozen)
        if digest(Path(record['split_path'])) != record['split_sha256']:
            raise RuntimeError('Frozen split changed')
        for kind in gated.PROFILES:
            gated.verify_inputs(record, kind, frozen)
    gated.validate(indices)
    phase('06-evaluation-preflight', {'status': 'passed', 'indices': indices,
          'plan_sha256': frozen['plan_sha256'], 'no_gpu_inference': True})


def inputs():
    from evaluation.smoothness.infer import preflight_profile
    from evaluation.capacity_metrics import formal_summary
    registry = read(PROJECT / 'control/bindings/checkpoints.json')
    frozen = gated.plan()
    path = PROJECT / 'control/bindings/input-paths.json'
    bindings = read(path) if path.exists() else {'paths': {}}
    equivalence, missing = [], []
    for material in ('CrI3', 'NiBr2'):
        for stage in ('short', 'long'):
            suffix = '-long' if stage == 'long' else ''
            source = PROJECT / 'results' / material / 'evaluations-v3' / ('capacity-scan-20260929' + suffix)
            manifest = read(source / 'manifest.json')
            matched = None
            for row in frozen['records']:
                identity = row['material'] + '/' + row['model_id']
                if row['material'] != material or registry['models'].get(identity, {}).get('status') != 'verified':
                    continue
                root = gated.model_root(row) / 'formal'
                formal = read(root / 'manifest.json')
                if (all(manifest.get(k) == formal.get(k) for k in
                        ('graph_type', 'sigma_m', 'step_multipliers', 'absolute_steps', 'metric_version')) and
                    manifest['structures'] == formal['structures'] and
                    all(manifest['profiles'][p]['records'] == formal['profiles'][p]['records']
                        for p in ('zero', 'perturbations'))):
                    matched = (row, root, formal)
                    break
            if not matched:
                raise RuntimeError(f'No frozen input geometry match: {material}/{stage}')
            row, root, formal = matched
            gated.verify_inputs(row, 'formal', frozen)
            for profile in ('zero', 'perturbations'):
                graph = preflight_profile(formal, material, profile)
                bindings['paths'][manifest['profiles'][profile]['graph_path']] = {
                    'path': str(graph), 'sha256': digest(graph), 'plan_sha256': frozen['plan_sha256'],
                    'verification': 'identical_structure_and_state_records; frozen_input_verification',
                    'recovery_certificate': str(root / 'input-recovery.json') if (root / 'input-recovery.json').exists() else None}
            for raw in (PROJECT / 'results' / material / 'se-taylor-v1').glob('capacity-scan-*'):
                if raw.name.endswith('-long') != (stage == 'long'):
                    continue
                metadata = read(raw / 'canonical-metadata.json')
                metadata['input_bindings'] = {p: bindings['paths'][manifest['profiles'][p]['graph_path']] for p in ('zero', 'perturbations')}
                keys = registry['aliases'].get(material + '/' + raw.name, [])
                metadata['checkpoint_identities'] = keys
                metadata['checkpoint_identity_scope'] = 'explicit_run_binding; historical_prediction_attestation_not_recreated'
                metadata['checkpoint_hashes'] = {key: registry['models'][key]['checkpoint_sha256'] for key in keys}
                write(raw / 'canonical-metadata.json', metadata)
                inputs_dir = raw / 'inputs'
                for profile in ('zero', 'perturbations'):
                    destination = inputs_dir / profile / 'graph'
                    if not destination.exists():
                        destination.parent.mkdir(parents=True, exist_ok=True)
                        destination.symlink_to(Path(metadata['input_bindings'][profile]['path']).parent, target_is_directory=True)
                old_metric, metric = formal_summary(source, raw.name), formal_summary(raw, raw.name)
                fields = ('mean', 'median', 'p90', 'worst', 'worst_structure', 'count')
                if any(old_metric.get(k) != metric.get(k) for k in fields):
                    raise RuntimeError(f'Frozen score projection changed: {material}/{raw.name}')
                equivalence.append({'material': material, 'run_id': raw.name, 'formal_available': bool(metric),
                                    'statistics_equal': True})
                if not (source / 'jobs' / raw.name).exists():
                    missing.append({'material': material, 'run_id': raw.name,
                                    'reason': 'original_capacity_prediction_directory_unavailable_before_restructure'})
    write(path, bindings)
    phase('06-inputs-and-score-equivalence', {'status': 'passed', 'rows': equivalence,
          'missing_historical_predictions': missing, 'frozen_manifests_unchanged': True})


def contracts():
    from lifecycle.experiment_lifecycle import reconcile, write_summary
    definitions = list((PROJECT / 'experiments').glob('*/experiment.json'))
    before = {str(p): digest(p) for p in definitions}
    records = reconcile(PROJECT, plan_benchmarks=False)
    write_summary(PROJECT, records)
    if before != {str(p): digest(p) for p in definitions}:
        raise RuntimeError('Reconcile changed a scientific definition')
    main = read(PROJECT / 'experiments/capacity-scan-20260929/experiment.json')
    expected = {(scope['material'], run) for scope in main['material_scopes'].values() for run in scope['included_runs']}
    actual = {(row['material'], row['run_id']) for row in records if row.get('current_capacity_candidate')}
    if actual != expected:
        raise RuntimeError({'missing_members': sorted(expected - actual), 'unexpected_members': sorted(actual - expected)})
    frozen = gated.plan()
    registry = read(PROJECT / 'control/bindings/checkpoints.json')
    checked, config_changes = [], []
    for row in frozen['records']:
        key = row['material'] + '/' + row['model_id']
        if registry['models'][key]['status'] != 'verified':
            continue
        record = gated.execution_record(row)
        gated.verify_mae(record, frozen)
        for kind, profiles in gated.PROFILES.items():
            gated.verify_inputs(record, kind, frozen)
            for profile in profiles:
                path = gated.config(record, kind, profile)
                if '/home/lws' in path.read_text():
                    raise RuntimeError(f'Runtime fallback remains: {path}')
                old = gated.read_json(gated.model_root(record) / 'preflight.json', {})
                checks = [item for item in old.get('checks', []) if item['kind'] == kind and item['profile'] == profile]
                if not checks or checks[0]['config_sha256'] != digest(path):
                    config_changes.append(row['index'])
        checked.append(key)
        print('Execution identity/input verified', key, flush=True)
    pending = set(read(gated.machine_root() / 'restructure-interruption.json')['indices'])
    changed_pending = sorted(set(config_changes) & pending)
    if changed_pending:
        gated.validate(changed_pending)
    cli_checks = []
    for old, new in (('submit_capacity_scan.py', 'training/submit_capacity_scan.py'),
                     ('submit_capacity_scan_long.py', 'training/submit_capacity_scan_long.py'),
                     ('submit_capacity_smoothness.py', 'evaluation/submit_capacity_smoothness.py'),
                     ('v3_gated_evaluation.py', 'evaluation/v3_gated_evaluation.py'),
                     ('experiment_lifecycle.py', 'lifecycle/experiment_lifecycle.py')):
        outputs = [command(['/share/lws/environments/deeph/bin/python', '-B', str(PROJECT / 'code' / p), '--help'])
                   for p in (old, new)]
        if any(item['returncode'] for item in outputs):
            raise RuntimeError(outputs)
        normalized = [item['stdout'].replace(old, 'ENTRYPOINT').replace(Path(new).name, 'ENTRYPOINT') for item in outputs]
        if normalized[0] != normalized[1]:
            raise RuntimeError(f'Compatibility CLI differs: {old}')
        cli_checks.append({'old': old, 'current': new, 'help_and_parameters_equal': True})
    verified_bindings = [r['training']['checkpoint_identity'] for r in records if r['training'].get('checkpoint_identity')]
    phase('06-contracts', {'status': 'passed', 'scientific_files_unchanged': before,
          'capacity_members': sorted(actual), 'run_records': len(records),
          'canonical_run_bindings': len(verified_bindings), 'frozen_execution_records_checked': checked,
          'regenerated_configs_revalidated': changed_pending, 'compatibility_cli': cli_checks,
          'summaries_rebuilt': True})


def historical_docs():
    for definition in (PROJECT / 'experiments').glob('*/experiment.json'):
        experiment = read(definition)
        if experiment.get('status') != 'historical':
            continue
        result = definition.parent / 'results.md'
        if 'Original run/evaluation evidence remains in place.' not in result.read_text():
            continue
        rows = [read(PROJECT / 'control/runs' / experiment['material'] / (run + '.json'))
                for run in experiment.get('included_runs', [])
                if (PROJECT / 'control/runs' / experiment['material'] / (run + '.json')).is_file()]
        lines = ['# Historical Results: ' + experiment['experiment_id'], '',
                 'This experiment remains historical. Its question and fixed membership are',
                 'retained in experiment.json; original definitions are preserved under',
                 '../../control/restructure/historical-scientific-definitions/.', '',
                 'This is a fixed 2026-10-01 evidence snapshot, not an active submission plan.',
                 'Status comes from retained training evidence and indexed records; an old pending',
                 'record without a live job is not proof that training is currently running.', '',
                 '| Run | Training Evidence Status | Validation MAE | Formal Taylor Residual |',
                 '| --- | --- | --- | --- |']
        for row in rows:
            metric = row.get('evaluation', {}).get('formal_metric', {}).get('directional_taylor_residual')
            lines.append('| ' + ' | '.join(str(v) if v is not None else 'unavailable' for v in
                         (row['run_id'], row['training']['status'], row['validation']['mae'], metric)) + ' |')
        lines += ['', 'Incomplete and missing model evidence remains recorded. Blank metrics do not',
                  'establish smoothness or failure. These rows do not enter the active capacity',
                  'Pareto set and do not establish the current capacity hypothesis. Keep material,',
                  'training budget and historical protocol context when reusing these observations.', '']
        result.write_text('\n'.join(lines))
    phase('05-historical-interpretation', {'status': 'recorded', 'no_new_scientific_conclusion': True})


def all_trained_results():
    from evaluation.smoothness.infer import preflight_profile
    campaign = PROJECT / 'experiments/all-trained-evaluation-20261001'
    machine = PROJECT / 'control/evaluations' / campaign.name
    machine.mkdir(parents=True, exist_ok=True)
    registry = read(PROJECT / 'control/bindings/checkpoints.json')
    path = PROJECT / 'control/bindings/evaluation-paths.json'
    bindings = read(path)
    input_path = PROJECT / 'control/bindings/input-paths.json'
    inputs = read(input_path)
    verified_sources = {}
    frozen = gated.plan()
    for row in frozen['records']:
        key = row['material'] + '/' + row['model_id']
        if registry['models'][key]['status'] == 'verified' and row['material'] not in verified_sources:
            root = gated.model_root(row) / 'formal'
            gated.verify_inputs(row, 'formal', frozen)
            verified_sources[row['material']] = read(root / 'manifest.json')
    for source in campaign.glob('*.json'):
        if source.name not in {'plan.json', 'tasks.json', 'experiment.json', 'summary.json'} and not (machine / source.name).exists():
            shutil.copy2(source, machine / source.name)
    migrated, unavailable = [], []
    for row in read(campaign / 'plan.json')['records']:
        key = row['material'] + '/' + row['model_id']
        binding = registry['models'].get(key, {})
        if binding.get('status') != 'verified':
            unavailable.append(key)
            continue
        source = campaign / row['material'] / 'models' / row['model_id']
        target = PROJECT / 'results' / row['material'] / 'se-taylor-v1' / binding['canonical_run_id'] / 'all-trained-20261001'
        result_copy(source, target)
        state = machine / row['material'] / row['model_id']
        state.mkdir(parents=True, exist_ok=True)
        for name in ('status.json', 'preflight.json', 'inference-preflight.log'):
            if (source / name).is_file() and not (state / name).exists():
                shutil.copy2(source / name, state / name)
        manifest = read(source / 'manifest.json')
        formal = verified_sources[row['material']]
        if (manifest['structures'] != formal['structures'] or
            any(manifest['profiles'][p]['records'] != formal['profiles'][p]['records'] for p in ('zero', 'perturbations')) or
            any(manifest.get(k) != formal.get(k) for k in ('graph_type', 'sigma_m', 'step_multipliers', 'absolute_steps', 'metric_version'))):
            raise RuntimeError(f'All-trained frozen input geometry differs: {key}')
        replacements = []
        for profile in ('zero', 'perturbations'):
            graph = preflight_profile(formal, row['material'], profile)
            original_graph = manifest['profiles'][profile]['graph_path']
            inputs['paths'][original_graph] = {'path': str(graph), 'sha256': digest(graph),
                'verification': 'identical_structure_and_state_records; frozen_input_verification',
                'plan_sha256': frozen['plan_sha256']}
            link = target / 'inputs' / profile / 'graph'
            if link.is_symlink() and not link.exists():
                replacements.append({'derived_alias': str(link), 'old_target': os.readlink(link), 'new_target': str(graph.parent)})
                link.unlink()
            if not link.exists():
                link.parent.mkdir(parents=True, exist_ok=True)
                link.symlink_to(graph.parent, target_is_directory=True)
        write(target / 'canonical-metadata.json', {'experiment_id': campaign.name, 'protocol': 'se-taylor-v1',
              'checkpoint_identity': key, 'checkpoint_sha256': binding['checkpoint_sha256'],
              'verification_scope': binding.get('verification_scope', 'frozen_paired_hash_and_full_source_copy'),
              'historical_source_preserved': str(source), 'derived_input_alias_rebindings': replacements})
        bindings['models'][str(campaign) + '#' + key] = str(target)
        migrated.append(key)
    bindings['campaigns'][str(campaign)] = str(machine)
    write(path, bindings)
    write(input_path, inputs)
    phase('05-all-trained-results', {'migrated': migrated, 'unavailable': unavailable,
          'originals_preserved': True, 'frozen_plan_tasks_unchanged': True, 'no_submission': True})


def unavailable():
    registry_path = PROJECT / 'control/bindings/checkpoints.json'
    registry = read(registry_path)
    campaign = PROJECT / 'experiments/all-trained-evaluation-20261001'
    missing = set(read(CONTROL / 'phases/05-all-trained-results.json')['unavailable'])
    rows = []
    for row in read(campaign / 'plan.json')['records']:
        key = row['material'] + '/' + row['model_id']
        if key not in missing:
            continue
        path = Path(row['model_path'])
        if path.exists():
            raise RuntimeError(f'Unregistered model needs identity review rather than an unavailable label: {path}')
        if key not in registry['models']:
            registry['models'][key] = {**row, 'status': 'unavailable',
                'reason': 'original_frozen_inventory_model_path_missing_no_verified_retained_binding',
                'canonical_target': None, 'verification_scope': 'frozen_inventory_metadata_only_no_frozen_content_hash',
                'frozen_inventory': str(campaign / 'plan.json')}
        for alias in (row['model_id'], row['run_id']):
            entries = registry['aliases'].setdefault(row['material'] + '/' + alias, [])
            if key not in entries:
                entries.append(key)
        rows.append({'identity': key, 'original_path': str(path), 'canonical_status': 'unavailable',
                     'already_registered': key in read(registry_path)['models']})
    write(registry_path, registry)
    write(CONTROL / 'all-inventory-unavailable.json', {'frozen_identities': rows,
          'additional_location_exclusions': read(CONTROL / 'additional-unavailable-records.json'),
          'no_substitution_or_retraining': True})
    print('Unavailable frozen identities:', len(rows), flush=True)


def repair_interruption():
    evidence_path = gated.machine_root() / 'restructure-interruption.json'
    evidence = read(evidence_path)
    previous = read(gated.machine_root() / 'submission.json')
    job_id = previous['job_id']
    if not set(previous['indices']) <= set(evidence['indices']):
        raise RuntimeError('Repair exceeds original cancelled evaluation scope')
    directory = CONTROL / 'recovery-repairs' / job_id
    if directory.exists():
        print('Repair cancellation already recorded', flush=True)
        return
    directory.mkdir(parents=True)
    detail = command(['scontrol', 'show', 'job', '-o', job_id])
    write(directory / 'before-job.json', detail)
    write(directory / 'submission.json', previous)
    frozen = gated.plan()
    for index in previous['indices']:
        root = gated.model_root(frozen['records'][index])
        status = gated.read_json(root / 'status.json', {})
        write(directory / (str(index) + '-status.json'), status)
    if str(PROJECT) in detail['stdout'] and 'JobName=' + gated.JOB_NAME in detail['stdout']:
        cancelled = command(['scancel', job_id])
        write(directory / 'cancellation.json', cancelled)
        if cancelled['returncode']:
            raise RuntimeError(cancelled)
    elif any(job.split('_')[0] == job_id for job, _ in gated.queue()):
        raise RuntimeError('Active repair job identity could not be verified')
    evidence['cancelled_job_ids'].append(job_id)
    evidence.setdefault('repair_history', []).append({'job_id': job_id,
        'reason': 'canonical_parent_symlink_resolution_in_attempt_protection', 'recorded_at': gated.now()})
    write(evidence_path, evidence)
    phase('06-recovery-repair', {'job_id': job_id, 'reason': 'canonical_parent_symlink_resolution_in_attempt_protection',
          'completed_stages_preserved': True, 'same_authorized_indices': evidence['indices']})


def repair_training_environment():
    state_path = PROJECT / 'control/training/cri3-short-retrain-20261001/restoration.json'
    state = read(state_path)
    directory = CONTROL / 'recovery-repairs/training-cpu-environment'
    if (directory / 'repair.json').exists():
        print('Training environment failure already recorded', flush=True)
        return
    manifest = read(PROJECT / 'experiments/cri3-short-retrain-20261001/manifest.json')
    active = gated.queue()
    failures = []
    for model in manifest['models']:
        attempt = state['runs'][model['run_id']]
        job_id = attempt['job_id']
        if any(job.split('_')[0] == job_id or name == model['job_name'] for job, name in active):
            raise RuntimeError('Training retry requires stopped original attempt')
        stderr = Path('/share/lws/slurm') / (model['job_name'] + '-' + job_id + '.err')
        text = stderr.read_text()
        if "Unknown backend: 'gpu' requested" not in text or 'Platforms present are: cpu' not in text:
            raise RuntimeError(f'Unverified training failure: {job_id}')
        site = Path(model['run_dir'])
        payloads = [str(p) for p in (site / 'outputs').rglob('*')
                    if p.name.startswith('epoch_') or p.suffix == '.pytree']
        if payloads:
            raise RuntimeError(f'Training payload requires verified resume: {payloads}')
        if digest(Path(model['config_path'])) != model['config_sha256'] or digest(Path(model['script_path'])) != model['script_sha256']:
            raise RuntimeError('Frozen training inputs changed')
        failures.append({**attempt, 'run_id': model['run_id'], 'stderr': str(stderr),
                         'stderr_sha256': digest(stderr), 'payloads': payloads,
                         'reason': 'cpu_dry_run_environment_exported_to_gpu_job',
                         'recorded_at': gated.now()})
    directory.mkdir(parents=True, exist_ok=True)
    write(directory / 'restoration-before.json', state)
    for failure in failures:
        for suffix in ('err', 'out'):
            path = Path(failure['stderr']).with_suffix('.' + suffix)
            if path.exists():
                shutil.copy2(path, directory / path.name)
        state.setdefault('retry_history', {}).setdefault(failure['run_id'], []).append(failure)
        del state['runs'][failure['run_id']]
    write(directory / 'repair.json', {'failures': failures, 'source_outputs_preserved': True})
    write(state_path, state)
    phase('06-training-environment-repair', {'failures': failures, 'source_outputs_preserved': True})


def restore_training():
    if read(CONTROL / 'final-asset-verification.json')['status'] != 'passed':
        raise RuntimeError('Assets must pass before restoring tasks')
    if read(CONTROL / 'phases/06-tests.json')['returncode']:
        raise RuntimeError('Tests must pass before restoring tasks')
    if read(CONTROL / 'phases/06-contracts.json')['status'] != 'passed':
        raise RuntimeError('Execution contracts must pass before restoring tasks')
    jobs = {j['name']: j for j in read(CONTROL / 'cancelled-jobs.json')}
    manifest = read(PROJECT / 'experiments/cri3-short-retrain-20261001/manifest.json')
    state_path = PROJECT / 'control/training/cri3-short-retrain-20261001/restoration.json'
    state = read(state_path) if state_path.exists() else {'runs': {}}
    queue = gated.queue()
    for model in manifest['models']:
        run_id = model['run_id']
        if run_id in state['runs']:
            print('Retained restoration submission', run_id, flush=True)
            continue
        old = jobs[model['job_name']]
        if old['job_id'] != model['job_id'] or old['cancellation']['returncode']:
            raise RuntimeError('Cancellation identity mismatch')
        if any(name == model['job_name'] for _, name in queue):
            raise RuntimeError(f'Duplicate active training: {run_id}')
        config, script, site = Path(model['config_path']), Path(model['script_path']), Path(model['run_dir'])
        if digest(config) != model['config_sha256'] or digest(script) != model['script_sha256']:
            raise RuntimeError(f'Frozen training config/script changed: {run_id}')
        payloads = list(site.glob('outputs/**/model/params/**/*.pytree')) + list(site.glob('outputs/**/model/params/**/epoch_*'))
        if payloads:
            raise RuntimeError(f'Training checkpoint requires verified resume config: {run_id}')
        target = state_path.parent / run_id
        target.mkdir(parents=True, exist_ok=True)
        check = command(['/share/lws/environments/deeph/bin/deeph', 'train', '--dry-run', str(config)])
        write(target / 'deeph-preflight.json', check)
        if check['returncode']:
            raise RuntimeError(check)
        checked = gpu_command(['sbatch', '--test-only', str(script)])
        write(target / 'slurm-preflight.json', checked)
        if checked['returncode']:
            raise RuntimeError(checked)
        result = gpu_command(['sbatch', '--parsable', str(script)])
        write(target / 'submission-response.json', result)
        if result['returncode']:
            raise RuntimeError(result)
        job_id = result['stdout'].strip().split(';')[0]
        if not job_id.isdigit():
            raise RuntimeError(result)
        state['runs'][run_id] = {'old_job_id': old['job_id'], 'job_id': job_id,
            'run_dir': str(site), 'resume_mode': 'original_pending_run_no_checkpoint',
            'reason': 'restore_user_authorized_cancelled_work', 'submitted_at': gated.now()}
        write(state_path, state)
        from lifecycle.experiment_lifecycle import migrate_row
        run = migrate_row(PROJECT, {'material': 'CrI3', 'run_id': run_id, 'stage': 'short',
             'basis_type': model['basis_type'], 'basis_num': model['basis_num'], 'budget': 44000,
             'job_id': job_id, 'status': 'pending', 'experiment_id': 'cri3-short-retrain-20261001',
             'experiment_type': 'independent_retraining'}, str(PROJECT / 'experiments/cri3-short-retrain-20261001/manifest.json'))
        run['training']['submission_history'] = [model['job_id']] + [r['job_id'] for r in state.get('retry_history', {}).get(run_id, [])] + [job_id]
        run['training']['interruption_reason'] = 'user_authorized_structure_migration'
        write(PROJECT / 'control/runs/CrI3' / (run_id + '.json'), run)
        write(target / 'submission.json', state['runs'][run_id])
        write(target / 'queue-state.json', command(['scontrol', 'show', 'job', '-o', job_id]))
        print(run_id, old['job_id'], '->', job_id, flush=True)
    write(CONTROL / 'restored-training.json', state)


def restore_evaluation():
    for filename, field, expected in (('final-asset-verification.json', 'status', 'passed'),
                                      ('phases/06-tests.json', 'returncode', 0),
                                      ('phases/06-contracts.json', 'status', 'passed'),
                                      ('phases/06-evaluation-preflight.json', 'status', 'passed')):
        if read(CONTROL / filename)[field] != expected:
            raise RuntimeError(f'Recovery blocked by verification: {filename}')
    result = gpu_command(['/share/lws/environments/deeph/bin/python', '-B',
                      str(PROJECT / 'code/evaluation/v3_gated_evaluation.py'), 'submit-rest'])
    write(CONTROL / 'restored-evaluation-response.json', result)
    print(result['stdout'] + result['stderr'], flush=True)
    if result['returncode']:
        raise RuntimeError(result)
    submission = read(gated.machine_root() / 'submission.json')
    cancelled = read(gated.machine_root() / 'restructure-interruption.json')
    if submission['job_id'] in cancelled['cancelled_job_ids']:
        raise RuntimeError('Unfinished evaluation submission was not restored')
    state = command(['scontrol', 'show', 'job', '-o', submission['job_id']])
    write(CONTROL / 'restored-evaluation.json', {'old_job_ids': cancelled['cancelled_job_ids'],
          'submission': submission, 'queue_state': state})
    gated.report()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('audit', 'interrupt', 'tests', 'restore_training', 'restore_evaluation', 'science', 'validate_evaluation', 'inputs', 'contracts', 'historical_docs', 'all_trained_results', 'unavailable', 'repair_interruption', 'repair_training_environment'))
    args = parser.parse_args()
    os.environ.update(TMPDIR=str(PROJECT / 'tmp'), TMP=str(PROJECT / 'tmp'), TEMP=str(PROJECT / 'tmp'),
                      JAX_PLATFORMS='cpu', JAX_ENABLE_COMPILATION_CACHE='false', PYTHONDONTWRITEBYTECODE='1',
                      XDG_CACHE_HOME=str(PROJECT / 'tmp/restructure/cache'), MPLCONFIGDIR=str(PROJECT / 'tmp/restructure/mpl'),
                      OMP_NUM_THREADS='2', OPENBLAS_NUM_THREADS='2')
    globals()[args.action]()
