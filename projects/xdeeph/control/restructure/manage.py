#!/usr/bin/env python3
"""Audited, additive migration helpers. No research asset deletion operations."""

import argparse
import ast
import csv
import hashlib
import json
import os
import re
import shutil
import subprocess
from datetime import datetime, timezone
from pathlib import Path

PROJECT = Path('/share/lws/projects/xdeeph')
CONTROL = PROJECT / 'control/restructure'


def read(path):
    return json.loads(path.read_text())


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n')


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def command(args):
    result = subprocess.run(args, capture_output=True, text=True)
    return {'args': args, 'returncode': result.returncode,
            'stdout': result.stdout, 'stderr': result.stderr}


def phase(name, details):
    write(CONTROL / 'phases' / (name + '.json'),
          {'time': datetime.now(timezone.utc).isoformat(), **details})


def prepare():
    snapshot = CONTROL / 'before'
    if (snapshot / 'prepared.json').exists():
        raise RuntimeError('Preparation already recorded; do not overwrite evidence')
    snapshot.mkdir(parents=True, exist_ok=True)
    shutil.copytree(PROJECT / 'code', snapshot / 'code', symlinks=True,
                    ignore=shutil.ignore_patterns('.git', '__pycache__'))
    shutil.copy2(PROJECT / 'AGENTS.md', snapshot / 'AGENTS.md')
    shutil.copytree(PROJECT / 'control/lifecycle', snapshot / 'lifecycle',
                    symlinks=True, ignore=shutil.ignore_patterns('benchmarks'))
    frozen = []
    for path in (PROJECT / 'experiments').glob('*/*.json'):
        target = snapshot / path.relative_to(PROJECT)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)
        frozen.append({'path': str(path), 'sha256': digest(path)})
    write(snapshot / 'frozen-files.json', frozen)
    write(snapshot / 'git-status.json', command(['git', '-C', str(PROJECT / 'code'), 'status', '--porcelain=v1']))
    queue = command(['squeue', '-u', 'lws', '-h', '-o', '%i|%j|%T'])
    if queue['returncode']:
        raise RuntimeError(queue)
    jobs = {}
    for line in queue['stdout'].splitlines():
        job, name, state = line.split('|', 2)
        parent = job.split('_')[0]
        detail = command(['scontrol', 'show', 'job', '-o', parent])
        if str(PROJECT) not in detail['stdout']:
            continue
        if parent not in jobs:
            jobs[parent] = {'job_id': parent, 'name': name, 'detail': detail, 'tasks': []}
        jobs[parent]['tasks'].append({'id': job, 'state': state})
    write(snapshot / 'jobs.json', {'queue': queue, 'jobs': list(jobs.values())})
    write(snapshot / 'prepared.json', {'time': datetime.now(timezone.utc).isoformat(),
          'training_directories': [str(p) for m in ('CrI3', 'NiBr2')
              for base in (PROJECT / 'runs' / m).iterdir() if base.is_dir()
              for p in base.iterdir() if p.is_dir()],
          'results_roots': [str(p) for p in (PROJECT / 'results').iterdir()]})
    print(json.dumps({'prepared': True, 'jobs': list(jobs)}), flush=True)


def cancel():
    if (CONTROL / 'cancelled-jobs.json').exists():
        raise RuntimeError('Cancellation already recorded')
    jobs = read(CONTROL / 'before/jobs.json')['jobs']
    outcomes = []
    for job in jobs:
        current = command(['scontrol', 'show', 'job', '-o', job['job_id']])
        if str(PROJECT) not in current['stdout']:
            outcomes.append({**job, 'cancellation': 'already_absent'})
            continue
        result = command(['scancel', job['job_id']])
        outcomes.append({**job, 'cancellation': result, 'reason': 'user_authorized_structure_migration'})
        write(CONTROL / 'cancelled-jobs.json', outcomes)
        if result['returncode']:
            raise RuntimeError(result)
    write(CONTROL / 'cancelled-jobs.json', outcomes)
    print(json.dumps({'cancelled': [r['job_id'] for r in outcomes]}), flush=True)


CURRENT = {
    **{name + '.py': 'training/' + name + '.py' for name in (
        'submit_capacity_scan', 'submit_capacity_scan_long', 'submit_bessel_long_runs',
        'submit_v3_long_runs', 'submit_cri3_tangent_long_runs')},
    **{name + '.py': 'evaluation/' + name + '.py' for name in (
        'submit_capacity_smoothness', 'prepare_capacity_evaluation', 'capacity_metrics',
        'capacity_infer_runtime', 'v3_gated_evaluation', 'recover_v3_evaluation',
        'directional_benchmark_inputs', 'directional_benchmark_score',
        'submit_capacity_benchmark_scores')},
    'experiment_lifecycle.py': 'lifecycle/experiment_lifecycle.py',
    'basis_semantics.py': 'common/basis_semantics.py',
    **{name + '.py': 'analysis/' + name + '.py' for name in (
        'analyze_capacity_pareto', 'sync_capacity_benchmark', 'analyze_nibr2_radial_response',
        'plot_radial_onsite_response', 'directional_metric_benchmark', 'directional_benchmark_report')},
    'control/rerun_basis_short_grid.py': 'training/rerun_basis_short_grid.py',
    'control/selected_long_training.py': 'training/selected_long_training.py',
    'experiments/all-trained-evaluation-20261001/evaluate_all.py': 'evaluation/evaluate_all.py',
    **{'smoothness-v3/' + name + '.py': 'evaluation/smoothness/' + name + '.py'
       for name in ('inputs', 'infer', 'score', 'metrics', 'benchmark_score', 'ranking', 'nibr2_tangent_protocol')},
    'control/smoothness-v3/share_smoothness.py': 'evaluation/smoothness/share_smoothness.py',
    'control/smoothness-v3/make_onsite_circle.py': 'evaluation/make_onsite_circle.py',
    'control/plot_rotation_trajectory.py': 'analysis/plot_rotation_trajectory.py',
    'control/onsite_circle_model_comparison.py': 'analysis/onsite_circle_model_comparison.py',
}


def module_name(path):
    return path.removesuffix('.py').replace('/', '.')


def explicit_imports(source, modules):
    """Mechanical import relocation; preserve the rest of each implementation."""
    tree = ast.parse(source)
    lines = source.splitlines(keepends=True)
    for node in reversed(list(ast.walk(tree))):
        if isinstance(node, ast.ImportFrom) and node.level == 0 and node.module in modules:
            start = node.lineno - 1
            lines[start] = lines[start].replace('from ' + node.module + ' import',
                                              'from ' + modules[node.module] + ' import', 1)
        elif isinstance(node, ast.Import) and any(a.name in modules for a in node.names):
            indent = lines[node.lineno - 1][:node.col_offset]
            replacement = []
            for alias in node.names:
                target = modules.get(alias.name, alias.name)
                label = alias.asname or alias.name
                replacement.append(indent + 'import ' + target + ' as ' + label + '\n')
            lines[node.lineno - 1:node.end_lineno] = replacement
    source = ''.join(lines)
    tree = ast.parse(source)
    insertion = 0
    for node in tree.body:
        if isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
            insertion = node.end_lineno
        elif isinstance(node, ast.ImportFrom) and node.module == '__future__':
            insertion = node.end_lineno
        else:
            break
    lines = source.splitlines(keepends=True)
    bootstrap = '\nimport sys as _sys\nfrom pathlib import Path as _Path\nif not __package__:\n    _sys.path.insert(0, str(next(p for p in _Path(__file__).resolve().parents if (p / "common").is_dir())))\n\n'
    lines.insert(insertion, bootstrap)
    return ''.join(lines)


def wrapper(target, code):
    return ('#!/share/lws/environments/deeph/bin/python\n'
            '"""Compatibility entrypoint. Current implementation: ' + target + '."""\n'
            'import importlib\nimport runpy\nimport sys\n'
            'sys.path.insert(0, ' + repr(str(code)) + ')\n'
            'if __name__ == "__main__":\n'
            '    runpy.run_module(' + repr(target) + ', run_name="__main__")\n'
            'else:\n'
            '    sys.modules[__name__] = importlib.import_module(' + repr(target) + ')\n')


def layout():
    code = PROJECT / 'code'
    if (CONTROL / 'code-path-map.json').exists():
        raise RuntimeError('Layout already migrated')
    for package in ('training', 'evaluation', 'evaluation/smoothness', 'lifecycle', 'analysis', 'common', 'tests'):
        directory = code / package
        directory.mkdir(parents=True, exist_ok=True)
        (directory / '__init__.py').write_text('')
    # Preserve every original source/protocol; only code, never model containers.
    archive = code / 'legacy/implementation-snapshots'
    shutil.copytree(CONTROL / 'before/code', archive, symlinks=True,
                    ignore=shutil.ignore_patterns('CrI3', 'NiBr2', 'legacy', '__pycache__'))
    modules = {Path(k).stem: module_name(v) for k, v in CURRENT.items()
               if '/' not in k or k.startswith('control/')}
    modules.update({name: 'evaluation.smoothness.' + name
                    for name in ('inputs', 'infer', 'score', 'metrics', 'benchmark_score', 'ranking')})
    mapping = []
    for old, new in CURRENT.items():
        source = PROJECT / old if old.startswith('experiments/') else code / old
        if not source.exists():
            continue
        destination = code / new
        text = explicit_imports(source.read_text(), modules)
        destination.write_text(text)
        source.write_text(wrapper(module_name(new), code))
        mapping.append({'old': str(source), 'current': str(destination), 'original_sha256': digest(
            CONTROL / 'before/code' / old) if not old.startswith('experiments/') else None})
    # Converge duplicate paths to the selected implementation, never another copy.
    for directory in (code, code / 'control/smoothness-v3'):
        for name in ('score', 'metrics', 'inputs', 'infer', 'benchmark_score', 'ranking'):
            old = directory / (name + '.py')
            if old.exists():
                old.write_text(wrapper('evaluation.smoothness.' + name, code))
    testmap = {**modules}
    suites = [(code, code / 'tests/current', None),
              (code / 'smoothness-v3', code / 'tests/smoothness',
               {'test_inputs.py', 'test_infer.py', 'test_metrics.py', 'test_benchmark_score.py', 'test_ranking.py'}),
              (code / 'control/smoothness-v3', code / 'tests/capacity_protocol',
               {'test_inputs.py', 'test_infer.py', 'test_metrics.py', 'test_score.py'})]
    for source_dir, target_dir, keep in suites:
        target_dir.mkdir(parents=True, exist_ok=True)
        (target_dir / '__init__.py').write_text('')
        for source in source_dir.glob('test_*.py'):
            if keep is not None and source.name not in keep:
                continue
            if source.name == 'test_submit_directional_benchmark.py':
                continue
            target = target_dir / source.name
            target.write_text(explicit_imports(source.read_text(), testmap))
    archive_methods = PROJECT / 'methods/directional_smoothness/archive'
    archive_methods.mkdir(parents=True, exist_ok=True)
    for source in (code / 'smoothness_design.md',
                   code / 'control/smoothness-v3/NIBR2_TANGENT_5_10_20_PROTOCOL.md',
                   code / 'control/smoothness-v3/NIBR2_TANGENT_SHARE_README.md'):
        shutil.copy2(source, archive_methods / source.name)
    write(CONTROL / 'code-path-map.json', mapping)
    phase('02-code-layout', {'status': 'implemented_pending_tests', 'current_files': len(mapping),
          'legacy_basis_reason': 'old multiplicative sweep generation; not used by capacity share controller',
          'legacy_benchmark_reason': 'v2 runtime and historical phase-1 aliases'})
    print(json.dumps({'current_files': len(mapping)}), flush=True)


def experiments():
    main = PROJECT / 'experiments/capacity-scan-20260929'
    if (main / 'experiment.json').exists():
        raise RuntimeError('Scientific definitions already migrated')
    scopes = {}
    aliases = {}
    scientific_keys = {'schema_version', 'experiment_id', 'experiment_name', 'name',
        'material', 'experiment_type', 'hypothesis', 'controlled_variables',
        'changed_variables', 'changed_variable', 'stage', 'run_type', 'included_runs',
        'historical_runs', 'created_at'}
    for path in (PROJECT / 'control/lifecycle/experiments').glob('*/experiment.json'):
        original = read(path)
        identity = original['experiment_id']
        definition = {k: v for k, v in original.items() if k in scientific_keys}
        machine = {k: v for k, v in original.items() if k not in scientific_keys}
        write(PROJECT / 'control/reconcile/experiments' / identity / 'state.json', machine)
        if 'capacity-scan' in identity:
            scopes[identity] = {'material': original['material'],
                'included_runs': original.get('included_runs', []),
                'historical_runs': original.get('historical_runs', []), 'stage': 'mixed'}
            aliases[identity] = 'capacity-scan-20260929'
            target = main / 'experiment.json'
        else:
            target = PROJECT / 'experiments' / identity / 'experiment.json'
            definition['status'] = 'historical'
            definition['completion_status'] = 'see_original_run_records'
            definition['interpretation_path'] = str(target.with_name('results.md'))
            write(target, definition)
        retained = CONTROL / 'historical-scientific-definitions' / identity / 'experiment.json'
        retained.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(path), retained)
        path.symlink_to(target)
    manifest = read(main / 'manifest.json')
    definition = {'schema_version': 'xdeeph-scientific-experiment-v1',
        'experiment_id': 'capacity-scan-20260929', 'status': 'active_main',
        'experiment_type': 'basis_capacity_scan',
        'research_question': 'How radial basis capacity affects Hamiltonian MAE and fixed-|m| directional smoothness',
        'hypothesis': 'Increasing basis capacity may improve Hamiltonian MAE but excessive capacity may weaken directional smoothness; an accuracy-smoothness Pareto balance may exist.',
        'controlled_variables': ['backbone within material', 'optimizer', 'batch', 'blocks', 'seed', 'training budget within stage'],
        'changed_variables': ['basis_type', 'absolute_basis_num'],
        'absolute_basis_grid': {'gaussian': [96, 128, 160], 'bessel': [12, 16, 20]},
        'formal_protocol': 'se-taylor-v1', 'auxiliary_protocol': 'directional-response-v1',
        'formal_objectives': ['validation_mae', 'directional_taylor_residual_mean'],
        'material_scopes': scopes, 'execution_manifest': str(main / 'manifest.json'),
        'candidates': manifest.get('candidates', []),
        'interpretation_path': str(main / 'results.md')}
    write(main / 'experiment.json', definition)
    write(PROJECT / 'control/bindings/experiment-id-aliases.json', aliases)
    for material in ('CrI3', 'NiBr2'):
        source = PROJECT / 'control/lifecycle/runs' / material
        target = PROJECT / 'control/runs' / material
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(source), target)
        source.symlink_to(target)
    for name in ('bindings', 'locks', 'reconcile'):
        (PROJECT / 'control' / name).mkdir(exist_ok=True)
    for directory in (PROJECT / 'experiments').iterdir():
        if not directory.is_dir():
            continue
        path = directory / 'experiment.json'
        if not path.exists():
            write(path, {'schema_version': 'xdeeph-scientific-experiment-v1',
                'experiment_id': directory.name, 'status': 'supporting',
                'kind': 'independent_retraining' if 'retrain' in directory.name else 'evaluation_campaign',
                'formal_protocol': 'se-taylor-v1',
                'frozen_plans': [str(p) for p in directory.glob('*plan*.json')],
                'interpretation_path': str(directory / 'results.md')})
        if not (directory / 'README.md').exists():
            record = read(path)
            (directory / 'README.md').write_text(
                '# ' + directory.name + '\n\nStatus: ' + record.get('status', 'historical') +
                '\n\nScientific definition: experiment.json. Original hypotheses and run membership\n'
                'are retained there; frozen plans/manifests preserve execution scope.\n'
                'Current directional smoothness uses methods/directional_smoothness/CURRENT.md.\n'
                'See results.md for interpretation and limitations.\n')
        if not (directory / 'results.md').exists():
            (directory / 'results.md').write_text(
                '# Results: ' + directory.name + '\n\nOriginal run/evaluation evidence remains in place.\n'
                'Machine status is recorded under control/runs and control/reconcile; generated\n'
                'tables are under results/summaries. Historical conclusions must retain their\n'
                'original protocol and budget context. No new scientific conclusion is inferred\n'
                'from this structural migration. Next: inspect the preserved experiment scope\n'
                'and verified raw results before making a quantitative claim.\n')
    phase('03-experiments', {'status': 'implemented', 'scientific_root': str(PROJECT / 'experiments'),
          'aliases': aliases, 'historical_definitions_preserved': True})
    print(json.dumps({'scopes': list(scopes), 'aliases': aliases}), flush=True)


def file_inventory(root):
    return [{'path': str(p.relative_to(root)), 'size': p.stat().st_size, 'sha256': digest(p)}
            for p in sorted(root.rglob('*')) if p.is_file()]


def checkpoints():
    import sys
    sys.path.insert(0, str(PROJECT / 'code'))
    from evaluation.v3_gated_evaluation import checkpoint_digest
    campaign = PROJECT / 'experiments/v3-gated-evaluation-20261001'
    frozen = read(campaign / 'plan.json')
    old_bindings = read(CONTROL / 'before/experiments/v3-gated-evaluation-20261001/checkpoint-bindings.json')
    census_path = CONTROL / 'checkpoint-census.json'
    if not census_path.exists():
        seen, census, links = set(), [], []
        pending = [PROJECT / name for name in ('runs', 'experiments', 'results', 'tmp', 'legacy', 'code')]
        while pending:
            path = pending.pop()
            try:
                resolved = str(path.resolve())
                if path.is_symlink():
                    links.append({'alias': str(path), 'target': resolved, 'exists': path.exists()})
                if resolved in seen or not path.is_dir():
                    continue
                seen.add(resolved)
                if (path / 'params').is_dir() or (path / 'states').is_dir():
                    params = {p.name for p in (path / 'params/best.pytree').glob('epoch_*') if not p.name.endswith('.orbax-checkpoint-tmp')}
                    states = {p.name for p in (path / 'states/best.pytree').glob('epoch_*') if not p.name.endswith('.orbax-checkpoint-tmp')}
                    complete = bool(params & states) and (path / 'train.toml').is_file() and (path / 'variables.json').is_file()
                    census.append({'path': str(path), 'resolved': resolved, 'paired_epochs': sorted(params & states),
                        'status': 'complete_unverified' if complete else 'incomplete_protected',
                        'params_epochs': sorted(params), 'states_epochs': sorted(states)})
                    continue
                pending.extend(p for p in path.iterdir() if p.is_dir() and p.name not in
                    {'.git', '__pycache__', '.jax_jit_cache', 'implementation-snapshots'})
            except (OSError, RuntimeError) as error:
                census.append({'path': str(path), 'status': 'inspection_error_protected', 'error': str(error)})
        write(census_path, {'models': census, 'symlinks': links,
                          'no_assets_removed': True, 'frozen_exclusions': frozen['excluded']})
        print('Census model locations:', len(census), flush=True)
    registry_path = PROJECT / 'control/bindings/checkpoints.json'
    registry = read(registry_path) if registry_path.exists() else {'schema_version': 'xdeeph-checkpoint-registry-v1', 'models': {}, 'aliases': {}}
    pairs = {}
    for row in frozen['records']:
        pairs.setdefault((row['material'], row['run_id']), []).append(row)
    for row in frozen['records']:
        key = row['material'] + '/' + row['model_id']
        if registry['models'].get(key, {}).get('status') == 'verified':
            continue
        binding = old_bindings.get(row['model_id'])
        if not binding:
            registry['models'][key] = {**row, 'status': 'unavailable', 'reason': 'original_checkpoint_unavailable', 'canonical_target': None}
            write(registry_path, registry)
            continue
        source = Path(binding['model_path']).parent
        run_id = row['run_id']
        if len(pairs[(row['material'], run_id)]) > 1:
            run_id += '--' + row['model_id']
        target = PROJECT / 'checkpoints' / row['material'] / run_id
        original_hash = checkpoint_digest(source / 'model', row['checkpoint_epoch'])
        if original_hash != row['checkpoint_sha256']:
            raise RuntimeError(f'Frozen identity mismatch before copy: {key}')
        before = file_inventory(source)
        if not target.exists():
            shutil.copytree(source, target, copy_function=shutil.copy2)
        after = file_inventory(target)
        if before != after or checkpoint_digest(target / 'model', row['checkpoint_epoch']) != original_hash:
            raise RuntimeError(f'Copied identity mismatch: {key}')
        for item in before:
            src, dst = source / item['path'], target / item['path']
            if (src.stat().st_dev, src.stat().st_ino) == (dst.stat().st_dev, dst.stat().st_ino):
                raise RuntimeError(f'Copy is not independent: {dst}')
        env = os.environ.copy()
        env.update({'JAX_PLATFORMS': 'cpu', 'JAX_ENABLE_COMPILATION_CACHE': 'false',
                    'TMPDIR': str(PROJECT / 'tmp'), 'TMP': str(PROJECT / 'tmp'), 'TEMP': str(PROJECT / 'tmp'),
                    'PYTHONDONTWRITEBYTECODE': '1', 'OMP_NUM_THREADS': '2', 'OPENBLAS_NUM_THREADS': '2'})
        load = subprocess.run(['/share/lws/environments/deeph/bin/python', '-B', str(CONTROL / 'verify_load.py'),
                               str(target / 'model'), str(row['checkpoint_epoch'])],
                              capture_output=True, text=True, env=env)
        record = {**row, **binding, 'canonical_run_id': run_id, 'canonical_target': str(target),
                  'model_path': str(target / 'model'), 'original_retained_path': str(source),
                  'full_file_inventory': after, 'independent_copy': True,
                  'load_verification': {'returncode': load.returncode, 'stdout': load.stdout, 'stderr': load.stderr}}
        for field in ('split_path', 'mae_source', 'mae_evidence_path'):
            if binding.get(field) and Path(binding[field]).is_relative_to(source):
                record[field] = str(target / Path(binding[field]).relative_to(source))
        record['status'] = 'verified' if load.returncode == 0 else 'load_failed_protected'
        registry['models'][key] = record
        for alias in (row['model_id'], row['run_id'], run_id):
            identities = registry['aliases'].setdefault(row['material'] + '/' + alias, [])
            if key not in identities:
                identities.append(key)
        write(registry_path, registry)
        print(key, record['status'], flush=True)
        if load.returncode:
            raise RuntimeError(load.stderr + load.stdout)
    for key, record in registry['models'].items():
        if record.get('status') == 'verified':
            run = PROJECT / 'control/runs' / record['material'] / (record['run_id'] + '.json')
            if run.is_file():
                payload = read(run)
                payload.setdefault('training', {})['checkpoint_path'] = record['model_path']
                payload['training']['checkpoint_identity'] = key
                write(run, payload)
    projection = {r['model_id']: {k: r[k] for k in
        ('checkpoint_sha256', 'model_path', 'split_path', 'mae_source', 'mae_evidence_path', 'mae_evidence_sha256', 'mae_source_status') if k in r}
        for r in registry['models'].values() if r.get('status') == 'verified'}
    write(campaign / 'checkpoint-bindings.json', projection)
    phase('04-checkpoints', {'status': 'verified', 'count': len(projection),
          'unavailable': [k for k, v in registry['models'].items() if v['status'] == 'unavailable'],
          'sources_preserved': True})


def result_copy(source, target):
    """Retain immutable large predictions by reference, copy mutable small files."""
    if target.exists():
        return
    def copy_file(src, dst):
        src, dst = Path(src), Path(dst)
        if src.suffix in {'.h5', '.npz'} or src.stat().st_size > 16 * 1024 * 1024:
            dst.symlink_to(src.resolve())
        else:
            shutil.copy2(src, dst)
        return str(dst)
    shutil.copytree(source, target, symlinks=True, copy_function=copy_file,
                    ignore=shutil.ignore_patterns('.jax_jit_cache', 'source-compatible'))


def additional_checkpoints():
    import sys
    sys.path.insert(0, str(PROJECT / 'code'))
    from evaluation.v3_gated_evaluation import checkpoint_digest
    registry_path = PROJECT / 'control/bindings/checkpoints.json'
    registry = read(registry_path)
    inventory = read(CONTROL / 'primary-training-inventory.json')
    frozen_all = read(PROJECT / 'experiments/all-trained-evaluation-20261001/plan.json')
    frozen_ids = {r['model_id'] for r in frozen_all['records']}
    for row in inventory['records']:
        key = row['material'] + '/' + row['model_id']
        if registry['models'].get(key, {}).get('status') == 'verified':
            continue
        source = Path(row['model_path']).parent
        run_id = row['run_id']
        if row['source'] == 'historical' or (PROJECT / 'checkpoints' / row['material'] / run_id).exists():
            run_id = row['model_id']
        target = PROJECT / 'checkpoints' / row['material'] / run_id
        original_hash = checkpoint_digest(source / 'model', row['checkpoint_epoch'])
        before = file_inventory(source)
        if not target.exists():
            shutil.copytree(source, target, copy_function=shutil.copy2)
        after = file_inventory(target)
        if before != after or checkpoint_digest(target / 'model', row['checkpoint_epoch']) != original_hash:
            raise RuntimeError(f'Additional model identity mismatch: {key}')
        for item in before:
            a, b = (source / item['path']).stat(), (target / item['path']).stat()
            if (a.st_dev, a.st_ino) == (b.st_dev, b.st_ino):
                raise RuntimeError(f'Linked rather than independently copied: {key}')
        env = os.environ.copy()
        env.update({'JAX_PLATFORMS': 'cpu', 'JAX_ENABLE_COMPILATION_CACHE': 'false',
                    'TMPDIR': str(PROJECT / 'tmp'), 'PYTHONDONTWRITEBYTECODE': '1',
                    'OMP_NUM_THREADS': '2', 'OPENBLAS_NUM_THREADS': '2'})
        load = subprocess.run(['/share/lws/environments/deeph/bin/python', '-B', str(CONTROL / 'verify_load.py'),
            str(target / 'model'), str(row['checkpoint_epoch'])], capture_output=True, text=True, env=env)
        record = {**row, 'canonical_run_id': run_id, 'canonical_target': str(target),
                  'model_path': str(target / 'model'), 'original_retained_path': str(source),
                  'checkpoint_sha256': original_hash, 'full_file_inventory': after,
                  'independent_copy': True, 'listed_in_frozen_inventory': row['model_id'] in frozen_ids,
                  'verification_scope': 'exact_full_source_copy_and_paired_cpu_restore; original inventory has no frozen content hash',
                  'load_verification': {'returncode': load.returncode, 'stdout': load.stdout, 'stderr': load.stderr},
                  'status': 'verified' if load.returncode == 0 else 'load_failed_protected'}
        if (target / 'dataset_split.json').is_file():
            record['split_path'] = str(target / 'dataset_split.json')
        if (target / 'deepx.log').is_file():
            record['mae_source'] = str(target / 'deepx.log')
        registry['models'][key] = record
        for alias in (row['model_id'], run_id, *([row['run_id']] if row['source'] == 'v3' else [])):
            identities = registry['aliases'].setdefault(row['material'] + '/' + alias, [])
            if key not in identities:
                identities.append(key)
        write(registry_path, registry)
        print(key, record['status'], flush=True)
        if load.returncode:
            raise RuntimeError(load.stderr + load.stdout)
    write(CONTROL / 'additional-unavailable-records.json', inventory['excluded'])
    phase('04-additional-checkpoints', {'status': 'verified',
        'verified_total': sum(r['status'] == 'verified' for r in registry['models'].values()),
        'additional_unavailable': inventory['excluded'], 'sources_preserved': True})


def legacy_entries():
    code = PROJECT / 'code'
    current = {str(code / p) for p in CURRENT if not p.startswith('experiments/')}
    selected_tests = {str(code / 'tests/current' / p.name): p for p in code.glob('test_*.py')}
    archive = code / 'legacy/implementation-snapshots'
    marked = []
    for folder in (code, code / 'smoothness-v3', code / 'control/smoothness-v3', code / 'se-pilot'):
        for path in folder.glob('*.py'):
            if str(path) in current or path.name in {'score.py', 'metrics.py', 'inputs.py', 'infer.py', 'ranking.py', 'benchmark_score.py'} and folder != code / 'se-pilot':
                continue
            original = archive / path.relative_to(code)
            if not original.exists():
                continue
            test_target = code / 'tests/current' / path.name
            if folder == code and path.name.startswith('test_') and test_target.exists():
                path.write_text(wrapper('tests.current.' + path.stem, code))
                continue
            path.write_text(legacy_wrapper(original, code))
            marked.append(str(path))
    for name in ('submit_v3_long_runs', 'submit_cri3_tangent_long_runs'):
        path = code / 'training' / (name + '.py')
        path.write_text(legacy_wrapper(archive / (name + '.py'), code))
        marked.append(str(path))
    path = code / 'evaluation/smoothness/nibr2_tangent_protocol.py'
    path.write_text(legacy_wrapper(archive / 'smoothness-v3/nibr2_tangent_protocol.py', code))
    write(CONTROL / 'legacy-entrypoints.json', {'entries': marked,
        'basis_sweep_reason': 'multiplicative grid belongs to historical experiment, not active capacity scan',
        'v2_benchmark_reason': 'DeepH v2 and phase-1 protocol',
        'se_pilot_reason': 'superseded finite-difference method',
        'long_followup_reason': 'historical backbone/tangent campaigns tied to sweep index; capacity long training is current'})


def legacy_wrapper(original, code):
    return ('#!/share/lws/environments/deeph/bin/python\n'
        '"""DO NOT USE FOR NEW EXPERIMENTS. Archived reproduction entrypoint."""\n'
        'import os\nimport runpy\nimport sys\n'
        'if os.environ.get("XDEEPH_ALLOW_LEGACY") != "1":\n'
        '    raise RuntimeError("DO NOT USE FOR NEW EXPERIMENTS. For historical reproduction set XDEEPH_ALLOW_LEGACY=1; retained source: ' + str(original) + '")\n'
        'sys.path.insert(0, ' + repr(str(original.parent)) + ')\n'
        'runpy.run_path(' + repr(str(original)) + ', run_name="__main__")\n')


def filtered_csv(source, target, identity):
    if not source.is_file() or target.exists():
        return
    with source.open(newline='') as handle:
        reader = csv.DictReader(handle)
        rows = [row for row in reader if row.get('model_id') == identity]
        fields = reader.fieldnames
    if not rows:
        return
    with target.open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def results():
    campaign = PROJECT / 'experiments/v3-gated-evaluation-20261001'
    frozen = read(campaign / 'plan.json')
    registry = read(PROJECT / 'control/bindings/checkpoints.json')
    binding_path = PROJECT / 'control/bindings/evaluation-paths.json'
    bindings = read(binding_path) if binding_path.exists() else {'models': {}, 'campaigns': {}}
    machine = PROJECT / 'control/evaluations' / campaign.name
    machine.mkdir(parents=True, exist_ok=True)
    for source in campaign.glob('*.json'):
        if source.name not in {'plan.json', 'tasks.json', 'checkpoint-bindings.json', 'summary.json'}:
            destination = machine / source.name
            if not destination.exists():
                shutil.copy2(source, destination)
    history = campaign / 'submission-history'
    if history.is_dir() and not (machine / 'submission-history').exists():
        shutil.copytree(history, machine / 'submission-history')
    bindings['campaigns'][str(campaign)] = str(machine)
    for row in frozen['records']:
        key = row['material'] + '/' + row['model_id']
        record = registry['models'][key]
        identity = record.get('canonical_run_id', row['run_id'])
        old = campaign / row['material'] / 'models' / row['model_id']
        context = machine / row['material'] / row['model_id']
        context.mkdir(parents=True, exist_ok=True)
        for source in old.glob('*.json'):
            target = context / source.name
            if not target.exists():
                shutil.copy2(source, target)
        for kind, protocol in (('formal', 'se-taylor-v1'), ('directional', 'directional-response-v1')):
            source = old / kind
            if not source.is_dir():
                continue
            target = PROJECT / 'results' / row['material'] / protocol / identity / 'gated-20261001'
            result_copy(source, target)
            link = context / kind
            if not link.exists():
                link.symlink_to(target)
            write(target / 'canonical-metadata.json', {'role': 'canonical_raw_evaluation',
                'checkpoint_identity': key, 'checkpoint_sha256': row['checkpoint_sha256'],
                'protocol': protocol, 'experiment_id': campaign.name,
                'historical_source_preserved': str(source)})
        bindings['models'][str(campaign) + '#' + key] = str(context)
    main = read(PROJECT / 'experiments/capacity-scan-20260929/experiment.json')
    for scope in main['material_scopes'].values():
        material = scope['material']
        for run_id in scope['included_runs']:
            source = PROJECT / 'results' / material / 'evaluations-v3' / ('capacity-scan-20260929-long' if run_id.endswith('-long') else 'capacity-scan-20260929')
            if not (source / 'manifest.json').exists():
                continue
            target = PROJECT / 'results' / material / 'se-taylor-v1' / run_id
            target.mkdir(parents=True, exist_ok=True)
            for name in ('manifest.json', 'expected-models.json'):
                if (source / name).is_file() and not (target / name).exists():
                    shutil.copy2(source / name, target / name)
            if (source / 'inputs').exists() and not (target / 'inputs').exists():
                # Graph data stay read-only; no input-local runtime caches are shared.
                for profile in ('zero', 'perturbations'):
                    graph = source / 'inputs' / profile / 'graph'
                    link = target / 'inputs' / profile / 'graph'
                    link.parent.mkdir(parents=True, exist_ok=True)
                    if graph.exists():
                        link.symlink_to(graph.resolve())
            for name in ('results.csv', 'metrics-detail.csv', 'zero-consistency.csv'):
                filtered_csv(source / name, target / name, run_id)
            if (source / 'jobs' / run_id).is_dir() and not (target / 'jobs' / run_id).exists():
                result_copy(source / 'jobs' / run_id, target / 'jobs' / run_id)
            write(target / 'canonical-metadata.json', {'role': 'canonical_raw_evaluation',
                'material': material, 'run_id': run_id, 'protocol': 'se-taylor-v1',
                'experiment_id': main['experiment_id'], 'historical_source_preserved': str(source)})
    write(binding_path, bindings)
    phase('05-results', {'status': 'implemented', 'historical_outputs_preserved': True,
          'machine_root': str(machine), 'canonical_protocols': ['se-taylor-v1', 'directional-response-v1']})
    print(json.dumps({'contexts': len(bindings['models'])}), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=('prepare', 'cancel', 'layout', 'experiments', 'checkpoints', 'additional_checkpoints', 'results', 'legacy_entries'))
    args = parser.parse_args()
    globals()[args.action]()
