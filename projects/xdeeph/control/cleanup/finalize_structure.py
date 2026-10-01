"""One-time, explicitly authorized source cleanup; research payloads stay in place."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess

PROJECT = Path(__file__).resolve().parents[2]
CONTROL = PROJECT / 'control/cleanup'
JOURNAL = CONTROL / 'structure-20261002.json'
SOURCE_SUFFIXES = {'.py', '.sh', '.mjs'}
CURRENT = ['training', 'evaluation', 'lifecycle', 'analysis', 'common']
REPLACEMENTS = json.loads((PROJECT / 'control/restructure/code-path-map.json').read_text())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(value):
    temporary = JOURNAL.with_suffix('.new')
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + '\n')
    temporary.replace(JOURNAL)


def run(args, **kwargs):
    return subprocess.run(args, check=True, capture_output=True, **kwargs).stdout


def queue_scripts():
    queue = run(['squeue', '-h', '-u', 'lws', '-o', '%A']).decode().splitlines()
    scripts = {}
    for job in sorted(set(queue)):
        detail = run(['scontrol', 'show', 'job', '-o', job]).decode()
        for field in detail.split():
            if field.startswith('Command='):
                path = Path(field.split('=', 1)[1])
                if path.is_file():
                    scripts[str(path)] = path.read_text()
    return scripts


def replacement(path):
    name = path.as_posix()
    for prefix in ('code/legacy/implementation-snapshots/', 'control/restructure/before/code/'):
        if name.startswith(prefix):
            name = 'code/' + name.removeprefix(prefix)
    for row in REPLACEMENTS:
        if str(PROJECT / name) == row['old']:
            current = Path(row['current'])
            if current.is_file() and 'implementation-snapshots' not in current.read_text():
                return str(current.relative_to(PROJECT))
    if path.name.startswith('test_'):
        return 'code/tests'
    if path.name in {'inputs.py', 'infer.py', 'score.py', 'metrics.py', 'ranking.py', 'benchmark_score.py'}:
        return 'code/evaluation/smoothness'
    if path.name in {'basis_semantics.py'}:
        return 'code/common'
    if any(word in path.name for word in ('basis', 'train', 'backbone', 'switch', 'refresh')):
        return 'code/training + code/lifecycle (historical orchestration retired)'
    return 'code/evaluation + code/analysis + code/lifecycle (superseded historical tool)'


def candidates():
    paths = set()
    for tree in ('code', 'control/restructure/before/code'):
        root = PROJECT / tree
        paths.update(p for p in root.glob('*.py') if p.is_file())
        for name in ('smoothness-v3', 'se-pilot', 'control/smoothness-v3'):
            paths.update(p for p in (root / name).rglob('*')
                         if p.is_file() and p.suffix in SOURCE_SUFFIXES and 'logs' not in p.parts)
        paths.update(p for p in (root / 'control').glob('*') if p.is_file() and p.suffix in SOURCE_SUFFIXES)
    paths.update(p for p in (PROJECT / 'code/legacy/implementation-snapshots').rglob('*')
                 if p.is_file() and p.suffix in SOURCE_SUFFIXES)
    for relative in ('code/training/submit_v3_long_runs.py',
                     'code/training/submit_cri3_tangent_long_runs.py',
                     'code/evaluation/smoothness/nibr2_tangent_protocol.py'):
        paths.add(PROJECT / relative)
    return sorted(paths)


def prepare():
    if JOURNAL.exists():
        raise RuntimeError('Existing cleanup journal must be inspected, not overwritten')
    registry_path = PROJECT / 'control/bindings/checkpoints.json'
    registry = json.loads(registry_path.read_text())
    protected = [Path(r['model_path']).resolve() for r in registry['models'].values() if r.get('model_path')]
    paths = candidates()
    scripts = queue_scripts()
    rows = []
    for path in paths:
        resolved = path.resolve()
        if path.is_symlink() or any(p in {'params', 'states', 'model', 'outputs', 'logs', 'migration-conflicts'}
                                    or '.pytree' in p for p in path.relative_to(PROJECT).parts):
            raise RuntimeError(f'Protected or unknown source candidate: {path}')
        if any(resolved == p or resolved.is_relative_to(p) for p in protected):
            raise RuntimeError(f'Registered checkpoint candidate: {path}')
        if any(str(path) in text for text in scripts.values()):
            raise RuntimeError(f'Active job references source: {path}')
        relative = path.relative_to(PROJECT)
        rows.append({'path': str(path), 'resolved_path': str(resolved),
                     'replacement': replacement(relative), 'sha256': digest(path),
                     'role': 'obsolete source or forwarding wrapper',
                     'registered_checkpoint_overlap': False, 'active_job_reference': False})
    evidence = []
    for prefix in ('code/control', 'code/legacy/implementation-snapshots', 'code/smoothness-v3', 'code/se-pilot'):
        for path in sorted((PROJECT / prefix).rglob('*')):
            if not path.is_file() or path in paths:
                continue
            relative = path.relative_to(PROJECT)
            if path.suffix == '.pyc' and '__pycache__' in path.parts:
                evidence.append({'path': str(path), 'action': 'remove-reproducible-bytecode', 'sha256': digest(path)})
            else:
                if path.is_symlink() or path.suffix in {'.h5', '.npz', '.npy', '.pytree', '.bin'}:
                    raise RuntimeError(f'Unknown or payload content remains protected: {path}')
                target = PROJECT / 'control/restructure/historical-source-metadata' / relative
                evidence.append({'path': str(path), 'target': str(target),
                                 'action': 'retain-historical-evidence', 'sha256': digest(path)})
    frozen = {}
    for path in PROJECT.glob('experiments/*/*'):
        if path.is_file() and (path.name == 'experiment.json' or path.name.startswith(('plan', 'manifest'))):
            frozen[str(path)] = digest(path)
    current_sources = {}
    obsolete = set(paths)
    for name in CURRENT:
        for path in (PROJECT / 'code' / name).rglob('*.py'):
            if path not in obsolete:
                current_sources[str(path)] = digest(path)
                text = path.read_text()
                if 'implementation-snapshots' in text or 'code/control/' in text:
                    raise RuntimeError(f'Current source still depends on obsolete tree: {path}')
    # Preserve retained payload metadata without opening or hashing weights.
    retained = {}
    for model in protected:
        if not model.is_dir():
            continue
        retained[str(model)] = {str(p.relative_to(model)): [p.stat().st_size, p.stat().st_mtime_ns]
                                for p in model.rglob('*') if p.is_file() and not p.is_symlink()}
    journal = {'state': 'prepared', 'authorization': 'User approved structure-finalization plan',
               'sources': rows, 'evidence': evidence, 'registry_sha256': digest(registry_path),
               'registry_status_counts': {status: sum(r.get('status') == status for r in registry['models'].values())
                                          for status in {'verified', 'unavailable', 'incomplete'}},
               'frozen_files': frozen, 'retained_payload_stats': retained,
               'current_sources': current_sources, 'active_scripts': scripts,
               'protected_content': 'weights/states/config/splits/logs/raw results/scientific records',
               'caller_check': 'Current module imports and generated commands audited; active scripts use current code',
               'tests': {'baseline_current': 135, 'baseline_sync': 14}}
    save(journal)
    print('Prepared:', len(rows), 'obsolete sources;', len(evidence), 'non-source evidence/cache files')


def preserve_history(journal):
    source_git = PROJECT / 'code'
    index_path = PROJECT / 'tmp/structure-history.index'
    if index_path.exists():
        raise RuntimeError('Temporary source-history index already exists')
    environment = {**os.environ, 'GIT_INDEX_FILE': str(index_path)}
    def git(*args, **kwargs):
        return run(['git', '-C', str(source_git), *args], env=environment, **kwargs).decode().strip()
    parent = git('rev-parse', 'HEAD')
    git('read-tree', '--empty')
    for row in journal['sources']:
        path = Path(row['path'])
        blob = git('hash-object', '-w', '--stdin', input=path.read_bytes())
        relative = path.relative_to(PROJECT).as_posix()
        mode = '100755' if path.stat().st_mode & 0o111 else '100644'
        git('update-index', '--add', '--cacheinfo', mode, blob, relative)
        row['git_path'] = relative
    tree = git('write-tree')
    commit = git('-c', 'user.name=xDeepH source history', '-c', 'user.email=buxuli380@gmail.com',
                 'commit-tree', tree, '-p', parent,
                 input=b'Preserve explicitly retired source before structure finalization\n')
    reference = 'refs/archive/structure-20261002'
    git('update-ref', reference, commit, '0' * 40)
    journal['source_history'] = {'repository': str(source_git), 'ref': reference, 'commit': commit,
                                 'note': 'Source-only Git objects; working tree, HEAD and real index unchanged'}
    save(journal)
    for row in journal['sources']:
        restored = run(['git', '-C', str(source_git), 'show', commit + ':' + row['git_path']])
        if hashlib.sha256(restored).hexdigest() != row['sha256']:
            raise RuntimeError(f'Git source recovery failed: {row["path"]}')
    index_path.unlink()


def verify(journal):
    if digest(PROJECT / 'control/bindings/checkpoints.json') != journal['registry_sha256']:
        raise RuntimeError('Checkpoint registry changed')
    for path, expected in {**journal['frozen_files'], **journal['current_sources']}.items():
        if digest(Path(path)) != expected:
            raise RuntimeError(f'Protected scientific/current file changed: {path}')
    for directory, expected in journal['retained_payload_stats'].items():
        model = Path(directory)
        actual = {str(p.relative_to(model)): [p.stat().st_size, p.stat().st_mtime_ns]
                  for p in model.rglob('*') if p.is_file() and not p.is_symlink()}
        if actual != expected or not model.is_dir():
            raise RuntimeError(f'Retained checkpoint changed: {directory}')


def execute():
    journal = json.loads(JOURNAL.read_text())
    if journal['state'] != 'prepared':
        raise RuntimeError('Cleanup journal is not prepared')
    logs_alias = PROJECT / 'code/smoothness-v3/logs'
    if logs_alias.is_symlink() and not any(r['path'] == str(logs_alias) for r in journal['evidence']):
        journal['evidence'].append({'path': str(logs_alias), 'action': 'retain-historical-alias',
            'link_target': os.readlink(logs_alias), 'resolved_path': str(logs_alias.resolve()),
            'target': str(PROJECT / 'control/restructure/historical-source-metadata/code/smoothness-v3/logs')})
    legacy_alias = PROJECT / 'legacy/control'
    if not legacy_alias.is_symlink() or legacy_alias.resolve() != PROJECT / 'code/control':
        raise RuntimeError('Unexpected legacy/control alias; keep it protected')
    journal['legacy_control_alias'] = {'path': str(legacy_alias), 'old_target': os.readlink(legacy_alias),
        'new_target': str(PROJECT / 'control/restructure/historical-source-metadata/code/control'),
        'scope': 'Retain historical log/config access; target contains evidence only, no weight payloads'}
    save(journal)
    runtime_tmp = PROJECT / 'tmp/structure-finalization-tests'
    runtime_tmp.mkdir(exist_ok=True)
    environment = {**os.environ, **{name: str(runtime_tmp) for name in (
        'TMPDIR', 'TMP', 'TEMP', 'XDG_CACHE_HOME', 'MPLCONFIGDIR',
        'JAX_COMPILATION_CACHE_DIR', 'PYTHONPYCACHEPREFIX')}, 'JAX_PLATFORMS': 'cpu'}
    result = subprocess.run(['/share/lws/environments/deeph/bin/python', '-B', '-m', 'unittest',
                             'discover', '-s', 'tests', '-t', '.'], cwd=PROJECT / 'code',
                            env=environment, capture_output=True, text=True)
    (CONTROL / 'pre-delete-tests.log').write_text(result.stdout + result.stderr)
    journal['tests']['pre_delete_returncode'] = result.returncode
    save(journal)
    result.check_returncode()
    verify(journal)
    active = queue_scripts()
    for row in journal['sources']:
        path = Path(row['path'])
        if digest(path) != row['sha256'] or any(str(path) in text for text in active.values()):
            raise RuntimeError(f'Source changed or became active: {path}')
    preserve_history(journal)
    journal['state'] = 'removing-exact-sources'
    save(journal)
    for row in journal['sources']:
        Path(row['path']).unlink()
        row['outcome'] = 'removed; recoverable through recorded Git commit'
    for row in journal['evidence']:
        source = Path(row['path'])
        if row['action'] == 'retain-historical-alias':
            target = Path(row['target'])
            target.parent.mkdir(parents=True, exist_ok=True)
            target.symlink_to(row['link_target'], target_is_directory=True)
            if os.readlink(target) != os.readlink(source):
                raise RuntimeError('Historical alias changed')
            source.unlink()
            row['outcome'] = 'Retained link object at target; payload target not modified'
            continue
        if digest(source) != row['sha256']:
            raise RuntimeError(f'Evidence changed: {source}')
        if row['action'] == 'retain-historical-evidence':
            target = Path(row['target'])
            target.parent.mkdir(parents=True, exist_ok=True)
            if target.exists():
                raise RuntimeError(f'Archive target already exists: {target}')
            shutil.copy2(source, target)
            if digest(target) != row['sha256']:
                raise RuntimeError(f'Evidence retention failed: {source}')
            source.unlink()
            row['outcome'] = 'retained byte-for-byte at target'
        else:
            source.unlink()
            row['outcome'] = 'removed enumerated reproducible bytecode'
    alias_target = Path(journal['legacy_control_alias']['new_target'])
    if not alias_target.is_dir():
        raise RuntimeError('Historical evidence target unavailable')
    temporary_alias = legacy_alias.with_name('control.new')
    temporary_alias.symlink_to(alias_target, target_is_directory=True)
    temporary_alias.replace(legacy_alias)
    journal['legacy_control_alias']['outcome'] = 'Historical access preserved; alias points to retained evidence'
    for relative in ('code/control', 'code/smoothness-v3', 'code/se-pilot',
                     'code/legacy/implementation-snapshots', 'control/restructure/before/code'):
        root = PROJECT / relative
        for directory in sorted((p for p in root.rglob('*') if p.is_dir() and not p.is_symlink()),
                                key=lambda p: len(p.parts), reverse=True):
            if not any(directory.iterdir()):
                directory.rmdir()
        if root.is_dir() and not any(root.iterdir()):
            root.rmdir()
    verify(journal)
    journal['state'] = 'completed'
    journal['protection_outcome'] = 'Registry, frozen definitions and retained payload stats unchanged'
    save(journal)
    print('Removed exact sources:', len(journal['sources']), '; historical evidence retained:',
          sum(r['action'] == 'retain-historical-evidence' for r in journal['evidence']))


def finish_aliases():
    journal = json.loads(JOURNAL.read_text())
    source = PROJECT / 'code/legacy/implementation-snapshots/smoothness-v3/logs'
    if not source.is_symlink():
        raise RuntimeError('Expected the specifically inspected historical logs alias')
    target = PROJECT / 'control/restructure/historical-source-metadata' / source.relative_to(PROJECT)
    record = {'path': str(source), 'target': str(target), 'action': 'retain-historical-alias',
              'link_target': os.readlink(source), 'resolved_path': str(source.resolve()),
              'protection_check': 'Log alias only; same retained evidence target; no payload mutation'}
    journal['evidence'].append(record)
    save(journal)
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists() or target.is_symlink():
        raise RuntimeError('Alias retention destination already exists')
    source.rename(target)
    if os.readlink(target) != record['link_target'] or str(target.resolve()) != record['resolved_path']:
        raise RuntimeError('Historical log alias target changed')
    source.parent.rmdir()
    source.parent.parent.rmdir()
    record['outcome'] = 'Retained identical alias at target; implementation-snapshots directory removed'
    save(journal)
    verify(journal)
    print('Retained final log alias; no implementation snapshot directories remain')


def final_tests():
    runtime_tmp = PROJECT / 'tmp/structure-finalization-tests'
    environment = {**os.environ, **{name: str(runtime_tmp) for name in (
        'TMPDIR', 'TMP', 'TEMP', 'XDG_CACHE_HOME', 'MPLCONFIGDIR',
        'JAX_COMPILATION_CACHE_DIR', 'PYTHONPYCACHEPREFIX')},
        'PYTHONDONTWRITEBYTECODE': '1', 'JAX_PLATFORMS': 'cpu'}
    suites = {'current': (PROJECT / 'code', ['/share/lws/environments/deeph/bin/python', '-B',
               '-m', 'unittest', 'discover', '-s', 'tests', '-t', '.']),
              'sync': (PROJECT, ['/usr/bin/python3', '-B', '-m', 'unittest', 'discover',
                       '-s', str(PROJECT / 'control/github-sync'), '-p', 'test_*.py'])}
    results = {}
    for name, (directory, command) in suites.items():
        result = subprocess.run(command, cwd=directory, env=environment, capture_output=True, text=True)
        output = result.stdout + result.stderr
        path = CONTROL / (name + '-tests.log')
        path.write_text(output)
        count = re.search(r'Ran (\d+) tests', output)
        results[name] = {'returncode': result.returncode, 'tests': int(count[1]) if count else None,
                         'log': str(path)}
        print(name, results[name], flush=True)
    journal = json.loads(JOURNAL.read_text())
    journal['tests']['final'] = results
    save(journal)
    (CONTROL / 'test-results.json').write_text(json.dumps(results, indent=2) + '\n')
    if any(row['returncode'] for row in results.values()):
        raise RuntimeError('Final tests failed; see durable suite logs')
    verify(journal)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['prepare', 'execute', 'verify', 'finish-aliases', 'final-tests'])
    args = parser.parse_args()
    if args.command == 'prepare':
        prepare()
    elif args.command == 'execute':
        execute()
    elif args.command == 'finish-aliases':
        finish_aliases()
    elif args.command == 'final-tests':
        final_tests()
    else:
        verify(json.loads(JOURNAL.read_text()))
        print('Protected assets and scientific definitions unchanged')
