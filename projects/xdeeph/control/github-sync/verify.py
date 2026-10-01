#!/usr/bin/python3
"""Record snapshot integrity and unchanged registered references without loading weights."""
import hashlib
import json
from pathlib import Path
import sys

import sync

sync.environment(sync.BASE)
task = sync.Sync()
baseline_repository = sync.BASE / 'repository'
initial = sync.run(['git', '-C', baseline_repository, 'rev-list', '--max-parents=0', 'HEAD']).stdout.strip().splitlines()[0]
initial_manifest = json.loads(sync.run(['git', '-C', baseline_repository, 'show',
                                       initial + ':SYNC_MANIFEST.json']).stdout)
current = json.loads((task.repo / 'SYNC_MANIFEST.json').read_text())
registry = 'projects/xdeeph/experiments/v3-gated-evaluation-20261001/checkpoint-bindings.json'
source_digest = hashlib.sha256((task.workspace / registry).read_bytes()).hexdigest()
source_status = sync.run(['git', '-C', task.workspace / 'projects/xdeeph/code',
                          'status', '--porcelain=v1']).stdout
failures = []
for name, entry in current['files'].items():
    mirror_digest = hashlib.sha256((task.repo / name).read_bytes()).hexdigest()
    if mirror_digest != entry['sha256']:
        failures.append(name)
protected_components = {'.git', '.codex', 'auth', 'params', 'states', 'model', 'models',
                        'source-compatible', 'outputs', 'datasets', 'node_modules'}
for name in current['files']:
    if set(Path(name).parts) & protected_components:
        failures.append(name)
source_index = task.workspace / 'projects/xdeeph/code/.git/index'
report = {
    'time': sync.stamp(), 'mirror_files': len(current['files']),
    'mirror_integrity_failures': failures,
    'registered_bindings_sha256': source_digest,
    'registered_bindings_unchanged_since_initial_snapshot':
        source_digest == initial_manifest['files'][registry]['sha256'],
    'source_git_status': source_status,
    'source_git_index_sha256': hashlib.sha256(source_index.read_bytes()).hexdigest(),
    'verification_scope': 'Snapshot text hashes and registered checkpoint references only; weight payload hashes not checked',
    'weights_loaded_or_modified': False,
    'authentication_configured': (task.base / 'connection.json').exists(),
    'scheduler_configured': (task.base / 'scheduler.json').exists(),
}
sync.save_json(task.base / 'verification.json', report)
print(json.dumps({key: value for key, value in report.items() if key != 'source_git_status'}, indent=2))
sys.exit(bool(failures) or not report['registered_bindings_unchanged_since_initial_snapshot'])
