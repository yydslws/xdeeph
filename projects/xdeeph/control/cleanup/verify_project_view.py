"""Validate the readable mirror without consulting server scientific payloads."""

import argparse
import ast
import collections
import hashlib
import json
from pathlib import Path
import re

PROJECT = Path(__file__).resolve().parents[2]
PREFIX = 'projects/xdeeph/'


def verify(mirror):
    manifest = json.loads((mirror / 'SYNC_MANIFEST.json').read_text())
    files = manifest['files']
    project = mirror / 'projects/xdeeph'
    required = ['README.md', 'AGENTS.md', 'HANDOFF.md', '.ignore',
                'methods/directional_smoothness/CURRENT.md', 'experiments/README.md',
                'experiments/capacity-scan-20260929/README.md',
                'experiments/capacity-scan-20260929/experiment.json',
                'experiments/capacity-scan-20260929/results.md',
                'code/README.md', 'code/evaluation/smoothness/inputs.py',
                'code/evaluation/smoothness/metrics.py', 'code/compat/README.md',
                'results/summaries/README.md', 'control/bindings/checkpoints.json',
                'control/assets/inventory.json', 'datasets/README.md',
                'runs/README.md', 'checkpoints/README.md']
    errors = []
    for name in required:
        if PREFIX + name not in files:
            errors.append('Missing project entry: ' + name)
    for name, row in files.items():
        path = mirror / name
        if hashlib.sha256(path.read_bytes()).hexdigest() != row['sha256']:
            errors.append('Mirror/manifest mismatch: ' + name)
        parts = Path(name).parts
        if any(p in {'.git', 'auth', 'credentials', 'tokens', 'tmp', 'cache',
                     'params', 'states', 'model', 'models', 'outputs', 'logs', 'source-compatible'} for p in parts):
            errors.append('Protected payload/private path: ' + name)
        if path.suffix in {'.pytree', '.npz', '.npy', '.h5', '.hdf5', '.bin', '.ckpt', '.pem', '.key'}:
            errors.append('Protected suffix: ' + name)
        if name.startswith(PREFIX + 'results/') and not (
                name.startswith(PREFIX + 'results/summaries/') or name == PREFIX + 'results/README.md'):
            errors.append('Noncanonical result upload: ' + name)
        if name.startswith(PREFIX + 'code/') and any(p in {'control', 'smoothness-v3', 'se-pilot',
                                                          'implementation-snapshots'} for p in parts):
            errors.append('Obsolete implementation tree: ' + name)
        if name.startswith(PREFIX + 'code/') and path.suffix == '.py':
            try:
                ast.parse(path.read_text())
            except SyntaxError:
                errors.append('Invalid current Python: ' + name)

    brain = {name: (project / name).read_text() for name in (
        'README.md', 'AGENTS.md', 'HANDOFF.md', 'methods/directional_smoothness/CURRENT.md')}
    for name, text in brain.items():
        for target in re.findall(r'\]\(([^)]+)\)', text):
            if '://' in target or target.startswith('#'):
                continue
            destination = project / Path(name).parent / target.split('#')[0]
            if not destination.exists():
                errors.append('Broken reading-chain link: ' + name + ' -> ' + target)
    handoff = brain['HANDOFF.md']
    for term in ('Hypothesis remains open', 'CrI3 short', 'NiBr2 short', 'NiBr2 long',
                 'Directional Taylor', 'se-taylor-v1', '96 / 128 / 160', '12 / 16 / 20',
                 'capacity-scan-20260929', 'results/summaries', 'diagnostic'):
        if term not in handoff:
            errors.append('Handoff evidence/entry missing: ' + term)
    registry = json.loads((project / 'control/bindings/checkpoints.json').read_text())
    inventory = json.loads((project / 'control/assets/inventory.json').read_text())
    states = dict(collections.Counter(r['status'] for r in registry['models'].values()))
    if {r['identity']: r['status'] for r in inventory['checkpoint_identities']} != {
            key: row['status'] for key, row in registry['models'].items()}:
        errors.append('Asset-map identities diverge from canonical registry')
    for key, row in registry['models'].items():
        if row['status'] == 'verified' and not row['model_path'].startswith('/share/lws/projects/xdeeph/checkpoints/'):
            errors.append('Verified noncanonical binding: ' + key)
    categories = sorted({r['category'] for r in inventory['assets']})
    if not {'checkpoint', 'dataset', 'raw-result', 'training-run'}.issubset(categories):
        errors.append('Incomplete asset categories')
    if not all(row['payload_synced'] is False for row in inventory['assets']):
        errors.append('Asset map incorrectly labels uploaded payloads')
    for row in inventory['assets']:
        if row['relative_path'] in {'datasets/CrI3-graph', 'datasets/NiBr2-graph'}:
            expected = Path(row['relative_path']).name.removesuffix('-graph')
            if row.get('material') != expected:
                errors.append('Known dataset material missing: ' + row['relative_path'])
    answers = {
        'question': 'radial basis capacity -> Hamiltonian MAE -> fixed-|m| directional smoothness -> Pareto balance',
        'hypothesis': 'Higher capacity may improve MAE but weaken directional smoothness; remains open',
        'monotonic_evidence': 'Not established; short CrI3/NiBr2 and long NiBr2 show different tradeoffs',
        'formal_metric': 'Directional Taylor Residual, se-taylor-v1; gate and scientific definitions unchanged',
        'current_code': 'code/{training,evaluation,lifecycle,analysis,common}; tests in code/tests',
        'compat': 'code/compat forwarding only, no retained code wrappers; historical all-trained bundle forwards locally',
        'old_source': 'Removed from current tree; Git recovery recorded in control/cleanup; mirrors excluded from default search',
        'active_experiment': 'experiments/capacity-scan-20260929',
        'results': 'results/summaries for generated tables; experiment/results.md for scientific interpretation',
        'checkpoints': '/share/lws/projects/xdeeph/checkpoints/<material>/<run_id>/model',
        'availability': states,
        'unavailable': [key for key, row in registry['models'].items() if row['status'] != 'verified'],
        'server_only_assets': 'Weights, states, datasets, graphs, raw outputs and logs: metadata map only; not a backup',
        'next': 'Complete available evaluation, resolve Gaussian 128 coverage, interpret within-family/material/budget Pareto behavior'}
    report = {'status': 'passed' if not errors else 'failed', 'verification_source': str(mirror),
              'server_payloads_consulted': False, 'files': len(files), 'asset_rows': len(inventory['assets']),
              'checkpoint_states': states, 'asset_categories': categories, 'errors': errors,
              'new_ai_answers': answers}
    output = PROJECT / 'control/cleanup/project-view-verification.json'
    output.write_text(json.dumps(report, indent=2, sort_keys=True) + '\n')
    print(json.dumps({k: v for k, v in report.items() if k != 'new_ai_answers'}, indent=2))
    if errors:
        raise SystemExit(1)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mirror', type=Path, default=PROJECT / 'control/github-sync/repository-reviewed')
    verify(parser.parse_args().mirror)
