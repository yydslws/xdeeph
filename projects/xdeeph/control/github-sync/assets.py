"""List server research files using filesystem metadata and the model index."""

import json
import os
from pathlib import Path
import stat


OMIT = {'.git', '.codex', '.ssh', '.aws', '.venv', 'node_modules', 'auth',
        'credentials', 'tokens', 'cache', 'caches', 'tmp', '__pycache__',
        '.pytest_cache', '.jax_jit_cache', '.ppt-build', 'environments'}
PAYLOAD_SUFFIXES = {'.h5', '.hdf5', '.npy', '.npz', '.pytree', '.bin', '.pt',
                    '.pth', '.ckpt', '.safetensors', '.log', '.out', '.err'}


def omitted(name):
    return (name in OMIT or name.startswith(('.env', 'slurm-', 'token', 'credential'))
            or name.endswith(('.pem', '.key')))


def measure(path, secret_patterns):
    """Count logical file bytes; links are recorded but never traversed."""
    total, count, complete, links = 0, 0, True, []

    def error(_):
        nonlocal complete
        complete = False

    for directory, children, files in os.walk(path, followlinks=False, onerror=error):
        names = [name for name in children + files if not omitted(name)]
        children[:] = [name for name in children if not omitted(name)]
        for name in names:
            child = Path(directory) / name
            try:
                info = child.lstat()
                if stat.S_ISLNK(info.st_mode):
                    target = os.readlink(child)
                    if not any(p.search(target.encode()) for p in secret_patterns):
                        links.append({'relative_path': child.relative_to(path).as_posix(),
                                      'target': target})
                    if name in children:
                        children.remove(name)
                elif stat.S_ISREG(info.st_mode):
                    total += info.st_size
                    count += 1
            except OSError:
                complete = False
    return {'size_bytes': total if complete else None, 'observed_size_bytes': total,
            'size_scope': 'regular-file bytes, excluding links and private/cache/temp paths',
            'file_count': count, 'complete': complete, 'symlinks': sorted(links, key=lambda r: r['relative_path'])}


def asset_inventory(project, secret_patterns=()):
    project = Path(project)
    registry_path = project / 'control/mappings/models.json'
    registry = json.loads(registry_path.read_text()) if registry_path.is_file() else {'models': {}}
    models = registry.get('models', {})
    entries, measurements = {}, {}

    def add(path, category, identity_status='unknown', **identity):
        relative = path.relative_to(project).as_posix()
        if not identity.get('material'):
            identity['material'] = next((material for part in Path(relative).parts
                for material in ('CrI3', 'NiBr2')
                if part == material or part == material + '-graph'), None)
        row = {'relative_path': relative, 'category': category, 'kind': 'directory',
               'identity_status': identity_status, 'payload_synced': False,
               'reason': 'large files stay on the server; small per-run results may be on GitHub', **identity}
        if path.is_symlink():
            target = os.readlink(path)
            if any(p.search(target.encode()) for p in secret_patterns):
                return
            row.update(kind='symlink', target=target, size_bytes=None,
                       size_scope='unknown; symlink target not traversed')
        elif not path.exists():
            row.update(availability='missing', size_bytes=None, size_scope='unknown; unavailable directory')
        elif path.is_dir():
            if relative not in measurements:
                measurements[relative] = measure(path, secret_patterns)
            row.update(measurements[relative])
        else:
            row.update(kind='file', size_bytes=path.stat().st_size, size_scope='file bytes')
        entries[relative] = {**entries.get(relative, {}), **row}

    for directory, children, files in os.walk(project, followlinks=False):
        path = Path(directory)
        parts = path.relative_to(project).parts
        children[:] = sorted(name for name in children if not omitted(name))
        if parts == ('control',):
            children[:] = [name for name in children if name != 'github-sync']
        if parts == ('code',):
            children[:] = [name for name in children if name in {'CrI3', 'NiBr2'}]
            continue
        category, status = None, 'unknown'
        if parts and parts[0] == 'datasets' and len(parts) == 2:
            category = 'dataset'
        elif parts and parts[0] == 'runs' and (
                len(parts) == 3 and parts[2] not in {'runs', 'runs-v3', 'retries'} or
                len(parts) == 4 and parts[2] in {'runs', 'runs-v3', 'retries'}):
            category = 'training-run'
            status = 'historical' if len(parts) == 4 or parts[1] == 'checkpoints-v3' else 'runtime'
        elif parts and parts[0] == 'results' and len(parts) == 4 and parts[1] != 'summaries':
            category = 'raw-result'
            status = 'canonical' if parts[2] in {'se-taylor-v1', 'directional-response-v1'} else 'historical'
        elif path.name in {'model', 'params', 'states', 'graph', 'inputs', 'outputs', 'source-compatible'}:
            category = 'checkpoint' if path.name in {'model', 'params', 'states', 'source-compatible'} else 'research-payload'
            status = 'historical' if parts and parts[0] == 'legacy' else 'runtime'
        elif path.name == 'logs':
            category, status = 'logs', 'historical' if parts and parts[0] == 'legacy' else 'runtime'
        if category:
            material = next((x for x in parts if x in {'CrI3', 'NiBr2'}), None)
            add(path, category, status, material=material,
                run_id=parts[-1] if category in {'training-run', 'raw-result'} else None)
            children[:] = []
            continue
        for name in children[:]:
            child = path / name
            if child.is_symlink():
                material = next((x for x in (*parts, name) if x in {'CrI3', 'NiBr2'}), None)
                add(child, 'dataset' if parts == ('datasets',) else 'asset-alias', material=material)
                children.remove(name)
        for name in sorted(files):
            child = path / name
            if omitted(name):
                continue
            if child.is_symlink() or child.suffix.lower() in PAYLOAD_SUFFIXES:
                add(child, 'research-payload')
            elif parts[:2] == ('results', 'summaries') and child.stat().st_size > 5242880:
                add(child, 'oversize-summary', 'canonical')

    identities = []
    for key, model in sorted(models.items()):
        status = model.get('status', 'unknown')
        row = {'identity': key, 'material': model.get('material'), 'run_id': model.get('run_id'),
               'model_id': model.get('model_id'), 'status': status,
               'model_path': model.get('model_path'), 'canonical_target': model.get('canonical_target'),
               'reason': model.get('reason'),
               'research_membership': 'current' if model.get('capacity_ranking_member') else 'unknown'}
        identities.append(row)
        path = Path(model['model_path']) if model.get('model_path') else None
        if path is not None and path.is_relative_to(project) and not any(omitted(x) for x in path.relative_to(project).parts):
            add(path, 'checkpoint', 'canonical' if status == 'verified' else 'historical',
                material=model.get('material'), run_id=model.get('run_id'),
                registry_status=status, identity=key)

    return {'schema_version': 'xdeeph-project-assets-v1', 'project_root': str(project),
            'source_of_truth': 'filesystem metadata and control/mappings/models.json; this index is built automatically',
            'size_convention': 'logical bytes; nested rows may overlap and must not be summed',
            'structure': sorted(p.name for p in project.iterdir() if not omitted(p.name)),
            'checkpoint_identities': identities, 'assets': [entries[k] for k in sorted(entries)]}
