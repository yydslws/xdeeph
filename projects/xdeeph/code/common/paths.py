"""Canonical project paths and explicit retained-checkpoint bindings."""

import json
import os
import hashlib
from functools import lru_cache
from pathlib import Path


def project_root():
    return Path(os.environ.get('XDEEPH_PROJECT_ROOT', '/share/lws/projects/xdeeph'))


def file_sha256(path):
    path = Path(path)
    stat = path.stat()
    return _file_sha256(str(path.resolve()), stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns)


@lru_cache(maxsize=8192)
def _file_sha256(path, device, inode, size, modified):
    value = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            value.update(block)
    return value.hexdigest()


def checkpoint_binding(material, identity, root=None):
    root = root or project_root()
    path = root / 'control/bindings/checkpoints.json'
    if not path.is_file():
        raise FileNotFoundError(f'Canonical checkpoint registry unavailable: {path}')
    registry = json.loads(path.read_text())
    keys = registry.get('aliases', {}).get(f'{material}/{identity}', [])
    if len(keys) != 1:
        raise RuntimeError(f'Checkpoint identity unavailable or ambiguous: {material}/{identity}: {keys}')
    record = registry['models'][keys[0]]
    if record.get('status') != 'verified' or not Path(record['model_path']).is_dir():
        raise RuntimeError(f'Checkpoint is not verified/available: {material}/{identity}')
    return record


def run_directory(material, run_id, root=None):
    root = root or project_root()
    direct = root / 'runs' / material / run_id
    historical = root / 'runs' / material / 'runs-v3' / run_id
    return historical if historical.is_dir() and not direct.exists() else direct


def result_root(material, protocol, identity, root=None):
    return (root or project_root()) / 'results' / material / protocol / identity


def input_path(path, root=None):
    root = root or project_root()
    path = Path(path)
    bindings = root / 'control/bindings/input-paths.json'
    mapping = json.loads(bindings.read_text()).get('paths', {}) if bindings.is_file() else {}
    if str(path) in mapping:
        return Path(mapping[str(path)]['path'])
    if str(path).startswith('/home/lws/'):
        raise RuntimeError(f'Historical input needs an explicit execution binding: {path}')
    return path
