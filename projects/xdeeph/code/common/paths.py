"""Canonical project paths and explicit retained-checkpoint bindings."""

import json
import os
from pathlib import Path


def project_root():
    return Path(os.environ.get('XDEEPH_PROJECT_ROOT', '/share/lws/projects/xdeeph'))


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
