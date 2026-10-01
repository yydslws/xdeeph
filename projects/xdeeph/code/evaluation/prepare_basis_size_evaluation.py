#!/usr/bin/env python3
"""Prepare separate smoothness evaluation folders for Basis Size Comparison."""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
if not __package__:
    _sys.path.insert(0, str(next(p for p in _Path(__file__).resolve().parents if (p / "common").is_dir())))


import argparse
import json
from pathlib import Path
from common.paths import input_path


RESULTS = Path("/share/lws/projects/xdeeph/results")
SOURCE_ROOTS = {
    "CrI3": RESULTS / "CrI3/evaluations-v3/magnetic-smoothness",
    "NiBr2": RESULTS / "NiBr2/evaluations-v3/magnetic-smoothness-20260929-tangent-5-10-20",
}


def run_ids(material: str) -> list[str]:
    from run_management.experiment_manager import load_basis_size_candidates
    return [row["run_id"] for row in load_basis_size_candidates(RESULTS.parent, material)]


def rewrite_paths(value, source: str, target: str):
    if isinstance(value, dict):
        return {key: rewrite_paths(item, source, target) for key, item in value.items()}
    if isinstance(value, list):
        return [rewrite_paths(item, source, target) for item in value]
    if isinstance(value, str) and (value == source or value.startswith(source + "/")):
        return target + value[len(source):]
    return value


def prepare(material: str) -> Path:
    source = RESULTS / material / "evaluations-v3/capacity-scan-20260929"
    target = RESULTS.parent / 'control/evaluations/capacity-scan' / material / 'short'
    if not (source / "manifest.json").is_file():
        raise FileNotFoundError(source / "manifest.json")
    target.mkdir(parents=True, exist_ok=True)
    source_text = source / "manifest.json"
    target_manifest = target / "manifest.json"
    original = json.loads(source_text.read_text(encoding="utf-8"))
    if target_manifest.exists() and target_manifest.read_bytes() != source_text.read_bytes():
        raise RuntimeError(f"Existing manifest differs: {target_manifest}")
    if not target_manifest.exists():
        target_manifest.write_bytes(source_text.read_bytes())
    for run_id in run_ids(material):
        raw = RESULTS / material / 'se-taylor-v1' / run_id
        raw.mkdir(parents=True, exist_ok=True)
        if not (raw / 'manifest.json').exists():
            (raw / 'manifest.json').write_bytes(source_text.read_bytes())
        for profile, info in original['profiles'].items():
            graph = input_path(info['graph_path'], RESULTS.parent)
            if not graph.is_file():
                raise FileNotFoundError(graph)
            destination = raw / 'inputs' / profile / 'graph'
            if destination.exists():
                if destination.resolve() != graph.parent.resolve():
                    raise RuntimeError(f'Existing graph binding differs: {destination}')
                continue
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.symlink_to(graph.parent, target_is_directory=True)
    return target


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("material", choices=("CrI3", "NiBr2"))
    args = parser.parse_args()
    print(prepare(args.material))


if __name__ == "__main__":
    main()
