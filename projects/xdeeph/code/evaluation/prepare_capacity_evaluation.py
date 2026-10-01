#!/usr/bin/env python3
"""Create isolated smoothness-evaluation roots for the capacity scan."""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
if not __package__:
    _sys.path.insert(0, str(next(p for p in _Path(__file__).resolve().parents if (p / "common").is_dir())))


import argparse
import json
from pathlib import Path


RESULTS = Path("/share/lws/projects/xdeeph/results")
SOURCE_ROOTS = {
    "CrI3": RESULTS / "CrI3/evaluations-v3/magnetic-smoothness",
    "NiBr2": RESULTS / "NiBr2/evaluations-v3/magnetic-smoothness-20260929-tangent-5-10-20",
}


def run_ids(material: str) -> list[str]:
    from lifecycle.experiment_lifecycle import load_capacity_candidates
    return [row["run_id"] for row in load_capacity_candidates(RESULTS.parent, material)]


def rewrite_paths(value, source: str, target: str):
    if isinstance(value, dict):
        return {key: rewrite_paths(item, source, target) for key, item in value.items()}
    if isinstance(value, list):
        return [rewrite_paths(item, source, target) for item in value]
    if isinstance(value, str) and (value == source or value.startswith(source + "/")):
        return target + value[len(source):]
    return value


def prepare(material: str) -> Path:
    source = SOURCE_ROOTS[material]
    target = RESULTS / material / "evaluations-v3/capacity-scan-20260929"
    if not (source / "manifest.json").is_file():
        raise FileNotFoundError(source / "manifest.json")
    target.mkdir(parents=True, exist_ok=True)
    inputs = target / "inputs"
    if inputs.exists() and not inputs.is_symlink():
        raise RuntimeError(f"Refusing to overwrite existing inputs: {inputs}")
    if not inputs.exists():
        inputs.symlink_to(source / "inputs", target_is_directory=True)
    source_text = source / "manifest.json"
    target_manifest = target / "manifest.json"
    original = json.loads(source_text.read_text(encoding="utf-8"))
    source_prefix = str(source)
    target_prefix = str(target)
    rewritten = rewrite_paths(original, source_prefix, target_prefix)
    if target_manifest.exists() and json.loads(target_manifest.read_text(encoding="utf-8")) != rewritten:
        raise RuntimeError(f"Existing manifest differs: {target_manifest}")
    target_manifest.write_text(json.dumps(rewritten, indent=2) + "\n", encoding="utf-8")
    (target / "README.md").write_text(
        f"# {material} capacity scan\n\nModels: {', '.join(run_ids(material))}\n\n"
        "Inputs are read-only via the shared source link. Jobs and scores are local to this root.\n",
        encoding="utf-8",
    )
    return target


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("material", choices=("CrI3", "NiBr2"))
    args = parser.parse_args()
    print(prepare(args.material))


if __name__ == "__main__":
    main()
