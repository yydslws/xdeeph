#!/usr/bin/env python3
"""Submit smoothness inference pipelines for completed capacity-scan models."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path


CONTROL = Path("/share/lws/projects/xdeeph/code/control/smoothness-v3/share_smoothness.py")
RESULTS = Path("/share/lws/projects/xdeeph/results")
PYTHON = Path("/share/lws/environments/deeph/bin/python")
NODE = "qdd10nb24a10g1"


def submit(material: str) -> None:
    root = RESULTS / material / "evaluations-v3/capacity-scan-20260929"
    run_ids = [f"capacity-scan-{family}-{label}" for family, labels in (("gaussian", ("n96", "default128", "n160")), ("bessel", ("n12", "n16", "n20"))) for label in labels]
    env = os.environ.copy()
    env.update({
        "SMOOTHNESS_NODELIST": NODE,
        "PYTHONPATH": str(CONTROL.parent),
    })
    command = [str(PYTHON), str(CONTROL), "submit", material, *run_ids, "--root", str(root), "--category", "capacity-scan-44k", "--snr-gate"]
    result = subprocess.run(command, env=env, text=True, capture_output=True, check=True)
    print(result.stdout, end="")


if __name__ == "__main__":
    for material in ("CrI3", "NiBr2"):
        submit(material)
