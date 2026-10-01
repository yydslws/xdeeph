#!/usr/bin/env python3
"""Run the native DeepH infer CLI and expose its actual JAX cache settings."""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
if not __package__:
    _sys.path.insert(0, str(next(p for p in _Path(__file__).resolve().parents if (p / "common").is_dir())))


import runpy
import sys


DEEPh = "/share/lws/environments/deeph/bin/deeph"


def main() -> None:
    if len(sys.argv) != 2:
        raise SystemExit("usage: capacity_infer_runtime.py CONFIG")
    sys.argv = [DEEPh, "infer", sys.argv[1]]
    try:
        runpy.run_path(DEEPh, run_name="__main__")
    finally:
        import jax

        print(
            f"[capacity-runtime] jax={jax.__version__} "
            f"cache_enabled={jax.config.jax_enable_compilation_cache} "
            f"cache_dir={jax.config.jax_compilation_cache_dir}",
            file=sys.stderr,
            flush=True,
        )


if __name__ == "__main__":
    main()
