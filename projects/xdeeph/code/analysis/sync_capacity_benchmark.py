"""Historical entrypoint; use analysis/build_basis_size_summary.py."""
import importlib
import runpy
import sys
from pathlib import Path

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "common").is_dir())))
if __name__ == "__main__":
    runpy.run_module("analysis.build_basis_size_summary", run_name="__main__")
else:
    sys.modules[__name__] = importlib.import_module("analysis.build_basis_size_summary")
