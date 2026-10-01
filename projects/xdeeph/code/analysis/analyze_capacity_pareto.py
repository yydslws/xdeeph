"""Historical entrypoint; use analysis/analyze_accuracy_smoothness_tradeoff.py."""
import importlib
import runpy
import sys
from pathlib import Path

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "common").is_dir())))
if __name__ == "__main__":
    runpy.run_module("analysis.analyze_accuracy_smoothness_tradeoff", run_name="__main__")
else:
    sys.modules[__name__] = importlib.import_module("analysis.analyze_accuracy_smoothness_tradeoff")
