#!/share/lws/environments/deeph/bin/python
"""Compatibility entrypoint. Current implementation: analysis.onsite_circle_model_comparison."""
import importlib
import runpy
import sys
sys.path.insert(0, '/share/lws/projects/xdeeph/code')
if __name__ == "__main__":
    runpy.run_module('analysis.onsite_circle_model_comparison', run_name="__main__")
else:
    sys.modules[__name__] = importlib.import_module('analysis.onsite_circle_model_comparison')
