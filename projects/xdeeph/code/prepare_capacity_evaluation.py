#!/share/lws/environments/deeph/bin/python
"""Compatibility entrypoint. Current implementation: evaluation.prepare_capacity_evaluation."""
import importlib
import runpy
import sys
sys.path.insert(0, '/share/lws/projects/xdeeph/code')
if __name__ == "__main__":
    runpy.run_module('evaluation.prepare_capacity_evaluation', run_name="__main__")
else:
    sys.modules[__name__] = importlib.import_module('evaluation.prepare_capacity_evaluation')
