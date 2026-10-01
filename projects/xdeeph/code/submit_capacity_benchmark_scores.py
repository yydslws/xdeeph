#!/share/lws/environments/deeph/bin/python
"""Compatibility entrypoint. Current implementation: evaluation.submit_capacity_benchmark_scores."""
import importlib
import runpy
import sys
sys.path.insert(0, '/share/lws/projects/xdeeph/code')
if __name__ == "__main__":
    runpy.run_module('evaluation.submit_capacity_benchmark_scores', run_name="__main__")
else:
    sys.modules[__name__] = importlib.import_module('evaluation.submit_capacity_benchmark_scores')
