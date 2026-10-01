#!/share/lws/environments/deeph/bin/python
"""Compatibility entrypoint. Current implementation: training.submit_cri3_tangent_long_runs."""
import importlib
import runpy
import sys
sys.path.insert(0, '/share/lws/projects/xdeeph/code')
if __name__ == "__main__":
    runpy.run_module('training.submit_cri3_tangent_long_runs', run_name="__main__")
else:
    sys.modules[__name__] = importlib.import_module('training.submit_cri3_tangent_long_runs')
