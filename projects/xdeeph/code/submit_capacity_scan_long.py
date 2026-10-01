#!/share/lws/environments/deeph/bin/python
"""Compatibility entrypoint. Current implementation: training.submit_capacity_scan_long."""
import importlib
import runpy
import sys
sys.path.insert(0, '/share/lws/projects/xdeeph/code')
if __name__ == "__main__":
    runpy.run_module('training.submit_capacity_scan_long', run_name="__main__")
else:
    sys.modules[__name__] = importlib.import_module('training.submit_capacity_scan_long')
