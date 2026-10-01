#!/share/lws/environments/deeph/bin/python
"""Compatibility entrypoint. Current implementation: training.rerun_basis_short_grid."""
import importlib
import runpy
import sys
sys.path.insert(0, '/share/lws/projects/xdeeph/code')
if __name__ == "__main__":
    runpy.run_module('training.rerun_basis_short_grid', run_name="__main__")
else:
    sys.modules[__name__] = importlib.import_module('training.rerun_basis_short_grid')
