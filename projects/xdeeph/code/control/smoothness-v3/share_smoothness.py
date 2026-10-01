#!/share/lws/environments/deeph/bin/python
"""Compatibility entrypoint. Current implementation: evaluation.smoothness.share_smoothness."""
import importlib
import runpy
import sys
sys.path.insert(0, '/share/lws/projects/xdeeph/code')
if __name__ == "__main__":
    runpy.run_module('evaluation.smoothness.share_smoothness', run_name="__main__")
else:
    sys.modules[__name__] = importlib.import_module('evaluation.smoothness.share_smoothness')
