#!/share/lws/environments/deeph/bin/python
"""Compatibility entrypoint. Current implementation: analysis.analyze_nibr2_radial_response."""
import importlib
import runpy
import sys
sys.path.insert(0, '/share/lws/projects/xdeeph/code')
if __name__ == "__main__":
    runpy.run_module('analysis.analyze_nibr2_radial_response', run_name="__main__")
else:
    sys.modules[__name__] = importlib.import_module('analysis.analyze_nibr2_radial_response')
