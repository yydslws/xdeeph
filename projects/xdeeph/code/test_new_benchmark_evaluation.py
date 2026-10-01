#!/share/lws/environments/deeph/bin/python
"""Compatibility entrypoint. Current implementation: tests.current.test_new_benchmark_evaluation."""
import importlib
import runpy
import sys
sys.path.insert(0, '/share/lws/projects/xdeeph/code')
if __name__ == "__main__":
    runpy.run_module('tests.current.test_new_benchmark_evaluation', run_name="__main__")
else:
    sys.modules[__name__] = importlib.import_module('tests.current.test_new_benchmark_evaluation')
