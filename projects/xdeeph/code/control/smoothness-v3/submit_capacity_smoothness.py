#!/share/lws/environments/deeph/bin/python
"""DO NOT USE FOR NEW EXPERIMENTS. Archived reproduction entrypoint."""
import os
import runpy
import sys
if os.environ.get("XDEEPH_ALLOW_LEGACY") != "1":
    raise RuntimeError("DO NOT USE FOR NEW EXPERIMENTS. For historical reproduction set XDEEPH_ALLOW_LEGACY=1; retained source: /share/lws/projects/xdeeph/code/legacy/implementation-snapshots/control/smoothness-v3/submit_capacity_smoothness.py")
sys.path.insert(0, '/share/lws/projects/xdeeph/code/legacy/implementation-snapshots/control/smoothness-v3')
runpy.run_path('/share/lws/projects/xdeeph/code/legacy/implementation-snapshots/control/smoothness-v3/submit_capacity_smoothness.py', run_name="__main__")
