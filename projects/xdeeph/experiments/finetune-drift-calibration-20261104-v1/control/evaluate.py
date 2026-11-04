"""Frozen validation H MAE, reusing radius inference and SWA metric exactly."""
import os,sys,json,hashlib,importlib.util
from pathlib import Path
R=Path('/share/lws/projects/xdeeph');E=Path(__file__).resolve().parents[1];C=E/'control'
spec=importlib.util.spec_from_file_location('radius_reuse',R/'experiments/weight-interpolation-radius-20261104-v1/control/evaluate.py');ev=importlib.util.module_from_spec(spec);spec.loader.exec_module(ev)
ev.E=E;ev.C=C
def frozen():assert hashlib.sha256((C/'predeclared.md').read_bytes()).hexdigest()==json.loads((C/'predeclared-sha256.json').read_text())['sha256']
ev.frozen=frozen;ev.swa.E=E;ev.swa.C=C;ev.swa.infer_task=ev.infer_task
if __name__=='__main__':
 assert os.environ.get('SLURM_JOB_ID');frozen()
 # Only validation chunks6,7: the existing metric callback never computes energies for these.
 ev.swa.infer(int(sys.argv[1]),int(os.environ['SLURM_ARRAY_TASK_ID']))
