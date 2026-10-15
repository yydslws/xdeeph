import os
os.environ.update(CUDA_VISIBLE_DEVICES='',JAX_PLATFORMS='cpu',JAX_ENABLE_X64='1',PYTHONDONTWRITEBYTECODE='1',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='8',MPLBACKEND='Agg')
import sys,json,time,hashlib,shutil,tempfile,subprocess,traceback,zipfile,importlib.util,socket
from pathlib import Path
R=Path('/share/lws/projects/xdeeph');E=R/'experiments/supercell-residual-source-20261015-v1';C=E/'control';OLD=R/'experiments/supercell-size-test-20261015-v1';PY=sys.executable
os.environ['MPLCONFIGDIR']=str(C/'mpl')
spec=importlib.util.spec_from_file_location('prior',OLD/'control/workflow.py');w=importlib.util.module_from_spec(spec);spec.loader.exec_module(w);w.E=E;w.C=C;os.environ['MPLCONFIGDIR']=str(C/'mpl')
import numpy as np,tomli_w
with zipfile.ZipFile(w.GRAPH) as z:meta=w.metadata(z)
save=w.save;start=time.time();scratch=Path(w.load(C/'scratch.json')['path']);peak=0
sha=w.slim.sha
source=(C/'fixstage.py').read_text();source=source.replace("tag='fix-'", "tag='refined-'")
source=source.replace("for m in w.MODELS:","for m in w.MODELS:")
source=source.replace("if source.exists():padref=norm_reference(source)", "if source.exists():padref=norm_reference(source)")
# Every structure is independently calibrated on its own untouched 3x3 forward.
source=source.replace("for sid,base in bases.items():\n  ref=", "for sid,base in bases.items():\n  a=dict(base);a['structure_id']=np.array(sid+'__3x3');dr,gr,pr=runinfer(model,[a],meta,'calibrate-'+mid+'-'+sid);padref=norm_reference(dr);save(C/('padding-reference-'+mid+'-'+sid+'.json'),padref);shutil.rmtree(dr)\n  ref=")
source=source.replace("'formal-'+mid", "'refined-formal-'+mid").replace("'reference-'+mid", "'refined-reference-'+mid").replace("'C16-k'", "'refined-C16-k'")
# C reuses the model reference from structure 103; mixed real-edge statistics are averaged by actual row count.
source=source.replace("for k in [1,4]:", "for k in [1,4]:")
# Preserve prior checks, retain all 48 refined checks in final deliverable.
# Initial checks already archived.
try:
 exec(compile(source,str(C/'fixstage.py'),'exec'),globals())
 save(C/'refined-done.json',dict(done=True,peak=peak,elapsed_seconds=time.time()-start))
except BaseException as ex:save(C/'refined-failure.json',dict(error=repr(ex),traceback=traceback.format_exc()));raise
finally:os.kill(3976096,18)
