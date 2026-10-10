import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import ast,importlib.util,json,zipfile
from pathlib import Path
from collections import deque
import numpy as np
R=Path('/share/lws/projects/xdeeph');O=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('old',R/'experiments/fp64-mechanism-20261009/analyze.py');old=importlib.util.module_from_spec(spec);spec.loader.exec_module(old);npy=old.npy
node=next(x for x in ast.parse((O/'analyze.py').read_text()).body if isinstance(x,ast.FunctionDef) and x.name=='geometry');exec(compile(ast.Module(body=[node],type_ignores=[]),str(O/'analyze.py'),'exec'))
for mat,run,cuts in [('CrI3','capacity-scan-gaussian-n160',[1,3.5,5.5,6.5]),('NiBr2','capacity-scan-gaussian-n96',[1,3,4])]:
 m=json.loads((R/'results'/mat/'se-taylor-v1-fp64'/run/'manifest.json').read_text())
 for st in m['structures']:
  parts,hops,real,eid,valid=geometry(m,st['structure_id']);selected=valid&parts['hopping'][eid];v=real[eid][selected];bins=np.searchsorted(cuts,v,side='right');prev=json.loads((O/'layer-definitions.json').read_text())[mat]['real_boundaries_A'];oldbins=np.searchsorted(prev,v,side='right')
  print(mat,st['structure_id'],'range',min(v),max(v),'fixed_counts',[int((bins==b).sum()) for b in range(len(cuts)+1)],'quantile_counts',[int((oldbins==b).sum()) for b in range(len(prev)+1)],flush=True)
