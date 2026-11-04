"""Same evaluator, direct original checkpoint path, endpoint validation only."""
import sys,json
from pathlib import Path
C=Path(__file__).resolve().parent;sys.path.insert(0,str(C))
import evaluate as ev
ms=ev.load(C/'models.json');original=ev.load(C/'endpoints.json')[int(sys.argv[1])];built=[m for m in ms if m['alpha'] in [0.,1.]][int(sys.argv[1])]
m=dict(built,**{k:original[k] for k in ['source_model','kind','epoch','split']},id='original-r3-'+built['id'],direct_checkpoint=True,capture_native=True)
oldload=ev.swa.load
ev.swa.load=lambda p:[m] if Path(p)==C/'models.json' else oldload(p)
ev.swa.infer(0,int(sys.argv[2]))
