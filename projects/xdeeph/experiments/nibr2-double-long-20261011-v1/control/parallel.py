"""Disjoint Slurm array tasks; stats-only storage and original scoring are unchanged."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import evaluate as e
index=int(sys.argv[1]);assert 0<=index<21*len(e.load(e.C/'evaluation-models.json'))
checkpoint,part=divmod(index,21);model=e.load(e.C/'evaluation-models.json')[checkpoint]
if part<20:e.wide(model,part,e.E/'metrics/wide'/model['id']/e.T[part]['structure_id'])
else:e.mechanism(model)
