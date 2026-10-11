"""One-point NiBr2 reduction using the exact legacy aggregate.main calculation."""
from pathlib import Path
import numpy as np

def aggregate(old,plan,p,task):
 original_read=old.read
 bound_plan={**plan,'points':[{**p,'directory':str(task.scratch)}]}
 def read(path):return bound_plan if Path(path)==old.C/'plan.json' else original_read(path)
 initial={k:p[k] for k in ['label','material','basis','seed','epoch','mode','final_epoch','logged_validation_mae']}
 old.save(task.scratch/'summary.json',initial)
 reference=old.ROOT/'results/NiBr2/band-exchange-first-order-20261010-v1/analysis-data.npz'
 task.hashes[str(reference)]=old.sha(reference)
 source=(old.C/'aggregate.py').read_text();start=source.index('def main():');end=source.index('    summaries +=',start);body=source[start:end]
 body+="    return dict(bandrows=bandrows,blocks=blocks,checks=checks,perstruct=perstruct)\n"
 env=dict(t=old,ROOT=old.ROOT,C=old.C,OUT=task.dest,np=np,regress=old.regress,DELTA=old.DELTA,Path=Path)
 old.read=read
 try:
  exec(body,env);result=env['main']()
  summary=read(task.scratch/'summary.json');old.save(task.dest/'summary.json',summary)
  for key,name in [('bandrows','band-exchange-Huber.csv'),('blocks','onsite-contributions.csv'),('checks','attribution-closure.csv'),('perstruct','structure-energies-and-MAE.csv')]:old.write(task.dest/name,result[key])
 finally:old.read=original_read
