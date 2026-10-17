import json,csv,collections
from pathlib import Path
E=Path(__file__).resolve().parents[1];R=E.parents[1];C=E/'control'
load=lambda p:json.loads(p.read_text())
models=load(R/'experiments/supercell-size-test-20261015-v1/control/models.json')
g=load(R/'experiments/onsite-shift-correction-20261017-v1/control/models.json')[0];g['source']=g['source_model'];g['diffusion_iterations']=2;models.append(g)
models+=load(R/'experiments/smoothness-hopping-bands-20261014-v1/control/models.json')[:4]
old=list(csv.DictReader((R/'experiments/supercell-size-test-20261015-v1/C-mixed-batch.csv').open()))
worst=max((r for r in old if r['model']=='NiBr2-G160-short' and r['k']=='8' and r['corrected']=='True'),key=lambda r:float(r['hopping_MAE_u_eV']))
def strat(ids,n):
 groups=collections.defaultdict(list)
 for s in sorted(ids):groups[s.split('_')[0]].append(s)
 out=[]
 while len(out)<min(n,len(ids)):
  for p in sorted(groups):
   if groups[p]:out.append(groups[p].pop(0))
   if len(out)==min(n,len(ids)):break
 return out
for m in models:
 if m['material']=='CrI3':m['split']=str(Path(m['source']).parent/'dataset_split.json')
 s=load(Path(m['split']));tr=sorted(s['train']);va=sorted(s.get('validate',s.get('validation')));assert not set(tr)&set(va)
 m['train_ids']=tr;m['train16_ids']=strat(tr,16)
 if m['material']=='NiBr2':
  required=['103','11','111','112']+json.loads(worst['actual_batch_structure_ids'])+['99','92','95','89'];selected=list(dict.fromkeys(required));selected+= [x for x in va if x not in selected][:max(0,16-len(selected))];assert set(selected)<=set(va)
 else:selected=strat(va,16);assert len(set(x.split('_')[0] for x in selected))>=10
 m['validation_ids']=selected;m['pilot_ids']=['103','11'] if m['material']=='NiBr2' else selected[:2]
 m['graph']='/data/home/deeph/work/xDeepH/'+m['material']+'/graph/'+m['material']+'-mag.train-'+('HSwithM' if m['material']=='NiBr2' else 'HwithM')+'.memory.npz'
(C/'models.json').write_text(json.dumps(models,indent=2));(C/'matrix.json').write_text(json.dumps(dict(models=models,old_worst=worst,shapes={'d21':[[2,0],[0,1]],'d22':[[2,0],[0,2]],'d33':[[3,0],[0,3]],'s21':[[2,1],[0,1]],'s3':[[1,1],[-1,2]]}),indent=2))
print('models',len(models),'old worst',worst['structure_id'],worst['hopping_MAE_u_eV'])
