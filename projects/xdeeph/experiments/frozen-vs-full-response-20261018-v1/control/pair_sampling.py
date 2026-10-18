"""Outcome-independent, nested stratified sampling fixed by amendment."""
from response_core import *
PAIR_MODELS=[0,5,8,9]
BINS=[0,60,90,120,180.00001]
def prepare():
 assert not list((E/'pairs').glob('**/statistics.json'))
 assert not (C/'pair-sampling.json').exists()
 rng=np.random.Generator(np.random.PCG64(2026101804));rows=list(csv.DictReader((E/'same-geometry-pairs.csv').open()));manifest=dict(seed=2026101804,bins_deg=[0,60,90,120,180],materials={},models=PAIR_MODELS)
 for mat in ['NiBr2','CrI3']:
  strata=[[] for _ in range(4)]
  for r in rows:
   if r['material']==mat:
    k=int(np.searchsorted(BINS,float(r['angle_rms_deg']),side='right')-1);strata[k].append(dict(r,stratum=k))
  for k,s in enumerate(strata):
   s.sort(key=lambda r:(r['id1'],r['id2']));strata[k]=[s[i] for i in rng.permutation(len(s))]
  used=[0]*4;chosen=[]
  while len(chosen)<min(2000,sum(map(len,strata))):
   for k,s in enumerate(strata):
    if used[k]<len(s) and len(chosen)<2000:
     r=s[used[k]];used[k]+=1;chosen.append(dict(r,sample_order=len(chosen)+1))
  rec=dict(capacity=list(map(len,strata)),stages={})
  for stage in [500,2000]:
   selected=chosen[:stage];path=C/f'pairs-sampled-{mat}-{stage}.csv';csvout(path,selected)
   rec['stages'][str(stage)]=dict(path=str(path),sha256=sha(path),count=len(selected),stratum_counts=[sum(int(r['stratum'])==k for r in selected) for k in range(4)])
   previous=set((r['id1'],r['id2']) for r in chosen[:500]) if stage==2000 else set()
   new=[r for r in selected if (r['id1'],r['id2']) not in previous];prior_endpoints={r[q] for r in chosen[:500] for q in ['id1','id2']} if stage==2000 else set();allendpoints={r[q] for r in selected for q in ['id1','id2']};indices={r['id1']:int(r['index1']) for r in rows if r['material']==mat};indices.update({r['id2']:int(r['index2']) for r in rows if r['material']==mat})
   tasks=[]
   for sid in sorted(allendpoints):
    partners=sorted(r['id2'] for r in new if r['id1']==sid)
    if partners or sid not in prior_endpoints:tasks.append(dict(id=sid,index=indices[sid],partners=partners))
   taskpath=C/f'pair-tasks-{mat}-{stage}.json';save(taskpath,tasks);rec['stages'][str(stage)].update(tasks_path=str(taskpath),tasks=len(tasks))
  manifest['materials'][mat]=rec
 save(C/'pair-sampling.json',manifest);return manifest
if __name__=='__main__':print(prepare())
