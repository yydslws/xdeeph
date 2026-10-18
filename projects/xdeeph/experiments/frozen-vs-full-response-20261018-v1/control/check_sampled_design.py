"""Check frozen samples, adaptive decision, and outcome aggregation on temporary fixtures."""
from response_core import *
import tempfile
from pair_sampling import PAIR_MODELS
import sampled_pair_aggregate as a
from amendment_protection import approved_amendment
assert os.environ.get('SLURM_JOB_ID');manifest=json.loads((C/'pair-sampling.json').read_text());checks={}
for mat,d in manifest['materials'].items():
 lists={stage:list(csv.DictReader(Path(d['stages'][str(stage)]['path']).open())) for stage in [500,2000]}
 assert all(sha(Path(v['path']))==v['sha256'] for v in d['stages'].values());assert lists[2000][:500]==lists[500];assert len({(r['id1'],r['id2']) for r in lists[2000]})==2000
 for st,rows in lists.items():
  assert all(float(r['angle_rms_deg'])>=0 and float(r['angle_rms_deg'])<=180 for r in rows)
  counts=[sum(int(r['stratum'])==k for r in rows) for k in range(4)];assert counts==d['stages'][str(st)]['stratum_counts'];assert all(v<=cap for v,cap in zip(counts,d['capacity']))
 checks[mat]=dict(nested=True,unique=True,counts_500=d['stages']['500']['stratum_counts'],counts_2000=d['stages']['2000']['stratum_counts'])
assert approved_amendment(C/'predeclared.md',json.loads((C/'predeclared-amendment.json').read_text())['original_sha256'])
with tempfile.TemporaryDirectory(prefix='fvf-sampled-design-') as td:
 test=Path(td);a.E=test;a.C=test/'control';a.C.mkdir();a.cache_key=lambda m,source,sid:'synthetic';a.cache_path=lambda m,source,sid:test/'cache'/(m['material']+'-DFT' if source=='DFT' else m['id'])/(sid+'.json')
 rows=[dict(id1=f'a{i}',id2=f'b{i}',geometry=i%4,angle_rms_deg=80,stratum=1) for i in range(24)]
 for mat in ['NiBr2','CrI3']:
  csvout(a.C/f'pairs-sampled-{mat}-500.csv',rows);save(a.C/f'pair-tasks-{mat}-500.json',[dict(id=f'{v}{i}') for i in range(24) for v in ['a','b']])
 for mi in PAIR_MODELS:
  m=MS[mi];sources=['model','DFT'] if mi in [0,8] else ['model']
  for i in range(24):
   x=float(i-12)
   for prefix in ['a','b']:
    sid=f'{prefix}{i}';root=test/'pairs-500'/m['id']/sid;partners=[f'b{i}'] if prefix=='a' else [];values={}
    for source in sources:
     value=x if source=='DFT' else .7*x+.4;values[source]=dict(frozen_energy_eV=[-value/1000] if partners else [])
     save(a.cache_path(m,source,sid),dict(key='synthetic',full_energy_eV=0.))
    save(root/'statistics.json',dict(id1=sid,partners=partners,sources=values));save(root/'completion.json',dict(done=True));save(root/'run/receipt.json',dict(scratch_deleted=True))
 result=a.aggregate(500);assert sum(r.get('included',False) for r in result)==4
 for r in result:
  if r.get('included'):assert r['complete'] and abs(r['regression']['slope']-.7)<1e-10 and abs(r['regression']['R2']-1)<1e-10
 decisions=a.decide();assert all(not d['expand'] for d in decisions.values())
 original_intervals=a.intervals
 a.intervals=lambda *args,**kwargs:dict(slope=[.6,.8],R2=[.99,1.],intercept_meV=[.3,.5])
 decisions=a.decide();assert all(d['expand'] and d['final_stage']==2000 for d in decisions.values())
 a.intervals=original_intervals
 for mat in ['NiBr2','CrI3']:
  csvout(a.C/f'pairs-sampled-{mat}-2000.csv',rows);save(a.C/f'pair-tasks-{mat}-2000.json',[])
 assert all(r['complete'] for r in a.aggregate()),'Extension must reuse the first-stage energies and frozen pairs'
 # A missing source completion must invalidate the final regression.
 save(test/'pairs-500'/MS[0]['id']/'b0/run/receipt.json',dict(scratch_deleted=False));assert not a.summarize(0,500)['complete']
 checks['synthetic']=dict(slope=.7,R2=1.,adaptive_stop=True,adaptive_expand=True,extension_reuses_stage1=True,incomplete_source_rejected=True,unassigned_models=6)
save(E/'sampled-design-checks.json',dict(passed=True,checks=checks))
