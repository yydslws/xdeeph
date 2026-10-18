"""Synthetic known-response check; fixtures never enter experiment result paths."""
from response_core import *
from fast_workflow import corrected_paths
import fvf_aggregate as a
from pair_aggregate import regress,intervals
import tempfile
assert os.environ.get('SLURM_JOB_ID')
rec=dict(x=np.array([28,28,35]),pos=np.array([[0.,0,0],[1.,0,0],[.5,1,0]]),lattice=np.eye(3)*10,magmom=np.array([[0.,1.,24.,50.],[0.,1.,104.,85.],[0.,.2,44.,120.]]));states,meta=corrected_paths(rec);u=unit(rec);base=float(u[0]@u[1]);meta['global_full_rotates_ligand_moments']=True
with tempfile.TemporaryDirectory(prefix='fvf-synthetic-aggregation-') as folder:
 testroot=Path(folder);a.E=testroot;a.MS=[dict(id='SYNTHETIC_ONLY',material='NiBr2')];a.SEL={'NiBr2':dict(selected=[dict(id=str(i)) for i in range(4)])};a.root_for=lambda phase,mid,sid:testroot/phase/mid/sid
 for i,J in enumerate([.6,.7,.8,.9]):
  rows=[]
  for s in states:
   if s['kind'] in ['original','zero']:continue
   ee=-2*J*(s['v'][0]@s['v'][1]-base);r={k:v for k,v in s.items() if k!='v'};r.update(delta_frozen_meV=ee,delta_full_meV=1.3*ee,relax_meV=.3*ee,blocks_meV={'onsite_scalar/spin0/Ni_d':.3*ee});rows.append(r)
  phase='pilot' if i<2 else 'full';root=testroot/phase/'SYNTHETIC_ONLY'/str(i);save(root/'statistics.json',dict(rows=rows,meta=meta));save(root/'completion.json',dict(done=True));save(root/'run/receipt.json',dict(scratch_deleted=True))
 result=a.local_summary()[0];assert result['complete'] and abs(result['ratio']-1.3)<1e-12;assert max(abs(v-1.3) for v in result['ratio_CI'])<1e-12;assert abs(result['first_order_closure']-1)<1e-12 and abs(result['energy_closure']-1)<1e-12;assert (testroot/'energy-block-contributions.csv').stat().st_size>0
 save(testroot/'full/SYNTHETIC_ONLY/3/run/receipt.json',dict(scratch_deleted=False));assert not a.local_summary()[0]['complete'],'Unfinalized task must not count as complete'
x=np.linspace(-2,3,40);y=.7*x+.4;r=regress(x,y);bs=intervals(x,y);assert abs(r['slope']-.7)<1e-12 and abs(r['intercept_meV']-.4)<1e-12 and abs(r['R2']-1)<1e-12;assert max(abs(v-.7) for v in bs['slope'])<1e-12
save(E/'aggregation-method-checks.json',dict(passed=True,fixture='synthetic Heisenberg response, four structures; outside experiment result tree',ratio=result['ratio'],ratio_CI=result['ratio_CI'],first_order_closure=result['first_order_closure'],energy_closure=result['energy_closure'],OLS_known_slope=r,bootstrap_OLS_slope_CI=bs['slope']))
