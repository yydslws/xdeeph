from tasklib import *
import sensitivity_core as core
from scipy import linalg
from concurrent.futures import ProcessPoolExecutor

def one(ti):
 result=core.sensitivity_one(ti);g=core.G;sid=g['inp']['train'][ti];label=core.w.npy(g['z'],f'{g["ix"][sid]}:label.npy');hb=core.pc.decode_graph_labels(label,g['shape'],g['keys'],g['counts'],g['common']);hk,_,_=core.pc.assemble_bloch(hb,g['keys'],g['counts'],g['lat'],g['points']);gaps=[];test=[]
 for k,(h,s) in enumerate(zip(hk,g['sk'])):
  h=(h+h.conj().T)/2
  ev,c=linalg.eigh(h,s,subset_by_index=[98,288],driver='gvx',check_finite=False)
  gaps.append(dict(structure_id=sid,k_index=k,gap_108_109=float(ev[10]-ev[9]),gap_288_289=float(ev[190]-ev[189])))
  if ti==0 and k==0:
   rng=np.random.default_rng(20261012);d=rng.normal(size=h.shape)+1j*rng.normal(size=h.shape);d=(d+d.conj().T)/2;d/=np.linalg.norm(d,2);p=c[:,10:190]@c[:,10:190].conj().T;linear=float(np.trace(p@d).real);e0=float(ev[10:190].sum())
   for amp in [1e-3,3e-4,1e-4,3e-5,1e-5]:
    ee=linalg.eigh(h+amp*d,s,subset_by_index=[108,287],eigvals_only=True,driver='gvx',check_finite=False);exact=float(ee.sum()-e0);err=exact-amp*linear;test.append(dict(structure_id=sid,k_index=k,amplitude=amp,perturbation_spectral_norm=amp,exact_energy_change=exact,first_order_change=amp*linear,remainder=err,abs_remainder=abs(err),remainder_over_amplitude_squared=err/amp**2))
 return result,gaps,test
if __name__=='__main__':
 (E/'sensitivities').mkdir(exist_ok=False)
 with ProcessPoolExecutor(max_workers=8,initializer=core.initialize) as pool:
  rows=[];gaps=[];tests=[]
  for i,(r,g,t) in enumerate(pool.map(one,range(300))):
   rows.append(r);gaps+=g;tests+=t
   if i%10==0:print('sensitivity',i,flush=True)
 csvout(E/'boundary-gaps.csv',gaps);csvout(E/'numerical-validation.csv',tests)
 summary={}
 for key in ['gap_108_109','gap_288_289']:
  v=np.array([r[key] for r in gaps]);summary[key]=dict(minimum=float(v.min()),quantiles={str(q):float(np.quantile(v,q)) for q in [0,.01,.05,.25,.5,.75,.95,.99,1]},near_degenerate_threshold=1e-5,near_degenerate_count=int((v<1e-5).sum()),units='original Hamiltonian energy unit')
 near=[r for r in gaps if min(r['gap_108_109'],r['gap_288_289'])<1e-5]
 if near:csvout(E/'near-degenerate-boundaries.csv',near)
 else:(E/'near-degenerate-boundaries.csv').write_text('structure_id,k_index,gap_108_109,gap_288_289\n')
 save(E/'boundary-gap-summary.json',summary);save(E/'sensitivity-completion.json',dict(done=True,quality=rows,structures=300,k_points=16,bands=[109,288],numerical_validation=tests,near_degenerate_threshold=1e-5))
