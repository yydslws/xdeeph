from pathlib import Path
import sys,json,ast
import numpy as np,h5py
O=Path(__file__).resolve().parent;sys.path.insert(0,str(O.parent.parent/'code'))
from evaluation.physical_consistency import decode_graph_labels,decode_spatial_overlap
exec((O/'analyze.py').read_text().split('results=')[0])
j=json.loads((O/'comparison.json').read_text());out={}
q14=np.array([0,1,2,4,5,3,7,8,6,11,13,9,12,10]);q19=np.r_[q14,[16,18,14,17,15]]
for m,r in j['materials'].items():
 idx=r['moment_matches'][0]['index'];p=O/'sample'/m/r['sample_structure_id'];result={}
 with np.load(r['graph_path'],allow_pickle=True) as z:
  mp=z['__info__:elements_orbital_map'].item();cnt=np.array([sum(2*int(l)+1 for l in mp[int(x)]) for x in z[f'{idx}:x']]);keys=z[f'{idx}:edge_key'];common=int(z['__info__:common_orbital_num'])
  for name,field,spin in [('hamiltonians.h5','label',True),('overlaps.h5','overlap',False)]:
   if not (p/name).exists():continue
   b=decode_graph_labels(z[f'{idx}:label'],z[f'{idx}:shape_mask'],keys,cnt,common) if spin else decode_spatial_overlap(z[f'{idx}:overlap'],keys,cnt,common)
   aa=[];bb=[];round_equal=True;unequal=0;total=0;cast_max_abs=0.;examples=[]
   with h5py.File(p/name,'r') as h:
    lookup={tuple(ast.literal_eval(k)):k for k in h}
    for key,v in zip(keys,b):
     n1,n2=cnt[key[3]],cnt[key[4]];q1=q14 if n1==14 else q19;q2=q14 if n2==14 else q19
     if spin:q1=np.r_[q1,q1+n1];q2=np.r_[q2,q2+n2]
     hk=(*map(int,key[:3]),int(key[3]+1),int(key[4]+1));a=h[lookup[hk]][()][np.ix_(q1,q2)];aa.append(a.ravel());bb.append(v.ravel());a32=a.astype(np.complex64 if spin else np.float32);v32=v.astype(np.complex64) if spin else v.real.astype(np.float32);unequal+=int(np.count_nonzero(a32!=v32));total+=a.size;cast_max_abs=max(cast_max_abs,float(abs(a32-v32).max()));dist=float(np.linalg.norm(z[f'{idx}:pos'][key[4]]-z[f'{idx}:pos'][key[3]]+key[:3]@z[f'{idx}:lattice'].reshape(3,3)));examples.append({'graph_key':key.tolist(),'distance_angstrom':dist,'shape':list(a.shape),'metrics':fitmetrics(a,v),'public_real':a.ravel()[:6].real.tolist(),'graph_real':v.ravel()[:6].real.tolist(),'public_imag':a.ravel()[:6].imag.tolist(),'graph_imag':v.ravel()[:6].imag.tolist()})
   result['H' if spin else 'S']={'blocks':len(b),'metrics':fitmetrics(np.concatenate(aa),np.concatenate(bb)),'graph_equals_public_cast_to_float32':unequal==0,'unequal_float32_entries':unequal,'total_entries':total,'max_abs_difference_after_float32_cast':cast_max_abs,'onsite_examples':[e for e in examples if e['distance_angstrom']<1e-8][:3],'nearest_hopping_examples':sorted([e for e in examples if e['distance_angstrom']>1e-8],key=lambda x:x['distance_angstrom'])[:6],'spatial_graph_to_public_0based_14':q14.tolist(),'spatial_graph_to_public_0based_19':q19.tolist(),'method':'Fixed pure orbital permutation, identical for both materials and both spin sectors; NO fitted phases, NO scalar rescaling. H-derived permutation applied to S independently.'}
 out[m]=result
(O/'convention-validation.json').write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2),flush=True)
