import ast,json,sys,time
from pathlib import Path
import numpy as np,h5py
from scipy.optimize import linear_sum_assignment
O=Path(__file__).resolve().parent;sys.path.insert(0,str(O.parent.parent/'code'))
from evaluation.physical_consistency import decode_graph_labels,decode_spatial_overlap
exec((O/'analyze.py').read_text().split('results=')[0])
results=json.loads((O/'direct-comparison.json').read_text())
for material,typ in [('CrI3','HwithM'),('NiBr2','HSwithM')]:
 r=results['materials'][material];p=O/'sample'/material/r['sample_structure_id']
 with np.load(r['graph_path'],allow_pickle=True) as z,h5py.File(p/'hamiltonians.h5','r') as h:
  idx=r['moment_matches'][0]['index'];keys=z[f'{idx}:edge_key'];els=z[f'{idx}:x'];mp=z['__info__:elements_orbital_map'].item();counts=np.array([sum(2*int(l)+1 for l in mp[int(e)]) for e in els]);common=int(z['__info__:common_orbital_num']);hb=decode_graph_labels(z[f'{idx}:label'],z[f'{idx}:shape_mask'],keys,counts,common);lookup={tuple(ast.literal_eval(k)):k for k in h};nmap={int(e):int(counts[list(els).index(e)]) for e in set(els)}
  onsite={int(k[3]):e for e,k in enumerate(keys) if np.all(k[:3]==0) and k[3]==k[4]}
  permutations={};assignment_costs={}
  for el,n in nmap.items():
   pub=[];gra=[]
   for atom in np.where(els==el)[0]:
    a=h[str([0,0,0,int(atom+1),int(atom+1)])][()];b=hb[onsite[int(atom)]]
    # A signed permutation preserves the sorted absolute row entries and diagonal.
    pub.append(np.concatenate([np.sort(abs(a),axis=1),abs(np.diag(a))[:,None]],axis=1));gra.append(np.concatenate([np.sort(abs(b),axis=1),abs(np.diag(b))[:,None]],axis=1))
   pub=np.concatenate(pub,axis=1);gra=np.concatenate(gra,axis=1)
   cost=np.linalg.norm(gra[:,None,:]-pub[None,:,:],axis=2);ii,jj=linear_sum_assignment(cost);permutations[el]=jj;assignment_costs[str(el)]={'graph_to_public_spinful_indices':jj.tolist(),'max_signature_error':float(cost[ii,jj].max()),'spin_preserved':bool(np.all(jj//n==np.arange(2*n)//n))}
  offsets={};off=0
  for el,n in sorted(nmap.items()):offsets[el]=off;off+=2*n
  C=np.zeros((off,off),complex);pairs=[]
  for edge,(key,b) in enumerate(zip(keys,hb)):
   hk=(*map(int,key[:3]),int(key[3]+1),int(key[4]+1));a=h[lookup[hk]][()];el1,el2=int(els[key[3]]),int(els[key[4]]);a=a[np.ix_(permutations[el1],permutations[el2])];s1=slice(offsets[el1],offsets[el1]+len(a));s2=slice(offsets[el2],offsets[el2]+a.shape[1]);C[s1,s2]+=a.conj()*b;pairs.append((a,b,s1,s2))
  # Phase synchronization using all matching H blocks. A global phase is immaterial.
  norm=np.abs(C);phaseC=np.divide(C,norm,out=np.zeros_like(C),where=norm>1e-10);phaseC=(phaseC+phaseC.conj().T)/2
  val,vec=np.linalg.eigh(phaseC);phase=vec[:,-1];phase/=abs(phase);phase/=phase[0]
  corrected=[];graph=[];examples=[]
  for key,(a,b,s1,s2) in zip(keys,pairs):
   a=phase[s1,None]*a*phase[None,s2].conj();corrected.append(a.ravel());graph.append(b.ravel());dist=float(np.linalg.norm(z[f'{idx}:pos'][key[4]]-z[f'{idx}:pos'][key[3]]+key[:3]@z[f'{idx}:lattice'].reshape(3,3)))
   examples.append({'graph_key':key.tolist(),'distance_angstrom':dist,'shape':list(a.shape),'metrics':fitmetrics(a,b),'transformed_public_real':a.ravel()[:8].real.tolist(),'transformed_public_imag':a.ravel()[:8].imag.tolist(),'graph_real':b.ravel()[:8].real.tolist(),'graph_imag':b.ravel()[:8].imag.tolist()})
  audit={'method':'Infer signed orbital permutation from onsite sorted absolute row signatures and diagonal; infer unit phases from correlations of all H blocks; transform H_public and independently apply the spatial transform to S_public. No scaling or symmetrization.','per_element_permutation':assignment_costs,'per_element_phase':{str(el):{'real':phase[off:off+2*nmap[el]].real.tolist(),'imag':phase[off:off+2*nmap[el]].imag.tolist()} for el,off in offsets.items()},'H_all_blocks':fitmetrics(np.concatenate(corrected),np.concatenate(graph)),'onsite_examples':[e for e in examples if e['distance_angstrom']<1e-8][:3],'nearest_hopping_examples':sorted([e for e in examples if e['distance_angstrom']>1e-8],key=lambda x:x['distance_angstrom'])[:6]}
  if (p/'overlaps.h5').exists():
   sb=decode_spatial_overlap(z[f'{idx}:overlap'],keys,counts,common);aa=[];bb=[]
   with h5py.File(p/'overlaps.h5','r') as sh:
    for key,b in zip(keys,sb):
     hk=(*map(int,key[:3]),int(key[3]+1),int(key[4]+1));a=sh[lookup[hk]][()];el1,el2=int(els[key[3]]),int(els[key[4]]);n1,n2=nmap[el1],nmap[el2];q1,q2=permutations[el1][:n1]%n1,permutations[el2][:n2]%n2;d1,d2=phase[offsets[el1]:offsets[el1]+n1],phase[offsets[el2]:offsets[el2]+n2];a=d1[:,None]*a[np.ix_(q1,q2)]*d2[None,:].conj();aa.append(a.ravel());bb.append(b.ravel())
   audit['S_all_blocks_using_H_derived_transform']=fitmetrics(np.concatenate(aa),np.concatenate(bb))
  r['orbital_convention_audit']=audit;results['materials'][material]=r;save(results);print(material,json.dumps(audit['H_all_blocks']),flush=True)
(O/'orbital-audit-ready').touch()
# Keep this allocation available until review of its results, before final hashes.
t=time.time()
while not (O/'review-complete').exists():
 if time.time()-t>5000:raise TimeoutError('Review timed out')
 time.sleep(5)
p=O/'sample/NiBr2/1';deleted=[]
for f in p.iterdir():deleted.append({'path':str(f),'bytes':f.stat().st_size});f.unlink()
p.rmdir();p.parent.rmdir();results['NiBr2_sample_cleanup']['second_download_deleted_files']=deleted;results['NiBr2_sample_cleanup']['total_deleted_bytes_both_passes']=results['NiBr2_sample_cleanup']['deleted_bytes']+sum(x['bytes'] for x in deleted);save(results)
