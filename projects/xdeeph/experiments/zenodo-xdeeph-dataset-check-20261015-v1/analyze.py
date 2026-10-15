from pathlib import Path
import json,sys,ast,time
import numpy as np,h5py
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import pdist
O=Path(__file__).resolve().parent;ROOT=O.parent.parent
sys.path.insert(0,str(ROOT/'code'))
from evaluation.physical_consistency import decode_graph_labels,decode_spatial_overlap
archives=json.loads((O/'archive-summary.json').read_text())
def save(v): (O/'comparison.json').write_text(json.dumps(v,indent=2,ensure_ascii=False))
def angles(m):
 theta,phi=np.deg2rad(m[:,2]),np.deg2rad(m[:,3]);return np.stack([np.sin(theta)*np.cos(phi),np.sin(theta)*np.sin(phi),np.cos(theta)],axis=1)
def moment_error(a,b):
 u,v=angles(a),angles(b)
 return {'flag_max_abs':float(abs(a[:,0]-b[:,0]).max()),'magnitude_max_abs_muB':float(abs(a[:,1]-b[:,1]).max()),'direction_max_deg':float(np.rad2deg(2*np.arcsin(np.minimum(1,np.linalg.norm(u-v,axis=1)/2))).max()),'vector_max_abs_muB':float(abs(a[:,1,None]*u-b[:,1,None]*v).max())}
def fitmetrics(a,b):
 a=np.asarray(a).ravel();b=np.asarray(b).ravel();alpha=np.vdot(a,b)/np.vdot(a,a);sel=abs(a)>1e-8
 return {'max_abs_difference':float(abs(b-a).max()),'rms_difference':float(np.sqrt(np.mean(abs(b-a)**2))),'relative_L2_difference':float(np.linalg.norm(b-a)/np.linalg.norm(a)),'best_graph_over_public_scalar_real':float(alpha.real),'best_graph_over_public_scalar_imag':float(alpha.imag),'median_abs_graph_over_public_ratio':float(np.median(abs(b[sel])/abs(a[sel]))),'ratio_mask_public_abs_gt':1e-8,'public_max_abs':float(abs(a).max()),'graph_max_abs':float(abs(b).max()),'scalar_fit_relative_residual':float(np.linalg.norm(b-alpha*a)/np.linalg.norm(b))}
results={'method':{'moment_tolerances':{'flag':0,'magnitude_muB':1e-6,'direction_deg':3e-5,'vector_component_muB':2e-6},'geometry_tolerance_angstrom':1e-8,'geometry_convention':'public lat.dat and site_positions.dat transposed to graph row-vector convention; same-element nearest assignment, no rotation, no rescaling; periodic image offsets tracked','hamiltonian_convention':'public HDF5 [Rx,Ry,Rz,1-based i,1-based j], spin-major matrix; graph decoded by decode_graph_labels; no symmetrization or unit conversion','scope':'one downloaded structure per material; all local graph structures scanned for geometry and moments; archive structure IDs compared as complete sets'},'materials':{}}
for material,typ in [('CrI3','HwithM'),('NiBr2','HSwithM')]:
 p=Path(archives[material]['sample_path']);source=Path(f'/data/home/deeph/work/xDeepH/{material}/graph/{material}-mag.train-{typ}.memory.npz')
 lat=np.loadtxt(p/'lat.dat').T;pos=np.loadtxt(p/'site_positions.dat').T;el=np.loadtxt(p/'element.dat',dtype=int).ravel();mom=np.loadtxt(p/'magmom.txt');orbs=[list(map(int,line.split())) for line in (p/'orbital_types.dat').read_text().splitlines() if line.strip()]
 with np.load(source,allow_pickle=True) as z:
  ids=z['__info__:all_structure_id'].astype(str).tolist();mapping=z['__info__:elements_orbital_map'].item();common=int(z['__info__:common_orbital_num']);n=len(ids)
  splitpath=ROOT/f'checkpoints/{material}/capacity-scan-gaussian-n96/dataset_split.json';split=json.loads(splitpath.read_text())
  public_ids=set(archives[material]['top_level']);gids=set(ids)
  r={'graph_path':str(source),'public_structure_count':archives[material]['structure_folders'],'local_structure_count':n,'metadata_structure_num':int(z['__info__:structure_num']),'split_path':str(splitpath),'split_counts':{k:len(v) for k,v in split.items()},'structure_ID_sets_equal':public_ids==gids,'public_only_IDs':sorted(public_ids-gids),'local_only_IDs':sorted(gids-public_ids),'sample_structure_id':p.name,'public_lattice_rows_angstrom':lat.tolist(),'public_positions_angstrom':pos.tolist(),'public_elements':el.tolist(),'public_orbital_map':{str(e):orbs[list(el).index(e)] for e in sorted(set(el))},'local_orbital_map':{str(k):v for k,v in mapping.items()},'spatial_orbitals_per_element':{str(k):sum(2*int(l)+1 for l in v) for k,v in mapping.items()},'has_public_overlap_file':(p/'overlaps.h5').exists(),'geometries':[],'moment_matches':[]}
  allpos=[];alllat=[];nearest=None
  for i,sid in enumerate(ids):
   gx=z[f'{i}:x'];gp=z[f'{i}:pos'];gl=z[f'{i}:lattice'].reshape(3,3)
   # Hungarian assignment with periodic images, separately constrained by element.
   frac=(pos[:,None,:]-gp[None,:,:])@np.linalg.inv(gl);images=np.rint(frac).astype(int);delta=pos[:,None,:]-gp[None,:,:]-images@gl
   costs=np.linalg.norm(delta,axis=2);costs[el[:,None]!=gx[None,:]]=1e10
   a,b=linear_sum_assignment(costs);assert np.array_equal(a,np.arange(len(el)))
   perm=b; shifts=images[a,b];err=moment_error(mom,z[f'{i}:magmom'][perm].astype(float))
   geo={'index':i,'structure_id':sid,'lattice_max_abs_angstrom':float(abs(gl-lat).max()),'position_max_abs_angstrom':float(abs(delta[a,b]).max()),'position_max_norm_angstrom':float(costs[a,b].max()),'sample_to_graph_permutation':perm.tolist(),'sample_minus_graph_image_shifts':shifts.tolist(),'orbital_basis_equal':all(orbs[j]==mapping[int(gx[perm[j]])] for j in range(len(el))),'moment_error':err}
   r['geometries'].append(geo)
   passed=err['flag_max_abs']==0 and err['magnitude_max_abs_muB']<=1e-6 and err['direction_max_deg']<=3e-5 and err['vector_max_abs_muB']<=2e-6
   if passed:r['moment_matches'].append(geo)
   if nearest is None or err['vector_max_abs_muB']<nearest['moment_error']['vector_max_abs_muB']:nearest=geo
   allpos.append(gp);alllat.append(gl)
  r['nearest_moment_structure']=nearest
  # Complete pairwise max component differences, and Euclidean atomic position difference.
  ap=np.stack(allpos);al=np.stack(alllat);refx=z['0:x'];same_order=all(np.array_equal(z[f'{i}:x'],refx) for i in range(n))
  r['local_geometry_variation']={'same_element_order_all':same_order,'lattice_pairwise_max_abs_angstrom':float(np.ptp(al,axis=0).max()),'positions_pairwise_max_abs_angstrom':float(np.ptp(ap,axis=0).max()),'positions_pairwise_max_atom_norm_angstrom':float(max(pdist(ap[:,j,:]).max() for j in range(ap.shape[1]))),'positions_vs_first_max_abs_angstrom':float(abs(ap-ap[0]).max()),'lattice_exactly_equal_all':bool(np.all(al==al[0])),'positions_exactly_equal_all':bool(np.all(ap==ap[0])),'position_distinct_exact_arrays':len({x.tobytes() for x in ap})}
  if r['moment_matches']:
   match=r['moment_matches'][0];i=match['index'];perm=np.array(match['sample_to_graph_permutation']);inv=np.argsort(perm);shifts=np.array(match['sample_minus_graph_image_shifts']);keys=z[f'{i}:edge_key'];counts=np.array([sum(2*int(l)+1 for l in mapping[int(x)]) for x in z[f'{i}:x']]);blocks=decode_graph_labels(z[f'{i}:label'],z[f'{i}:shape_mask'],keys,counts,common)
   sblocks=decode_spatial_overlap(z[f'{i}:overlap'],keys,counts,common) if f'{i}:overlap' in z.files else None
   comparisons=[];scomparisons=[];allh_a=[];allh_b=[];alls_a=[];alls_b=[];missing=[]
   with h5py.File(p/'hamiltonians.h5','r') as h:
    hlookup={tuple(ast.literal_eval(k)):k for k in h}
    sh=h5py.File(p/'overlaps.h5','r') if (p/'overlaps.h5').exists() else None
    slookup={tuple(ast.literal_eval(k)):k for k in sh} if sh else {}
    for e,key in enumerate(keys):
     a,b=int(inv[key[3]]),int(inv[key[4]]);R=key[:3]+shifts[a]-shifts[b];hk=(*map(int,R),a+1,b+1)
     if hk not in hlookup:missing.append(list(hk));continue
     v=h[hlookup[hk]][()];w=blocks[e];allh_a.append(v.ravel());allh_b.append(w.ravel());d=gp if False else z[f'{i}:pos'];dist=float(np.linalg.norm(d[key[4]]-d[key[3]]+key[:3]@z[f'{i}:lattice'].reshape(3,3)))
     comparisons.append({'graph_edge':key.tolist(),'public_key':list(hk),'distance_angstrom':dist,'shape':list(v.shape),'metrics':fitmetrics(v,w),'public_values_real':v.ravel()[:6].real.tolist(),'public_values_imag':v.ravel()[:6].imag.tolist(),'graph_values_real':w.ravel()[:6].real.tolist(),'graph_values_imag':w.ravel()[:6].imag.tolist()})
     if sh and sblocks is not None and hk in slookup:
      sv=sh[slookup[hk]][()];sw=sblocks[e];alls_a.append(sv.ravel());alls_b.append(sw.ravel());scomparisons.append({'graph_edge':key.tolist(),'metrics':fitmetrics(sv,sw)})
    if sh:sh.close()
    r['H_comparison']={'matched_structure_id':ids[i],'graph_edges':len(keys),'public_blocks':len(h),'compared_blocks':len(comparisons),'missing_keys':missing,'all_blocks':fitmetrics(np.concatenate(allh_a),np.concatenate(allh_b)),'onsite_examples':[c for c in comparisons if c['distance_angstrom']<1e-8][:3],'nearest_hopping_examples':sorted([c for c in comparisons if c['distance_angstrom']>=1e-8],key=lambda c:c['distance_angstrom'])[:6]}
    if alls_a:r['S_comparison']={'compared_blocks':len(alls_a),'all_blocks':fitmetrics(np.concatenate(alls_a),np.concatenate(alls_b)),'block_examples':scomparisons[:3]}
  else:r['H_comparison']={'status':'no matching magnetic structure found'}
  results['materials'][material]=r;save(results);print(material,'analysis complete',flush=True)
# Delete only freshly downloaded NiBr2 sample files, retaining their inspection and comparison data.
p=Path(archives['NiBr2']['sample_path']);deleted=[]
for f in p.iterdir():
 assert f.is_file() and f.parent==p
 deleted.append({'path':str(f),'bytes':f.stat().st_size});f.unlink()
p.rmdir();p.parent.rmdir();results['NiBr2_sample_cleanup']={'deleted_files':deleted,'deleted_bytes':sum(d['bytes'] for d in deleted),'reason':'task-downloaded reproducible sample; comparison finished','retained':'sample-inspection.json and comparison.json'}
results['CrI3_overlap_download']={'available_overlap_files':0,'transfer_estimate_bytes':None,'disk_estimate_bytes':None,'reason':'No S files in CrI3 archive; downloading this archive cannot provide CrI3 overlap matrices. No proposed download.'}
save(results)
