import os,sys,json,zipfile,io,itertools,subprocess,ast
from pathlib import Path
import numpy as np,h5py
E=Path(__file__).resolve().parents[1];R=E.parents[1];GRAPH=Path('/data/home/deeph/work/xDeepH/CrI3/graph/CrI3-mag.train-HwithM.memory.npz');INSTALL=Path('/share/lws/environments/openmx-3.9-overlap')
def rd(z,k):return np.load(io.BytesIO(z.read(k+'.npy')),allow_pickle=True)
def payload(z,i):return {n.split(':',1)[1][:-4]:rd(z,n[:-4]) for n in z.namelist() if n.startswith(str(i)+':')}
def source():
 with zipfile.ZipFile(GRAPH) as z:
  ids=list(map(str,rd(z,'__info__:all_structure_id')));meta={n[:-4]:rd(z,n[:-4]) for n in z.namelist() if n.startswith('__')};ref=payload(z,0)
 return ids,meta,ref

def mean_geometry():
 ids,meta,base=source();seen={};mom=[]
 split=json.loads((R/'checkpoints/CrI3/capacity-scan-gaussian-n160/dataset_split.json').read_text());train=set(split['train']);lats=[]
 with zipfile.ZipFile(GRAPH) as z:
  for i,sid in enumerate(ids):
   if sid in train:
    mag=rd(z,f'{i}:magmom');x=rd(z,f'{i}:x');mom.extend(mag[x==24,1])
   prefix=sid.split('_')[0]
   if prefix in seen:continue
   lat=rd(z,f'{i}:lattice').reshape(3,3);x=rd(z,f'{i}:x');assert np.array_equal(x,base['x']);assert np.array_equal(lat,base['lattice'].reshape(3,3));seen[prefix]=rd(z,f'{i}:pos')
 assert len(seen)==100
 mean=np.mean(list(seen.values()),axis=0);lat=base['lattice'].reshape(3,3);plat=lat.copy()/np.array([2,2,1])[:,None];inv=np.linalg.inv(plat);frac=mean@inv;groups=[];assigned=set()
 for i in range(32):
  if i in assigned:continue
  ix=[]
  for j in range(32):
   df=frac[j]-frac[i];df[:2]-=np.rint(df[:2])
   if base['x'][j]==base['x'][i] and np.linalg.norm(df@plat)<.12:ix.append(j)
  assert len(ix)==4,ix;groups.append(ix);assigned.update(ix)
 assert len(groups)==8
 motifs=[];els=[];residual=[]
 for ix in groups:
  p=mean[ix];df=(p-p[0])@inv;sh=np.zeros_like(df);sh[:,:2]=np.rint(df[:,:2]);fold=p-sh@plat;center=fold.mean(axis=0);motifs.append(center);els.append(int(base['x'][ix[0]]));residual.extend(np.linalg.norm(fold-center,axis=1))
 # Convert 120 degree to 60 degree lattice, preserving Cartesian motif and all periodic images.
 plat[1]*=-1;motifs=np.array(motifs);els=np.array(els);z0=motifs[els==24,2].mean();a=np.linalg.norm(plat[0]);C=16*(plat[0]+plat[1]);T=plat[0]-plat[1];assert abs(np.linalg.norm(C)-16*np.sqrt(3)*a)<1e-4
 # 32 representatives for integer quotient of (16,16),(1,-1).
 cells=np.array([[i,0,0] for i in range(32)]);pos=np.concatenate([motifs+c@plat for c in cells]);x=np.tile(els,32);u=pos@(C/np.linalg.norm(C));v=pos@(T/np.linalg.norm(T));theta=2*np.pi*u/np.linalg.norm(C);h=pos[:,2]-z0;h[x==24]=0;radius=np.linalg.norm(C)/(2*np.pi);tube=np.c_[(radius+h)*np.cos(theta),(radius+h)*np.sin(theta),np.mod(v,np.linalg.norm(T))];vac=2*(radius+max(h))+20;tlat=np.diag([vac,vac,np.linalg.norm(T)]);tube[:,:2]+=vac/2
 assert len(x)==256 and np.sum(x==24)==64
 def distances(pos,x,lat,first,second,n):
  ds=[]
  shifts=np.array(list(itertools.product(range(-1,2),repeat=3)))@lat
  for i in np.where(x==first)[0]:
   candidates=np.concatenate([np.linalg.norm(pos[x==second]+sh-pos[i],axis=1) for sh in shifts]);candidates=candidates[candidates>1e-7];ds.extend(np.sort(candidates)[:n])
  return dict(min=float(min(ds)),max=float(max(ds)),mean=float(np.mean(ds)))
 out=dict(geometries=100,original_atom_order_consistent=True,lattice_identical=True,folding_groups=groups,folding_RMS_A=float(np.sqrt(np.mean(np.array(residual)**2))),folding_max_A=float(max(residual)),a_A=float(a),primitive_lattice_A=plat.tolist(),primitive_pos_A=motifs.tolist(),primitive_elements=els.tolist(),mean32_lattice_A=lat.tolist(),mean32_pos_A=mean.tolist(),mean32_elements=base['x'].tolist(),Cr_median_train_moment_uB=float(np.median(mom)),Cr_layer_z_A=float(z0),I_heights_A=(motifs[els==53,2]-z0).tolist(),tube_radius_A=float(radius),tube_lattice_A=tlat.tolist(),tube_pos_A=tube.tolist(),tube_elements=x.tolist(),tube_angles_rad=theta.tolist(),tube_atoms=256,tube_Cr_atoms=64,minimum_wall_to_wall_vacuum_A=20,ideal_rolling_unrelaxed=True,Cr_flattening='Cr radial height set to 0, I heights retain primitive motif z minus mean Cr z',planar_CrCr_A=distances(motifs,els,plat,24,24,3),planar_CrI_A=distances(motifs,els,plat,24,53,6),tube_CrCr_A=distances(tube,x,tlat,24,24,3),tube_CrI_A=distances(tube,x,tlat,24,53,6))
 (E/'structure.json').write_text(json.dumps(out,indent=2));return out,meta,base

def plane(g,dims):
 plat=np.array(g['primitive_lattice_A']);cells=np.array(list(itertools.product(range(dims[0]),range(dims[1]),[0])));pos=np.concatenate([np.array(g['primitive_pos_A'])+c@plat for c in cells]);x=np.tile(g['primitive_elements'],len(cells));lat=plat*np.array([*dims,1])[:,None]
 return x,pos,lat

def overlap(x,pos,lat,d):
 d.mkdir();p=d/'overlap.dat';names={24:'Cr',53:'I'};lines=['System.Name overlap','System.CurrrentDirectory ./',f'DATA.PATH {INSTALL}/openmx3.9/DFT_DATA19','Species.Number 2','<Definition.of.Atomic.Species','Cr Cr6.0-s3p2d1 Cr_PBE19','I I7.0-s3p2d2 I_PBE19','Definition.of.Atomic.Species>',f'Atoms.Number {len(x)}','Atoms.SpeciesAndCoordinates.Unit Ang','<Atoms.SpeciesAndCoordinates']
 for i,(el,pp) in enumerate(zip(x,pos),1):
  q=7 if el==24 else 3.5;lines.append(f'{i} {names[int(el)]} '+' '.join(f'{v:.16g}' for v in pp)+f' {q} {q}')
 lines+=['Atoms.SpeciesAndCoordinates>','Atoms.UnitVectors.Unit Ang','<Atoms.UnitVectors']+[' '.join(f'{v:.16g}' for v in row) for row in lat]+['Atoms.UnitVectors>','scf.XcType GGA-PBE','scf.SpinPolarization off','scf.energycutoff 300','scf.Kgrid 1 1 1','scf.EigenvalueSolver band','MD.Type nomd'];p.write_text('\n'.join(lines)+'\n')
 with (d/'openmx.log').open('w') as f:subprocess.run([str(INSTALL/'openmx3.9/source/openmx'),str(p),'-nt',os.environ['SLURM_CPUS_PER_TASK']],cwd=d,stdout=f,stderr=subprocess.STDOUT,check=True)
 blocks={}
 for p in (d/'output').glob('overlaps_*.h5'):
  with h5py.File(p) as h:
   for key in h:
    k=list(ast.literal_eval(key));k[3]-=1;k[4]-=1;blocks[tuple(k)]=h[key][()]
 keys=np.array(sorted(blocks),dtype=np.int64);assert len(keys)>0;return keys,blocks

def record(base,x,pos,lat,keys,magnitude,angles=None):
 n=len(x);edgepos=pos[keys[:,4]]-pos[keys[:,3]]+keys[:,:3]@lat;counts=np.where(x==24,14,19);shape=np.zeros((len(keys),2,2,19,19),bool)
 for e,k in enumerate(keys):shape[e,:,:,:counts[k[3]],:counts[k[4]]]=True
 mag=np.zeros((n,4));mag[x==24,0]=1;mag[x==24,1]=magnitude;mag[x==24,2]=90
 if angles is not None:mag[x==24,3]=np.rad2deg(np.asarray(angles)[x==24])
 return dict(structure_id=np.array('structure'),lattice=lat[None],x=x,pos=pos,edge_key=keys,edge_index=keys[:,3:].T,edge_attr=np.c_[np.linalg.norm(edgepos,axis=1),edgepos],label=np.zeros((len(keys),1444),np.complex128),shape_mask=shape.reshape(len(keys),1444),mask=shape.reshape(len(keys),1444).copy(),magmom=mag)

def write_graph(p,meta,records,ids):
 p.parent.mkdir(parents=True,exist_ok=True);d=dict(meta);d.update(__num_graphs__=np.array(len(records)));d['__info__:structure_num']=np.array(len(records));d['__info__:all_structure_id']=np.array(ids);d['__info__:node_num_list']=np.array([len(r['x']) for r in records]);d['__info__:edge_num_list']=np.array([len(r['edge_key']) for r in records]);d['__info__:dtype']=np.array('float64')
 for i,(r,sid) in enumerate(zip(records,ids)):
  for k,v in r.items():d[f'{i}:{k}']=np.array(sid) if k=='structure_id' else np.asarray(v,dtype=np.float64) if k in ['lattice','pos','magmom','edge_attr'] else v
 np.savez(p,**d)
