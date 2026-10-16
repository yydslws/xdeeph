import os,io,json,zipfile,tomllib,itertools
from pathlib import Path
import numpy as np
R=Path("/share/lws/projects/xdeeph")
OLD=R/"experiments/supercell-size-test-20261015-v1/control"
C=Path(__file__).parent
load=lambda p:json.loads(Path(p).read_text())
MODELS=load(C/"models.json")
def rd(z,k):return np.load(io.BytesIO(z.read(k+'.npy')),allow_pickle=True)

def csvout(p,rows):
 if not rows:return
 fields=list(dict.fromkeys(k for r in rows for k in r))
 with Path(p).open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)

def validation():
 s=load(MODELS[0]['split']);return sorted(s.get('validate',s.get('validation')))

def payload(z,i):return {n.split(':',1)[1][:-4]:rd(z,n[:-4]) for n in z.namelist() if n.startswith(str(i)+':')}

def metadata(z):return {n[:-4]:rd(z,n[:-4]) for n in z.namelist() if n.startswith('__')}

def write_graph(path,meta,records):
 path.parent.mkdir(parents=True,exist_ok=True);d=dict(meta);d['__num_graphs__']=np.array(len(records));d['__info__:structure_num']=np.array(len(records));d['__info__:all_structure_id']=np.array([str(a['structure_id']) for a in records]);d['__info__:node_num_list']=np.array([len(a['x']) for a in records]);d['__info__:edge_num_list']=np.array([len(a['edge_key']) for a in records]);d['__info__:dataset_name']=np.array(path.name.split('.infer-')[0]);d['__info__:dtype']=np.array('float64')
 for i,a in enumerate(records):
  for k,v in a.items():
   v=np.asarray(v)
   if k in ['magmom','lattice','pos','edge_attr']:v=v.astype(np.float64)
   d[f'{i}:{k}']=v
 np.savez(path,**d);return path

def config(model,k):
 cfg=tomllib.loads((R/'results/CrI3/se-taylor-v1-fp64-x64in/capacity-scan-gaussian-n160/job/config.toml').read_text());cfg['model'].update(model_dir=str(model),load_model_epoch=MODEL['epoch'],diffusion_iterations=MODEL['diffusion_iterations']);cfg['system'].update(device='cpu',float_type='fp64',random_seed=42);cfg['data']['graph']['graph_type']='HSwithM' if MODEL['material']=='NiBr2' else 'HwithM';cfg['data']['dataloader']['batch_size']=k
 # Eight structures must really enter one batch; budget is a sampler constraint, not a normalization factor.
 if k>1:cfg['data']['dataloader']['edge_budget']=max(8192,k*8192)
 return cfg

def fm_graph(base,dims,direction,magnitude):
 """Enumerate new periodic neighbors; map each by primitive motif and integer displacement."""
 lat=base['lattice'].reshape(3,3);plat=lat.copy();plat[:2]/=3;inv=np.linalg.inv(plat);pos=base['pos'];groups=load(OLD/'preflight.json')['tiling_groups'];motifs=np.array([pos[g['atom_indices'][0]] for g in groups]);which=np.empty(len(pos),int);cell=np.empty((len(pos),3),int)
 for m,g in enumerate(groups):
  ix=g['atom_indices'];which[ix]=m;cell[ix]=np.rint((pos[ix]-motifs[m])@inv).astype(int)
 geom_lookup={};geom_members={}
 for e,key in enumerate(base['edge_key']):
  tr=cell[key[4]]-cell[key[3]]+key[:3]*np.array([3,3,1]);key2=(int(which[key[3]]),int(which[key[4]]),*map(int,tr));geom_lookup.setdefault(key2,e);geom_members.setdefault(key2,[]).append(e)
 assert all(len(v)==9 for v in geom_members.values()),{k:len(v) for k,v in geom_members.items() if len(v)!=9}
 dims=np.array([*dims,1]);cells=np.array(list(itertools.product(*(range(int(v)) for v in dims))));newlat=plat*dims[:,None];newpos=np.concatenate([motifs+c@plat for c in cells]);motif=np.tile(np.arange(3),len(cells));cellid=np.repeat(cells,3,axis=0);x=np.tile(np.array([base['x'][g['atom_indices'][0]] for g in groups]),len(cells));N=len(x);keys=[];attrs=[];refs=[];geomkeys=[]
 cutoff=7.5;bounds=np.ceil(cutoff*np.linalg.norm(np.linalg.inv(newlat),axis=0)).astype(int)+1
 for tr in itertools.product(*(range(-int(v),int(v)+1) for v in bounds)):
  disp=newpos[None]-newpos[:,None]+np.array(tr)@newlat
  for i,j in zip(*np.where(np.linalg.norm(disp,axis=2)<=cutoff+1e-8)):
   dcell=cellid[j]-cellid[i]+np.array(tr)*dims;gk=(int(motif[i]),int(motif[j]),*map(int,dcell))
   if gk not in geom_lookup:continue
   keys.append((*tr,int(i),int(j)));attrs.append(np.r_[np.linalg.norm(disp[i,j]),disp[i,j]]);refs.append(geom_lookup[gk]);geomkeys.append(gk)
 keys=np.array(keys,dtype=np.int64);attrs=np.array(attrs);refs=np.array(refs);assert len(keys)==117*int(np.prod(dims)),(len(keys),dims)
 assert np.max(abs(attrs-base['edge_attr'][refs]))<1e-8
 mag=np.zeros((N,4));ni=x==28;mag[ni,0]=1;mag[ni,1]=magnitude
 if direction=='x':mag[ni,2]=90
 elif direction=='spiral':
  # Plane spanned by direct a and Cartesian z, orthonormalized against z.
  aa=plat[0].copy();aa[2]=0;aa/=np.linalg.norm(aa);angle=2*np.pi*cellid[ni,0]/19;vec=np.sin(angle)[:,None]*aa+np.cos(angle)[:,None]*np.array([0.,0.,1.]);mag[ni,2]=np.rad2deg(np.arccos(np.clip(vec[:,2],-1,1)));mag[ni,3]=np.rad2deg(np.arctan2(vec[:,1],vec[:,0]))
 elif direction!='z':raise ValueError(direction)
 out=dict(base,lattice=newlat[None],pos=newpos,x=x,magmom=mag,edge_key=keys,edge_index=keys[:,3:].T,edge_attr=attrs)
 for k in ['label','mask','shape_mask','overlap']:out[k]=base[k][refs]
 audit=dict(dims=dims.tolist(),fixed_Ni_magnitude=magnitude,magnitude_policy='median over all Ni magnitudes in the 500 original structures; documented replacement for nonexistent fixed magnitude',other_elements_magnitude=0.,nodes=N,edges=len(keys),self_periodic_image_edges=int(np.sum((keys[:,3]==keys[:,4])&np.any(keys[:,:3]!=0,axis=1))),mapping_geometry_max_abs_error_A=float(abs(attrs-base['edge_attr'][refs]).max()),dft_reference=False,overlap_reference='geometry mapping from original graph')
 return out,[tuple(map(int,k)) for k in geomkeys],audit
