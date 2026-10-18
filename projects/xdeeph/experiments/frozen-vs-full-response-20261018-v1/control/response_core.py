import os
os.environ.update(CUDA_VISIBLE_DEVICES='',JAX_PLATFORMS='cpu',JAX_ENABLE_X64='1',PYTHONDONTWRITEBYTECODE='1',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
import sys,json,io,zipfile,hashlib,csv,tomllib,time
from pathlib import Path
import numpy as np
R=Path('/share/lws/projects/xdeeph'); E=Path(__file__).resolve().parents[1]; C=E/'control'; LK=R/'experiments/lkag-exchange-20261017-v1/control'; OSC=R/'experiments/onsite-shift-correction-20261017-v1/control'
sys.path[:0]=[str(LK),str(OSC),str(OSC/'deps')]
import pipeline as p
from noncollinear import directions,tangent,fields,SIGMA,spinparts,project
from lkag import assemble
from scipy.linalg import block_diag,eigh,cho_factor,solve_triangular
from threadpoolctl import threadpool_limits
p.E=E;p.C=C;p.slim.BASE=E;p.slim.POLICY.update(mode='stats-only',models=[],structures=[])
GRAPHS=p.GRAPHS
MS=json.loads((LK/'models.json').read_text());SEL=json.loads((LK/'selection.json').read_text())
def save(path,v):p.save(Path(path),v)
def sha(path):return p.slim.sha(Path(path))
def rd(z,k):return p.rd(z,k)
def csvout(path,rows):
 if not rows:return
 with Path(path).open('w') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def unit(rec):
 u=directions(rec['magmom']);u[~np.isin(rec['x'],[24,28])]=0;return u

def freeze(H,keys,counts,u,v):
 B,_,_,_=fields(keys,counts,H,u);out=list(H)
 for edge,key in enumerate(keys):
  if np.any(key[:3]) or key[3]!=key[4]:continue
  a=int(key[3])
  if a in B:out[edge]=H[edge]+np.kron(np.einsum('a,aij->ij',v[a]-u[a],SIGMA),B[a])
 return out

def serialize(rec,v):
 m=np.asarray(rec['magmom'],np.float64).copy();ix=np.isin(rec['x'],[24,28]);m[ix,2]=np.rad2deg(np.arccos(np.clip(v[ix,2],-1,1)));m[ix,3]=np.rad2deg(np.arctan2(v[ix,1],v[ix,0]));return m

def graph_write(source,records,dest):
 # records = (original archive index, new ID, replacement magmom or None)
 with zipfile.ZipFile(source) as z,zipfile.ZipFile(dest,'x',compression=zipfile.ZIP_DEFLATED,compresslevel=1) as out:
  def put(k,v):
   b=io.BytesIO();np.save(b,np.asarray(v),allow_pickle=True);out.writestr(k+'.npy',b.getvalue())
  skip={'__num_graphs__','__info__:structure_num','__info__:all_structure_id','__info__:node_num_list','__info__:edge_num_list','__info__:dtype'}
  for name in z.namelist():
   if name.startswith('__') and name[:-4] not in skip:out.writestr(name,z.read(name))
  groups={}
  for name in z.namelist():
   if name.split(':')[0].isdigit():groups.setdefault(int(name.split(':')[0]),[]).append(name)
  nn=[];en=[]
  for n,(idx,sid,mag) in enumerate(records):
   for name in groups[idx]:
    field=name.split(':',1)[1][:-4];a=rd(z,name[:-4]);a=a.astype(np.float64) if field in ['magmom','pos','lattice','edge_attr'] else a
    if field=='structure_id':a=np.array(sid)
    if field=='magmom' and mag is not None:a=mag
    if field=='x':nn.append(len(a))
    if field=='edge_index':en.append(a.shape[1])
    put(f'{n}:{field}',a)
  for k,a in [('__num_graphs__',len(records)),('__info__:structure_num',len(records)),('__info__:all_structure_id',[r[1] for r in records]),('__info__:node_num_list',nn),('__info__:edge_num_list',en),('__info__:dtype','float64')]:put(k,a)

class Bands:
 def __init__(self,rec,counts,S,nelec,nk):
  self.rec=rec;self.counts=counts;self.keys=rec['edge_key'];self.nelec=nelec;self.k=np.array([[i/nk,j/nk,0] for i in range(nk) for j in range(nk)]);self.off=np.r_[0,np.cumsum(2*counts)]
  spatial=[block_diag(s,s) for s in S];self.L=[]
  from scipy.linalg import cholesky
  for k in self.k:self.L.append(cholesky(assemble(self.keys,2*counts,spatial,k),lower=True,check_finite=False))
 def evaluate(self,H,density=False):
  evs=[];cs=[]
  for k,L in zip(self.k,self.L):
   h=assemble(self.keys,2*self.counts,H,k);a=solve_triangular(L,h,lower=True,check_finite=False);a=solve_triangular(L,a.conj().T,lower=True,check_finite=False).conj().T
   if density:
    ev,c=eigh(a,check_finite=False,driver='evd');cs.append(solve_triangular(L.conj().T,c,lower=False,check_finite=False))
   else:ev=eigh(a,eigvals_only=True,check_finite=False,driver='evd')
   evs.append(ev)
  evs=np.array(evs);order=np.argsort(evs.ravel());nocc=self.nelec*len(self.k);energy=float(evs.ravel()[order[:nocc]].sum()/len(self.k));gap=float(evs[:,self.nelec].min()-evs[:,self.nelec-1].max())
  rho=None
  if density:
   occ=np.zeros(evs.size,bool);occ[order[:nocc]]=True;occ=occ.reshape(evs.shape);rho=[]
   # contraction W_ab such that sum real(W_ab * deltaH_ab) is dE
   for key in self.keys:
    i,j=key[3:];a,b=slice(self.off[i],self.off[i+1]),slice(self.off[j],self.off[j+1]);w=0
    for k,c,mask in zip(self.k,cs,occ):
     ci,cj=c[a][:,mask],c[b][:,mask];w=w+(ci.conj()@cj.T)*np.exp(2j*np.pi*np.dot(k,key[:3]))/len(self.k)
    rho.append(w)
  return energy,gap,rho

def decomposition(delta,W,rec,S):
 out={};els={24:'Cr',28:'Ni',35:'Br',53:'I'}
 def add(k,v):out[k]=out.get(k,0.)+float(v)
 for d,w,key,ov in zip(delta,W,rec['edge_key'],S):
  ni,nj=d.shape[0]//2,d.shape[1]//2;h0=(d[:ni,:nj]+d[ni:,nj:])/2;scalar=block_diag(h0,h0);vector=d-scalar;onsite=not np.any(key[:3]) and key[3]==key[4]
  if not onsite:
   for spin,b in [('spin0',scalar),('spin1',vector)]:add('hopping/'+spin,np.sum(w*b).real)
   continue
  el=els[int(rec['x'][key[3]])];hv=spinparts(d)
  for spin,full in [('spin0',scalar),('spin1',vector)]:
   residual=full.copy()
   for shell,lo,hi in [('s',0,3),('p',3,6),('p',6,9),('d',9,14),('d',14,19)]:
    if hi>ni:continue
    ix=np.arange(lo,hi);ss=ov[np.ix_(ix,ix)];den=np.vdot(ss,ss).real;b=np.zeros_like(d)
    mats=[h0] if spin=='spin0' else list(hv)
    for axis,h in enumerate(mats):
     coef=np.vdot(ss,h[np.ix_(ix,ix)]).real/den;orb=np.zeros((ni,ni),complex);orb[np.ix_(ix,ix)]=coef*ss
     b+=np.kron(np.eye(2) if spin=='spin0' else SIGMA[axis],orb)
    residual-=b;add('onsite_scalar/'+spin+'/'+el+'_'+shell,np.sum(w*b).real)
   add('onsite_nonscalar/'+spin+'/'+el,np.sum(w*residual).real)
 assert abs(sum(out.values())-sum(np.sum(w*d).real for w,d in zip(W,delta)))<1e-8
 return out

def setup_task(m,root,records):
 prot=p.Protection(root/'protection');prot.add(GRAPHS[m['material']],m['split'],C/'predeclared.md',C/'response_core.py');prot.add(*[f for f in Path(m['source_model']).rglob('*') if f.is_file()])
 task=p.LocalTask('response-'+root.name,root/'run',peak_bytes=8*2**30,model_id=m['id']);return prot,task

def infer_task(t,m,records):
 graph=t.scratch/'graphs'/('response.infer-'+('HSwithM' if m['material']=='NiBr2' else 'HwithM')+'.memory.npz');graph.parent.mkdir();graph_write(GRAPHS[m['material']],records,graph)
 model=t.model(m['source_model'],m['epoch'],m['kind']);base=R/('results/NiBr2/energy-population-20261009-v1/models/capacity-scan-gaussian-n96/config.toml' if m['material']=='NiBr2' else 'results/CrI3/se-taylor-v1-fp64-x64in/capacity-scan-gaussian-n160/job/config.toml');t.hashes[str(base)]=sha(base);cfg=tomllib.loads(base.read_text());cfg['model'].update(model_dir=str(model),load_model_epoch=m['epoch'],diffusion_iterations=2);cfg['data']['dataloader']['batch_size']=1
 predictions=t.infer(cfg,graph);return predictions
