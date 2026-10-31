"""CPU-only reuse of compact atom signals. No inference or training entry point."""
import os
os.environ.update(CUDA_VISIBLE_DEVICES='',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
import sys,json,csv,hashlib,io,zipfile,itertools,socket,time
from pathlib import Path
import numpy as np
R=Path('/share/lws/projects/xdeeph'); E=R/'experiments/onsite-shift-graph-fourier-20261031-v1'; C=E/'control'
T=R/'experiments/onsite-shift-train-vs-val-20261027-v1';N=R/'experiments/ni3d-onsite-shift-20261012-v1';O=R/'experiments/onsite-shift-correction-20261017-v1';CJ=R/'experiments/cri3-exchange-j-20261016-v1'
sys.path[:0]=[str(R/'control/robust-implied-exchange-20261010-v1')]
from regression import regress
SEED=20261031;B=2000
SOURCES={}
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(2**20),b''):h.update(b)
 return h.hexdigest()
def track(p):
 p=Path(p);SOURCES[str(p)]=dict(bytes=p.stat().st_size,sha256=sha(p));return p
def load(p):return json.loads(track(p).read_text())
def arr(p):
 with np.load(track(p),allow_pickle=False) as z:return {k:z[k].copy() for k in z.files}
def save(p,d):Path(p).write_text(json.dumps(d,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
def csvout(name,rows):
 with (E/name).open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def rd(z,k):return np.load(io.BytesIO(z.read(k+'.npy')),allow_pickle=False)
def ols(x,y):
 x=x.ravel();y=y.ravel();xx=x-x.mean();yy=y-y.mean();s=xx@xx
 if s<1e-28:return np.array([np.nan,np.nan,np.nan])
 b=xx@yy/s;a=y.mean()-b*x.mean();r=yy-b*xx
 return np.array([b,1-r@r/max(yy@yy,1e-300),a])
def demean(a,groups):
 a=a.copy()
 for g in np.unique(groups):
  mask=groups==g;a[mask]-=a[mask].mean(0)
 return a

def geometry(material):
 m=3 if material=='NiBr2' else 2;ns=1 if m==3 else 2;nlig=2 if m==3 else 6;ncell=m*m
 source=R/'datasets/NiBr2-graph/NiBr2-mag.train-HSwithM.memory.npz' if m==3 else Path('/data/home/deeph/work/xDeepH/CrI3/graph/CrI3-mag.train-HwithM.memory.npz')
 # Read source metadata and positions only. Avoid hashing the entire persistent dataset.
 SOURCES[str(source)]=dict(bytes=source.stat().st_size,read_only=True,hash_scope='geometry and selected onsite arrays recorded in geometry.npz / signals')
 with zipfile.ZipFile(source) as z:
  ids=list(map(str,rd(z,'__info__:all_structure_id')));lookup={s:i for i,s in enumerate(ids)};lat=rd(z,'0:lattice').reshape(3,3);atoms=rd(z,'0:x')
  if m==2:
   groups=load(CJ/'control/groups.json');p=np.mean([rd(z,f'{v[0]["index"]}:pos') for v in groups.values()],axis=0)
  else:p=rd(z,'0:pos')
 frac=p@np.linalg.inv(lat);ideal=np.zeros_like(frac);subs=[];cells=[];maxdev=0.
 for s in range(ns+nlig):
  ix=np.arange(s*ncell,(s+1)*ncell);f=frac[ix];delta=np.rint((f-f[0])*np.array([m,m,1])).astype(int);delta[:,2]=0
  base=np.mean(f-delta/np.array([m,m,1]),axis=0);ideal[ix]=base+delta/np.array([m,m,1]);maxdev=max(maxdev,float(np.max(np.linalg.norm((ideal[ix]-f)@lat,axis=1))))
  assert len(set(map(tuple,delta[:,:2]%m)))==ncell
  subs.extend([s]*ncell);cells.extend(delta.tolist())
 pos=ideal@lat;nm=ns*ncell;pm=pos[:nm];shifts=np.array(list(itertools.product(range(-1,2),range(-1,2),[0])))@lat
 dist=np.linalg.norm(pm[None,None,:,:]+shifts[:,None,None,:]-pm[None,:,None,:],axis=-1);near=dist[dist>1e-7].min();A=np.sum((dist>1e-7)&(dist<near+.05),axis=0).astype(float)
 assert np.allclose(A,A.T);assert np.all(A.sum(1)==(6 if m==3 else 3));L=np.diag(A.sum(1))-A;v,U=np.linalg.eigh(L);shellvals=[];projectors=[]
 for value in v:
  if not any(abs(value-u)<1e-8 for u in shellvals):shellvals.append(float(round(value,10)))
 for value in shellvals:projectors.append(U[:,abs(v-value)<1e-8]@U[:,abs(v-value)<1e-8].T)
 qs=list(itertools.product(range(m),repeat=2));qrows=[];q_support={};qproj={};plane_errors=[]
 sub=np.array(subs);cells=np.array(cells)
 for h,k in qs:
  q=np.array([h,k,0]);cols=[]
  for s in range(ns):
   ix=np.flatnonzero(sub[:nm]==s);col=np.zeros(nm,complex);col[ix]=np.exp(2j*np.pi*(ideal[ix]@q))/np.sqrt(ncell);cols.append(col)
  W=np.column_stack(cols);bloch=W.conj().T@L@W;bv,bu=np.linalg.eigh(bloch);F=W@bu
  err=float(np.max(abs(L@F-F*bv)));assert err<1e-8;plane_errors.append(err)
  ss=tuple(int(np.argmin(abs(np.array(shellvals)-a))) for a in bv);q_support[(h,k)]=ss
  for branch in range(ns):
   qrows.append(dict(material=material,h=h,k=k,q_primitive=f'({h}/{m},{k}/{m})',branch='single' if ns==1 else 'in_phase/acoustic' if branch==0 else 'out_of_phase/optical',eigenvalue=float(round(bv[branch],8)),shell=ss[branch],residual=err,bloch_matrix_real=json.dumps(bloch.real.tolist()),bloch_matrix_imag=json.dumps(bloch.imag.tolist()),sublattice_eigenvector_real=json.dumps(bu[:,branch].real.tolist()),sublattice_eigenvector_imag=json.dumps(bu[:,branch].imag.tolist())))
  # One Fourier projector for each ligand sublattice; keep relative Γ shifts.
  P=np.zeros((nlig*ncell,nlig*ncell),complex)
  for s in range(nlig):
   ix=np.arange(s*ncell,(s+1)*ncell);vec=np.exp(2j*np.pi*(ideal[nm+ix]@q))/np.sqrt(ncell);P[np.ix_(ix,ix)]=np.outer(vec,vec.conj())
  qproj[(h,k)]=P
 ligand=[]
 for support in sorted(set(q_support.values())):
  allowed=[q for q in qs if q_support[q]==support];P=sum(qproj[q] for q in allowed)
  assert np.max(abs(P.imag))<1e-8
  ligand.append(dict(label='/'.join('K'+str(i) for i in support),magnetic_shells=list(support),q=allowed,P=P.real,eigenvalue=shellvals[support[0]]))
 assert np.max(abs(sum(projectors)-np.eye(nm)))<1e-10
 assert np.max(abs(sum(a['P'] for a in ligand)-np.eye(nlig*ncell)))<1e-10
 for P in projectors+[a['P'] for a in ligand]:assert np.max(abs(P@P-P))<1e-10
 assert np.max(abs(projectors[0]-np.ones((nm,nm))/nm))<1e-10
 (E/'data').mkdir(exist_ok=True)
 np.savez_compressed(E/'data'/f'{material}-geometry.npz',positions_mean=p,positions_ideal=pos,lattice=lat,atoms=atoms,subcells=cells,sublattices=sub,A=A,L=L,eigenvalues=v,eigenvectors=U,projectors=np.array(projectors),ligand_projectors=np.array([a['P'] for a in ligand]))
 meta=dict(material=material,magnetic_atoms=nm,ligand_atoms=nlig*ncell,primitive_repeats=[m,m],magnetic_sublattices=ns,ligand_sublattices=nlig,nearest_A=float(near),degree=A.sum(1).tolist(),shell_eigenvalues=shellvals,shell_dimensions=[int(round(np.trace(P))) for P in projectors],idealization_max_displacement_A=maxdev,plane_wave_max_residual=max(plane_errors),source=str(source),idealization='fit primitive translations to one fixed Ni geometry / average of 100 Cr geometries, preserving each sublattice basis')
 return dict(material=material,source=source,lookup=lookup,atoms=atoms,nm=nm,ncell=ncell,sub=sub,lat=lat,P=projectors,vals=shellvals,ligand=ligand,meta=meta,qrows=qrows)

def shift(H,S):
 n=S.shape[-1];h0=(H[...,:n,:n]+H[...,n:,n:])/2
 return np.sum((S.conj()*h0).real,axis=(-2,-1))/np.sum(abs(S)**2,axis=(-2,-1))
def ni_ligand_dft_val(geo,ids):
 out=[]
 with zipfile.ZipFile(geo['source']) as z:
  for sid in ids:
   i=geo['lookup'][sid];keys=rd(z,f'{i}:edge_key');sel=np.flatnonzero(np.all(keys[:,:3]==0,axis=1)&(keys[:,3]==keys[:,4])&(geo['atoms'][keys[:,3]]==35));sel=sel[np.argsort(keys[sel,3])]
   label=rd(z,f'{i}:label')[sel].astype(np.complex128).reshape(-1,2,2,19,19);ov=rd(z,f'{i}:overlap')[sel].astype(np.complex128).reshape(-1,19,19)[:,3:9,3:9];h0=(label[:,0,0,3:9,3:9]+label[:,1,1,3:9,3:9])/2
   out.append(np.sum((ov.conj()*h0).real,axis=(1,2))/np.sum(abs(ov)**2,axis=(1,2)))
 return np.array(out)

def data_for(m,split,geo,ligval):
 ids=load(m['split'])[split];d=[];y=[];dl=[];yl=[];ni_reuse_error=0.;occup=[];occupl=[]
 for j,sid in enumerate(ids):
  a=arr(T/'models'/m['id']/split/f'{j//50:03d}'/'structures'/f'{sid}.npz');cat='Ni_d' if m['material']=='NiBr2' else 'Cr_d';mask=a['categories']==cat;order=np.argsort(a['atoms'][mask]);d.append(a['dft'][mask][order]);y.append(a['model'][mask][order]);assert len(d[-1])==geo['nm']
  if m['material']=='CrI3':
   mask=a['categories']=='I_p';order=np.argsort(a['atoms'][mask]);dl.append(a['dft'][mask][order]);yl.append(a['model'][mask][order]);assert len(dl[-1])==24
  elif split=='train':
   b=arr(N/'retry2/models'/m['id']/'onsite'/f'{sid}.npz');mshift=shift(b['Ni_model'],b['Ni_Sdd']);dshift=shift(b['Ni_DFT'],b['Ni_Sdd']);ni_reuse_error=max(ni_reuse_error,float(np.max(abs(mshift-y[-1]))),float(np.max(abs(dshift-d[-1]))));dl.append(shift(b['Br_DFT'],b['Br_Spp']));yl.append(shift(b['Br_model'],b['Br_Spp']))
   for prefix,target in [('Ni',occup),('Br',occupl)]:
    S=b[prefix+('_Sdd' if prefix=='Ni' else '_Spp')];n=S.shape[1];sen=b[prefix+'_sensitivity'];target.append(np.sum(((sen[:,:n,:n]+sen[:,n:,n:])*S).real,axis=(1,2)))
 assert ni_reuse_error<1e-8,(m['id'],ni_reuse_error)
 if m['material']=='NiBr2' and split=='validate':dl=ligval;yl=np.full_like(ligval,np.nan)
 d=np.asarray(d);y=np.asarray(y);dl=np.asarray(dl);yl=np.asarray(yl);groups=np.array([s.split('_')[0] for s in ids]) if m['material']=='CrI3' else np.array(['all']*len(ids))
 np.savez_compressed(E/'data'/f'{m["id"]}-{split}-signals.npz',ids=np.array(ids),groups=groups,magnetic_atoms=np.arange(geo['nm']),ligand_atoms=np.arange(geo['nm'],len(geo['atoms'])),dft=d,model=y,residual=y-d,ligand_dft=dl,ligand_model=yl,ligand_residual=yl-dl,occupation=np.asarray(occup),ligand_occupation=np.asarray(occupl))
 return dict(ids=np.array(ids),groups=groups,d=d,y=y,dl=dl,yl=yl,occ=np.asarray(occup),occl=np.asarray(occupl),reuse_error=ni_reuse_error)

def metrics(m,split,data,geo):
 groups=data['groups'];cr=m['material']=='CrI3';rng=np.random.default_rng(SEED);draws=rng.integers(0,len(groups),(B,len(groups)));np.save(E/'data'/f'{m["id"]}-{split}-bootstrap-indices.npy',draws)
 sx=data['d'];sy=data['y'];lx=data['dl'];ly=data['yl'];outputs=[];vars=[];boots={}
 channels=[('magnetic',sx,sy,[dict(label='K'+str(i),P=P,eigenvalue=geo['vals'][i]) for i,P in enumerate(geo['P'])]),('ligand',lx,ly,geo['ligand'])]
 for channel,x,y,shells in channels:
  xx=demean(x,groups) if cr else x.copy();yy=demean(y,groups) if cr else y.copy();finite=np.isfinite(y).all();center=xx-xx.mean(0);total=float(np.sum(xx**2));totalcenter=float(np.sum(center**2));projections=[]
  for spec in shells:
   P=spec['P'];xp=xx@P;yp=yy@P;projections.append(xp)
   vars.append(dict(model=m['id'],material=m['material'],split=split,channel=channel,shell=spec['label'],eigenvalue=spec['eigenvalue'],dimension=int(round(np.trace(P))),fraction=float(np.sum(xp**2)/total),ensemble_centered_fraction=float(np.sum((center@P)**2)/totalcenter),DFT_norm2=float(np.sum(xp**2))))
   if finite:
    val=ols(xp,yp);boot=[]
    for q in draws:
     xb=x[q];yb=y[q]
     if cr:xb=demean(xb,groups[q]);yb=demean(yb,groups[q])
     boot.append(ols(xb@P,yb@P))
    boot=np.asarray(boot);assert np.isfinite(boot).all();lo,hi=np.quantile(boot,[.025,.975],axis=0);boots[channel+'_'+spec['label']]=boot
    outputs.append(dict(model=m['id'],material=m['material'],split=split,channel=channel,shell=spec['label'],eigenvalue=spec['eigenvalue'],slope=float(val[0]),slope_low=float(lo[0]),slope_high=float(hi[0]),R2=float(val[1]),R2_low=float(lo[1]),R2_high=float(hi[1]),intercept=float(val[2]),structures=len(groups),status='ok'))
   else:outputs.append(dict(model=m['id'],material=m['material'],split=split,channel=channel,shell=spec['label'],eigenvalue=spec['eigenvalue'],slope='',slope_low='',slope_high='',R2='',R2_low='',R2_high='',intercept='',structures=len(groups),status='missing_model_ligand_validate'))
  assert np.max(abs(sum(projections)-xx))<1e-9
  assert abs(sum(r['fraction'] for r in vars if r['channel']==channel)-1)<1e-9
  # True uniform component separate from concatenated sublattice Γ modes.
  if channel=='ligand':
   P=np.ones((x.shape[1],x.shape[1]))/x.shape[1];val=ols(xx@P,yy@P) if finite else None;boot=[]
   if finite:
    for q in draws:
     xb=x[q];yb=y[q]
     if cr:xb=demean(xb,groups[q]);yb=demean(yb,groups[q])
     boot.append(ols(xb@P,yb@P))
    boot=np.array(boot);lo,hi=np.quantile(boot,[.025,.975],axis=0);boots['ligand_uniform']=boot
    outputs.append(dict(model=m['id'],material=m['material'],split=split,channel='ligand_uniform',shell='uniform',eigenvalue=0.,slope=float(val[0]),slope_low=float(lo[0]),slope_high=float(hi[0]),R2=float(val[1]),R2_low=float(lo[1]),R2_high=float(hi[1]),intercept=float(val[2]),structures=len(groups),status='ok'))
 xu=(demean(sx,groups) if cr else sx).mean(1);lu=(demean(lx,groups) if cr else lx).mean(1);b=ols(xu,lu)[0];corr=float(np.corrcoef(xu,lu)[0,1]);common=dict(model=m['id'],material=m['material'],split=split,correlation=corr,ligand_over_magnetic_slope=float(b),verdict='支持存在共同能级移动' if corr>=.9 and .8<=b<=1.2 else '不支持',structures=len(groups))
 np.savez_compressed(E/'data'/f'{m["id"]}-{split}-bootstrap-fits.npz',**boots)
 return outputs,vars,common

def jratios(m,data,geo):
 if m['material']!='NiBr2':return []
 z=arr(N/'retry2/models'/m['id']/'statistics.npz');ref=arr(R/'results/summaries/basis-seeds-followup-20261010-v1/mechanism/reference.npz');ids=list(map(str,ref['structures']));order=[list(map(str,data['ids'])).index(s) for s in ids];assert list(map(str,z['structures']))==ids
 x=ref['X'];ev=np.load(track(R/'results/summaries/basis-seeds-followup-20261010-v1/mechanism/DFT-training-occupied-eigenvalues.npy'));D=ev[:,:,108:288].sum(2).mean(1)
 # Historical model-wide c and crossfit baseline; all shell coefficients sum to the historical a.
 gauge=load(N/'retry2/models'/m['id']/'global-gauge.json');r=(data['y']-data['d'])[order]-gauge['c'];assert np.max(abs(r-z['a']))<1e-8
 occ=data['occ'][order];occl=data['occl'][order];rl=(data['yl']-data['dl'])[order]-gauge['c'];base=z['energies'][:,1];de=[];modes=[]
 for channel,res,oc,specs in [('magnetic',r,occ,[dict(label='K'+str(i),P=P) for i,P in enumerate(geo['P'])]),('ligand',rl,occl,geo['ligand'])]:
  channelde=[]
  for s in specs:
   correction=np.sum((res@s['P'])*oc,axis=1);channelde.append(correction);de.append(correction);modes.append((channel,s['label']))
  de.append(sum(channelde));modes.append((channel,'all'))
 de=np.column_stack(de);yy=np.column_stack([D,base,base[:,None]-de]);j=-regress(x,yy,huber=True)[0][0,0]/27;rat=j[1:]/j[0];out=[]
 for k,(channel,shell) in enumerate([('baseline','none')]+modes):
  out.append(dict(model=m['id'],split='train',channel=channel,shell=shell,J_DFT=float(j[0]),J_model=float(j[k+1]),ratio=float(rat[k]),baseline=float(rat[0]),delta_ratio=float(rat[k]-rat[0]),gap_recovered_fraction=float((rat[k]-rat[0])/(1-rat[0])),status='first_order_reused_DFT_sensitivity'))
 np.savez_compressed(E/'data'/f'{m["id"]}-J-shell-energy.npz',ids=np.array(ids),correction_energy=de,modes=np.array(modes),baseline=base,DFT=D,X=x)
 return out

def verdict(rows,jrows,m,split):
 a=[r for r in rows if r['channel']=='magnetic'];q=a[0];other=a[1:];recovered=next((r['gap_recovered_fraction'] for r in jrows if r['channel']=='magnetic' and r['shell']=='K0'),None)
 uniform=all(.6<=r['slope']<=.85 for r in a) and all(max(u['slope_low'],v['slope_low'])<=min(u['slope_high'],v['slope_high']) for u in a for v in a)
 if q['slope']<=.6 and all(r['slope']>=.9 for r in other) and recovered is not None and recovered>=.7:v='全局主导'
 elif uniform:v='均匀打折'
 elif q['slope']>=.9 and any(r['slope']<.9 for r in other):v='局域主导'
 else:v='混合'
 return dict(model=m['id'],split=split,verdict=v,q0_slope=q['slope'],nonzero_slopes=[r['slope'] for r in other],q0_gap_recovered_fraction=recovered)

def main():
 assert os.environ.get('SLURM_JOB_ID');assert load(C/'gate.json')['passed'];prehash=sha(C/'predeclared.md');expected=(C/'predeclared.sha256').read_text().split()[0];assert prehash==expected
 models=load(T/'control/models.json');geos={a:geometry(a) for a in ['NiBr2','CrI3']};csvout('wavevector-shells.csv',[r for g in geos.values() for r in g['qrows']]);save(C/'geometry-checks.json',[g['meta'] for g in geos.values()]);allrows=[];allvars=[];commons=[];js=[];verdicts=[];reuse=[]
 ligval=ni_ligand_dft_val(geos['NiBr2'],load(models[0]['split'])['validate']);np.save(E/'data/NiBr2-validate-Br-p-DFT.npy',ligval)
 for m in models:
  geo=geos[m['material']]
  for split in ['train','validate']:
   print('START',m['id'],split,flush=True);data=data_for(m,split,geo,ligval);rows,vs,common=metrics(m,split,data,geo);jj=jratios(m,data,geo) if split=='train' else [];allrows+=rows;allvars+=vs;commons.append(common);js+=jj;verdicts.append(verdict(rows,jj,m,split));reuse.append(dict(model=m['id'],split=split,magnetic_cross_experiment_max_abs_difference=data['reuse_error']));print('DONE',verdicts[-1],flush=True)
 csvout('shell-slopes.csv',allrows);csvout('shell-variance.csv',allvars);csvout('common-level-shift.csv',commons);csvout('shell-J-ratios.csv',js);save(E/'verdicts.json',verdicts);save(C/'reuse-checks.json',reuse)
 save(C/'sources-sha256.json',SOURCES);assert sha(C/'predeclared.md')==prehash
 save(C/'analysis-completion.json',dict(done=True,job=os.environ['SLURM_JOB_ID'],node=socket.gethostname(),CPU_only=True,no_inference=True,no_training=True,bootstrap=B,seed=SEED,predeclared_sha256=prehash,models=len(models),splits=2,source_files=len(SOURCES)))
if __name__=='__main__':main()
