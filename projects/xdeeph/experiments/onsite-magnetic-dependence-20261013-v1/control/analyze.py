import os
from pathlib import Path
R=Path('/share/lws/projects/xdeeph'); E=R/'experiments/onsite-magnetic-dependence-20261013-v1'; O=R/'experiments/ni3d-onsite-shift-20261012-v1'; V=R/'experiments/j-error-decomposition-20261012-v2'; M=R/'results/summaries/basis-seeds-followup-20261010-v1/mechanism'
os.environ.update(CUDA_VISIBLE_DEVICES='',JAX_PLATFORMS='cpu',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1',MPLCONFIGDIR=str(E/'control/mpl'))
import sys,json,hashlib,csv,io,zipfile,itertools,importlib.util
import numpy as np
sys.path.insert(0,str(O/'control'))
import onsite_lib as old
os.environ['MPLCONFIGDIR']=str(E/'control/mpl')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def save(p,v):p.write_text(json.dumps(v,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
def csvout(p,rows):
 with p.open('w') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(8*2**20),b''):h.update(b)
 return h.hexdigest()
def rd(z,k):return np.load(io.BytesIO(z.read(k+'.npy')),allow_pickle=False)
def ci(a):return np.quantile(a,[.025,.975],axis=0)
models=json.loads((O/'models.json').read_text()); inp=json.loads((M/'first-order-inputs.json').read_text()); ids=inp['train']; N=len(ids)
paths=[R/'HANDOFF.md',R/'AGENTS.md',O/'models.json',M/'first-order-inputs.json',M/'reference.npz',Path(inp['source']),Path(inp['graph']),O/'first-order-contributions.csv',O/'corrected-J-ratios.csv',O/'control/onsite_lib.py',O/'control/worker.py']
paths+=list(V.glob('*.csv'))+list(V.glob('*.json'))+list(V.glob('*.npz'))+list((V/'control').glob('*.py'))
for m in models:
 d=O/'retry2/models'/m['id'];paths+=list((d/'onsite').glob('*.npz'))+[d/'statistics.npz',d/'global-gauge.json',V/'models'/m['id']/'binned-statistics.npz']
paths=sorted(set(p.resolve() for p in paths));pres={'phase':'start','files':{str(p):{'bytes':p.stat().st_size,'start_sha256':sha(p)} for p in paths}}
save(E/'preservation-check.json',pres);print('start hashes',len(paths),flush=True)
ref=np.load(M/'reference.npz');assert list(map(str,ref['structures']))==ids;xj=ref['X']
rng=np.random.default_rng(20261013);perm=rng.permutation(N);fold=np.empty(N,int);fold[perm[:N//2]]=0;fold[perm[N//2:]]=1;draws=rng.integers(0,N,(2000,N));np.save(E/'bootstrap-structure-indices.npy',draws);np.save(E/'crossfit-fold.npy',fold)
z=zipfile.ZipFile(inp['graph']);first=np.load(O/'retry2/models'/models[0]['id']/'onsite'/f'{ids[0]}.npz');atoms={'Ni':first['Ni_atom'],'Br':first['Br_atom']};pos=rd(z,'0:pos');lat=rd(z,'0:lattice').reshape(3,3);trans=np.array(list(itertools.product(range(-2,3),repeat=3)))
def neighbors(a,aa,nshell):
 dist=np.linalg.norm(pos[aa][None,:,:]-pos[a]+(trans@lat)[:,None,:],axis=-1);flat=sorted((float(dist[t,j]),int(aa[j]),trans[t].tolist()) for t in range(len(trans)) for j in range(len(aa)) if dist[t,j]>1e-8)
 shells=[]
 for v in flat:
  if not shells or v[0]-shells[-1][0][0]>.02:
   if len(shells)==nshell:break
   shells.append([])
  shells[-1].append(v)
 return shells
ni_neighbors=[neighbors(int(a),atoms['Ni'],3) for a in atoms['Ni']];br_neighbors=[neighbors(int(a),atoms['Ni'],1)[0] for a in atoms['Br']]
def descr(sh):return {'distance_min_A':min(v[0] for v in sh),'distance_max_A':max(v[0] for v in sh),'image_count':len(sh),'images':[{'atom':v[1],'translation':v[2],'distance_A':v[0]} for v in sh]}
shells={'tolerance_A':.02,'definition':'逐周期像计数，按距离分前三物理壳；非正交晶格显式搜索 [-2,2]^3 并与 [-3,3]^3 核对；每个像等权，不按唯一原子去重','Ni':[{'atom':int(a),'shells':[descr(sh) for sh in ss],'shell1_plus3_image_count':len(ss[0])+len(ss[2])} for a,ss in zip(atoms['Ni'],ni_neighbors)],'Br':[{'atom':int(a),'bonded_Ni':descr(ss)} for a,ss in zip(atoms['Br'],br_neighbors)],'minimum_image_audit':'每对唯一 Ni 只留最小距离，仅有第1层6原子和第2层2原子，无第3层；用户授权改用物理周期像。','alias':'3x3周期性令第1与第3层方向均值和平方均值一致；1+2+3模型报告第1+3合并系数，以6+6个像加权平均，禁止拆成两份可识别系数。'}
# Expanded translation search verifies completeness of all shells.
for a,ss in zip(atoms['Ni'],ni_neighbors):
 tt=np.array(list(itertools.product(range(-3,4),repeat=3)));dd=np.linalg.norm(pos[atoms['Ni']][None,:,:]-pos[a]+(tt@lat)[:,None,:],axis=-1);assert int(((dd>1e-8)&(dd<=max(v[0] for v in ss[2])+.02)).sum())==sum(map(len,ss))
save(E/'shell-definitions.json',shells)
features={'Ni':[],'Br':[]};geommax=0.;latmax=0.
for i,sid in enumerate(ids):
 assert str(rd(z,f'{i}:structure_id').item()).split('__')[0]==sid
 pp=rd(z,f'{i}:pos');ll=rd(z,f'{i}:lattice').reshape(3,3);geommax=max(geommax,float(abs(pp-pos).max()));latmax=max(latmax,float(abs(ll-lat).max()));mg=rd(z,f'{i}:magmom');th=np.deg2rad(mg[:,2]);ph=np.deg2rad(mg[:,3]);u=np.column_stack([np.sin(th)*np.cos(ph),np.sin(th)*np.sin(ph),np.cos(th)])
 nf=[]
 for a,ss in zip(atoms['Ni'],ni_neighbors):
  cs=[np.array([u[a]@u[v[1]] for v in sh]) for sh in ss];nf.append([c.mean() for c in cs]+[(c*c).mean() for c in cs])
 bf=[]
 for sh in br_neighbors:
  us=np.array([u[v[1]] for v in sh]);pairs=[us[j]@us[k] for j in range(len(us)) for k in range(j+1,len(us))];bf.append([np.mean(pairs),np.linalg.norm(us.sum(0))])
 features['Ni'].append(nf);features['Br'].append(bf)
for el in features:features[el]=np.array(features[el])
assert geommax<1e-10 and latmax<1e-10
aliasmax=float(abs(features['Ni'][:,:,0]-features['Ni'][:,:,2]).max());assert aliasmax<1e-12
save(E/'geometry-verification.json',{'max_position_difference_A':geommax,'max_lattice_difference_A':latmax,'shell1_shell3_feature_difference':aliasmax,'Ni_shell_counts':[[len(sh) for sh in ss] for ss in ni_neighbors],'Br_bond_counts':[len(sh) for sh in br_neighbors]})
# Joint DFT/model target arrays: structures x atoms x 8, first target DFT.
levels={el:np.empty((N,len(atoms[el]),8)) for el in atoms};sens={el:np.empty((N,len(atoms[el]))) for el in atoms};stats=[];gauges=[]
for mi,m in enumerate(models):
 d=O/'retry2/models'/m['id'];stats.append(np.load(d/'statistics.npz'));gauges.append(json.loads((d/'global-gauge.json').read_text())['c'])
 assert list(map(str,stats[-1]['structures']))==ids
 for i,sid in enumerate(ids):
  with np.load(d/'onsite'/f'{sid}.npz') as b:
   for el,sk in [('Ni','Sdd'),('Br','Spp')]:
    assert np.array_equal(b[f'{el}_atom'],atoms[el]);s=b[f'{el}_{sk}'];n=s.shape[-1];den=np.sum(abs(s)**2,axis=(1,2))
    for target,ti in [('DFT',0),('model',mi+1)]:
     h=b[f'{el}_{target}'];h0=(h[:,:n,:n]+h[:,n:,n:])/2;lv=np.sum((s.conj()*h0).real,axis=(1,2))/den
     if ti==0 and mi>0:assert np.max(abs(levels[el][i,:,0]-lv))<1e-12
     levels[el][i,:,ti]=lv
    se=b[f'{el}_sensitivity'];sv=np.sum(((se[:,:n,:n]+se[:,n:,n:])*s).real,axis=(1,2))
    if mi>0:assert np.max(abs(sens[el][i]-sv))<1e-12
    sens[el][i]=sv
 print('read blocks',m['id'],flush=True)
np.savez_compressed(E/'energy-levels-descriptors.npz',structures=np.array(ids),Ni_levels=levels['Ni'],Br_levels=levels['Br'],Ni_features=features['Ni'],Br_features=features['Br'],Ni_sensitivity=sens['Ni'],Br_sensitivity=sens['Br'])
rows=[]
for el in atoms:
 names=['cos1','cos2','cos3','cos1_sq','cos2_sq','cos3_sq'] if el=='Ni' else ['bonded_pair_cos','bonded_sum_norm']
 for i,sid in enumerate(ids):
  for ai,a in enumerate(atoms[el]):
   for mi,m in enumerate(models):
    rr=dict(element=el,structure=sid,atom=int(a),model=m['id'],DFT_L=levels[el][i,ai,0],model_L=levels[el][i,ai,mi+1],fold=int(fold[i]));rr.update(dict(zip(names,features[el][i,ai])));rows.append(rr)
# Different element descriptor columns require separate CSVs.
for el in atoms:csvout(E/f'{el}-energy-levels-descriptors.csv',[r for r in rows if r['element']==el])

def fit(f,y,q):
 fq=f[q];yq=y[q];fm=fq.mean(0);ym=yq.mean(0);fc=fq-fm;yc=yq-ym;b=np.linalg.lstsq(fc.reshape(-1,f.shape[-1]),yc.reshape(-1,y.shape[-1]),rcond=None)[0];a=ym-np.einsum('ap,pt->at',fm,b);return b,a

def predict(f,b,a):return np.einsum('nap,pt->nat',f,b)+a

def r2(y,p):return 1-np.sum((y-p)**2)/np.sum((y-y.mean(0))**2)

configs={};best={};rrows=[];coeffrows=[];amp=[];fits={};bootcoef={};cvpred={}
for el in atoms:
 ff=features[el]
 if el=='Ni':
  f13=(6*ff[:,:,0]+6*ff[:,:,2])/12;g13=(6*ff[:,:,3]+6*ff[:,:,5])/12
  configs[el]=[('1',['cos1'],ff[:,:,[0]]),('1+2',['cos1','cos2'],ff[:,:,[0,1]]),('1+2+3',['cos1_plus3','cos2'],np.stack([f13,ff[:,:,1]],-1)),('1+2+3+squares',['cos1_plus3','cos2','cos1_plus3_sq','cos2_sq'],np.stack([f13,ff[:,:,1],g13,ff[:,:,4]],-1))]
 else:
  configs[el]=[('pair',['bonded_pair_cos'],ff[:,:,[0]]),('sum',['bonded_sum_norm'],ff[:,:,[1]]),('pair+sum',['bonded_pair_cos','bonded_sum_norm'],ff)]
 y=levels[el]
 for cname,names,f in configs[el]:
  b,a=fit(f,y,np.arange(N));pred=predict(f,b,a);cv=np.empty_like(y)
  for fi in [0,1]:
   bb,aa=fit(f,y,np.where(fold!=fi)[0]);cv[fold==fi]=predict(f[fold==fi],bb,aa)
  dftscore=r2(y[:,:,0],cv[:,:,0]);bc=np.array([fit(f,y,q)[0] for q in draws]);fits[el,cname]=(b,a);bootcoef[el,cname]=bc;cvpred[el,cname]=cv
  for ti,target in enumerate(['DFT']+[m['id'] for m in models]):
   rrows.append(dict(element=el,target=target,combination=cname,R2_crossfit=r2(y[:,:,ti],cv[:,:,ti]),R2_in_sample=r2(y[:,:,ti],pred[:,:,ti]),features=len(names),effective_design_rank=int(np.linalg.matrix_rank((f-f.mean(0)).reshape(-1,f.shape[-1]))),structures=N,split_seed=20261013))
   for k,name in enumerate(names):
    lo,hi=ci(bc[:,k,ti]);coef=b[k,ti];ratio=coef/b[k,0] if abs(b[k,0])>1e-12 else None;rb=bc[:,k,ti]/bc[:,k,0];rl,rh=ci(rb)
    coeffrows.append(dict(element=el,target=target,combination=cname,term=name,coefficient=float(coef),CI95_low=float(lo),CI95_high=float(hi),learned_fraction=ratio,fraction_CI95_low=float(rl) if ratio is not None else None,fraction_CI95_high=float(rh) if ratio is not None else None,DFT_CI_excludes_zero=bool(np.prod(ci(bc[:,k,0]))>0)))
  print('fit',el,cname,'DFT CV',dftscore,flush=True)
 # Prefer fewer features when CV scores equal within 1e-10; Ni 1+2 and 1+2+3 are identical.
 best[el]=max(configs[el],key=lambda c:(round(next(r['R2_crossfit'] for r in rrows if r['element']==el and r['target']=='DFT' and r['combination']==c[0]),10),-len(c[1])))[0]
 for ai in [-1]+list(range(len(atoms[el]))):
  yy=y[:,:,0]-y[:,:,0].mean(0);vec=yy if ai==-1 else yy[:,ai];boot=np.array([np.std((y[q,:,0]-y[q,:,0].mean(0)) if ai==-1 else y[q,ai,0]-y[q,ai,0].mean(),ddof=1) for q in draws]);lo,hi=ci(boot)
  amp.append(dict(element=el,atom='pooled' if ai==-1 else int(atoms[el][ai]),std_site_centered=float(np.std(vec,ddof=1)),CI95_low=float(lo),CI95_high=float(hi),raw_L_std=float(np.std(y[:,:,0] if ai==-1 else y[:,ai,0],ddof=1))))
csvout(E/'regression-R2.csv',rrows);csvout(E/'regression-coefficients.csv',coeffrows);csvout(E/'DFT-amplitude.csv',amp);save(E/'selected-descriptors.json',{'best_by_DFT_crossfit_R2':best,'selection':'最高结构交叉验证R2；分数相同优先较少特征。Br只有成键Ni描述量，不虚构第2、第3层。','bootstrap_n':2000,'seed':20261013})
slopes=[];slopeboots={}
for el in atoms:
 y=levels[el]
 for ai in [-1]+list(range(len(atoms[el]))):
  a=y if ai==-1 else y[:,ai:ai+1];cen=a-a.mean(0);xx=cen[:,:,0];yy=cen[:,:,1:];den=(xx**2).sum();s=(xx[:,:,None]*yy).sum((0,1))/den;corr=s*np.sqrt(den/(yy**2).sum((0,1)))
  bs=[];br=[]
  for q in draws:
   cc=a[q]-a[q].mean(0);xx=cc[:,:,0];yy=cc[:,:,1:];dd=(xx**2).sum();ss=(xx[:,:,None]*yy).sum((0,1))/dd;bs.append(ss);br.append(ss*np.sqrt(dd/(yy**2).sum((0,1))))
  bs=np.array(bs);br=np.array(br)
  if ai==-1:slopeboots[el]=bs
  for mi,m in enumerate(models):
   lo,hi=ci(bs[:,mi]);rl,rh=ci(br[:,mi]);slopes.append(dict(element=el,atom='pooled' if ai==-1 else int(atoms[el][ai]),model=m['id'],slope=float(s[mi]),slope_CI95_low=float(lo),slope_CI95_high=float(hi),Pearson=float(corr[mi]),Pearson_CI95_low=float(rl),Pearson_CI95_high=float(rh)))
csvout(E/'model-slopes.csv',slopes)
paired=[]
for el in atoms:
 bs=slopeboots[el][:,1]-slopeboots[el][:,0];lo,hi=ci(bs);s=[r for r in slopes if r['element']==el and r['atom']=='pooled'];paired.append(dict(element=el,pair='G96-long42 minus G96-short42',slope_increase=s[1]['slope']-s[0]['slope'],CI95_low=float(lo),CI95_high=float(hi)))
csvout(E/'short-long-slope-difference.csv',paired)
# First-order contraction: no eigenproblem or inference. Same v2 common TOTAL-error Huber weights.
jrows=[];jstruct=[];verify=[];oldrows=list(csv.DictReader((O/'first-order-contributions.csv').open()));exact=list(csv.DictReader((O/'corrected-J-ratios.csv').open()))
for mi,m in enumerate(models):
 parts=[];pnames=[]
 for el in atoms:
  yy=levels[el];err=yy[:,:,mi+1]-yy[:,:,0];cname=best[el];f=next(c[2] for c in configs[el] if c[0]==cname);b,a=fits[el,cname];pred=predict(f,b,a);expl=pred[:,:,mi+1]-pred[:,:,0];cv=cvpred[el,cname];excv=cv[:,:,mi+1]-cv[:,:,0]
  # Include site constants in explained projection; their varying sensitivity is retained.
  for label,v in [('all',err),('explained_in_sample',expl),('residual_in_sample',err-expl),('explained_crossfit',excv),('residual_crossfit',err-excv)]:parts.append((sens[el]*v).sum(1));pnames.append(el+'_'+label)
  if el=='Ni':
   gaugeparts=(sens[el]*(err-gauges[mi])).sum(1);assert np.max(abs(gaugeparts-stats[mi]['a_b_c'][:,0]))<1e-9
 parts=np.column_stack(parts);total=stats[mi]['total'];v2=np.load(V/'models'/m['id']/'binned-statistics.npz');assert max(abs(v2['total_first_order']-total))<1e-8
 lin,c=old.contribution(xj,total,parts);boots=[];tboots=[]
 for start in range(0,2000,25):
  q=draws[start:start+25];tl,bc=old.contribution(xj[q],total[q],parts[q]);boots.append(bc);tboots.append(tl)
 bc=np.concatenate(boots);bt=np.concatenate(tboots);jexact=float(next(r['J13_model'] for r in exact if r['model']==m['id'] and r['correction']=='baseline'));jdft=float(exact[0]['J13_DFT']);actual=jexact-jdft
 # append Ni+Br components, preserving additivity.
 comb=parts[:,:5]+parts[:,5:];combined=c[:5]+c[5:];bb=bc[:,:5]+bc[:,5:]
 vals=np.r_[c,combined];bv=np.column_stack([bc,bb]);labels=pnames+['Ni+Br_'+s for s in ['all','explained_in_sample','residual_in_sample','explained_crossfit','residual_crossfit']]
 for k,label in enumerate(labels):
  lo,hi=ci(bv[:,k]);fl,fh=ci(bv[:,k]/bt);jrows.append(dict(model=m['id'],component=label,J13_contribution=float(vals[k]),CI95_low=float(lo),CI95_high=float(hi),total_first_order_J13=float(lin),fraction_of_total_first_order=float(vals[k]/lin),fraction_CI95_low=float(fl),fraction_CI95_high=float(fh),actual_baseline_J13_error=actual,fraction_of_actual_error=float(vals[k]/actual),post_correction_ratio_first_order=float((jexact-vals[k])/jdft)))
 olda=float(next(r['J13_contribution'] for r in oldrows if r['model']==m['id'] and r['component']=='a_shift'));_,cg=old.contribution(xj,total,gaugeparts[:,None]);verify.append(dict(model=m['id'],Ni_gauge_adjusted_contribution=float(cg[0]),previous_Ni_shift_contribution=olda,difference=float(cg[0]-olda),max_contraction_difference=float(np.max(abs(gaugeparts-stats[mi]['a_b_c'][:,0]))),closure_max=float(np.max(abs(parts[:,0]-parts[:,1]-parts[:,2]))),crossfit_closure_max=float(np.max(abs(parts[:,0]-parts[:,3]-parts[:,4])))))
 for i,sid in enumerate(ids):jstruct.append(dict(model=m['id'],structure=sid,total_first_order_energy_error=float(total[i]),**dict(zip(labels,map(float,np.r_[parts[i],comb[i]])))))
 print('J',m['id'],'explained CV fraction',combined[3]/lin,flush=True)
csvout(E/'first-order-contributions.csv',jrows);csvout(E/'first-order-by-structure.csv',jstruct);csvout(E/'first-order-verification.csv',verify)
fig,ax=plt.subplots(7,2,figsize=(11,23))
for mi,m in enumerate(models):
 for ei,el in enumerate(atoms):
  yy=levels[el]-levels[el].mean(0);xx=yy[:,:,0].ravel();pp=yy[:,:,mi+1].ravel();aa=ax[mi,ei];aa.scatter(xx,pp,s=2,alpha=.2);lims=[min(xx.min(),pp.min()),max(xx.max(),pp.max())];aa.plot(lims,lims,'k--',lw=.7);aa.set_title(m['id']+' '+el);aa.set_xlabel('DFT L - site mean (native units)');aa.set_ylabel('Model L - site mean')
fig.tight_layout();fig.savefig(E/'DFT-model-level-scatter.png',dpi=150);plt.close(fig)
fig,axes=plt.subplots(1,2,figsize=(15,5))
for ei,el in enumerate(atoms):
 cname=best[el];names=next(c[1] for c in configs[el] if c[0]==cname);b,_=fits[el,cname];bc=bootcoef[el,cname]
 for ti,target in enumerate(['DFT']+[m['id'] for m in models]):
  xs=np.arange(len(names))+(ti-3.5)*.065;lo,hi=ci(bc[:,:,ti]);axes[ei].errorbar(xs,b[:,ti],yerr=[b[:,ti]-lo,hi-b[:,ti]],fmt='o',ms=3,label=target,capsize=2)
 axes[ei].set_xticks(np.arange(len(names)),names,rotation=15);axes[ei].axhline(0,color='gray',lw=.5);axes[ei].set_title(el+' '+cname);axes[ei].set_ylabel('Coefficient (native units)')
axes[1].legend(fontsize=6);fig.tight_layout();fig.savefig(E/'shell-coefficients.png',dpi=180);plt.close(fig)
print('analysis complete',flush=True)
