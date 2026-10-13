import os
os.environ.update(CUDA_VISIBLE_DEVICES='',JAX_PLATFORMS='cpu',JAX_ENABLE_X64='1',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='4',PYTHONDONTWRITEBYTECODE='1',MPLBACKEND='Agg',MPLCONFIGDIR='/tmp/mpl-smoothness-v3')
from pathlib import Path
import json,csv,io,zipfile,importlib.util,hashlib
import numpy as np
E=Path(__file__).resolve().parent.parent;C=E/'control';R=E.parents[1]
spec=importlib.util.spec_from_file_location('v2',C/'analyze-v2.py');v2=importlib.util.module_from_spec(spec);spec.loader.exec_module(v2)
# v2 module's path declaration has no writes; keep matplotlib runtime caches local.
os.environ['MPLCONFIGDIR']='/tmp/mpl-smoothness-v3'
plt=v2.plt;colors=v2.colors;plt.rcParams.update({'font.size':13})
load=v2.load

def save(p,v):
 with Path(p).open('w' if Path(p).exists() and '-v3' in Path(p).name else 'x') as f:json.dump(v,f,ensure_ascii=False,indent=2,allow_nan=False)
def write(p,rs):
 with Path(p).open('x',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rs[0]));w.writeheader();w.writerows(rs)
def textfile(p,s):
 with Path(p).open('x') as f:f.write(s)
def figure_save(fig,name):
 for ext in ['png','pdf']:
  p=E/f'{name}-v3.{ext}';fig.savefig(p,dpi=300,bbox_inches='tight')
 plt.close(fig)
def readarr(z,name):return np.load(io.BytesIO(z.read(name)),allow_pickle=False)
def getcurves(mi,m,tasks,d):
 rr={'direction':[],'magnitude':[]};paths={}
 for ti,t in enumerate(tasks):
  if t['model_index']!=mi:continue
  assert load(E/'tasks'/f'{ti:04d}'/'completion.json')['done']
  for kind,i,val in t['points']:
   p=E/'tasks'/f'{ti:04d}'/f'{d["structure_id"]}__{kind}-{i:03}.npz'
   with np.load(p) as z:
    a=z['onsite'];mom=z['magmom'];base=np.array(d['base_magmom']);expected=base.copy()
    if kind=='magnitude':
     expected[d['target_atom_0based'],1]=val;assert np.array_equal(mom,expected)
    rr[kind].append((i,val,a.copy()));paths[(kind,i)]=str(p)
 for k in rr:rr[k].sort()
 mag=np.array([x[1] for x in rr['magnitude']]);h=np.stack([x[2] for x in rr['magnitude']]);assert len(h)==121
 return rr,paths,mag,h

def mechanisms(defs,models):
 import inspect,jax,jax.numpy as jnp
 from deepx.Xwg3MTuvTDUubPGid.XtSQ5EVARPeiYODRG.XR2lzmhxcRIgjPiTE.Xgx1bZLbnSz0RW2kQ import SO3MagneticEmbedding,MagneticTail
 mesh=jax.sharding.Mesh(np.array(jax.devices()),('data',));sharding={'trivial_pspec':jax.sharding.NamedSharding(mesh,jax.P())}
 evidence={};dist=[];basisrows=[]
 for mat,d in defs.items():
  train=set(map(str,load(d['split'])['train']));values=[];virtual_counts=[]
  with zipfile.ZipFile(d['source_graph']) as z:
   ids=readarr(z,'__info__:all_structure_id.npy')
   for i,s in enumerate(ids):
    x=readarr(z,f'{i}:x.npy');virtual_counts.append(int(np.sum(x==250)))
    if str(s) in train:
     mom=readarr(z,f'{i}:magmom.npy');values.extend(mom[(x==d['element_Z'])&(mom[:,0]==1),1].tolist())
  vals=np.array(values,dtype=float)
  for i,val in enumerate(vals):dist.append(dict(material=mat,sample=i,magnitude_muB=val))
  m=next(m for m in models if m['material']==mat and m['basis']=='G160');var=load(Path(m['source'])/'variables.json');mu=var['magmom_mean'];sd=var['magmom_std']
  emb=SO3MagneticEmbedding(magmom_mean=mu,magmom_std=sd,param_dtype=jnp.float64,sharding_info=sharding);b=emb.nn_magmod_basis;centers=np.array(b.offsets);width=np.array(b.widths)
  grid=np.array(d['magnitude_grid_muB']);inp=np.tile(np.array(d['base_magmom'])[d['target_atom_0based']],(len(grid),1));inp[:,1]=grid
  angular,radial=emb(jnp.array(inp));rb=np.array(radial);expected=np.array(b(jnp.array((grid-mu)/sd)));err=float(np.max(abs(rb-expected)));assert err<1e-12
  formula=np.exp(-((grid[:,None]-mu)/sd-centers)**2/(2*width**2));assert np.max(abs(formula-rb))<1e-12
  for i in range(len(centers)):basisrows.append(dict(material=mat,center_index=i,standardized_center=float(centers[i]),center_muB=float(mu+sd*centers[i]),width_standardized=float(width[i]),width_muB=float(sd*width[i])))
  np.savez_compressed(C/f'{mat}-magnitude-embedding-v3.npz',magnitude_muB=grid,radial_basis=rb,centers_standardized=centers,widths_standardized=width,centers_muB=mu+sd*centers)
  evidence[mat]=dict(source_graph=d['source_graph'],structures=len(ids),serialized_Z250_count_max=max(virtual_counts),serialized_Z250_count_sum=sum(virtual_counts),magnetic_atoms_per_reference=int(np.sum(np.array(d['base_magmom'])[:,0]==1)),train_samples=len(vals),training_quantiles_muB={str(q):float(np.quantile(vals,q)) for q in [0,.01,.05,.25,.5,.75,.95,.99,1]},training_mean_muB=float(vals.mean()),training_std_muB=float(vals.std()),model_magmom_mean=mu,model_magmom_std=sd,elements=var['elements'],embedding_class=SO3MagneticEmbedding.__module__+'.SO3MagneticEmbedding',embedding_init_signature=str(inspect.signature(SO3MagneticEmbedding.__init__)),embedding_doc=SO3MagneticEmbedding.__doc__,tail_signature=str(inspect.signature(MagneticTail.__call__)),num_magnitude_gaussians=len(centers),centers_standardized=centers.tolist(),widths_standardized=width.tolist(),magnitude_basis_vs_standardized_gaussian_max_error=err,grid_basis_max_per_point=rb.max(1).tolist(),virtual_node_distance_hypothesis='not supported: serialized graphs contain no Z250; current magnetic embedding consumes magmom directly; runtime species 250 purpose unverified',physical_edges='scan graph copies edge_index and edge_attr unchanged; MagneticTail consumes existing edge_index and edge_vec, no radius argument for new neighbor search')
 save(C/'magnitude-mechanism-v3.json',evidence);write(C/'training-magnitude-distribution-v3.csv',dist);write(C/'magnitude-basis-centers-v3.csv',basisrows)
 return evidence

def main():
 defs=load(C/'scan-definition.json');models=load(C/'models.json');tasks=load(C/'tasks.json');pairs=load(C/'matched-models.json');curves={};stats=[];checks=[]
 redraw=(C/'magnitude-mechanism-v3.json').exists();mech=load(C/'magnitude-mechanism-v3.json') if redraw else mechanisms(defs,models)
 for mi,m in enumerate(models):
  if redraw and m['id'] not in pairs[m['material']]['short']+pairs[m['material']]['long']:continue
  d=defs[m['material']];rr,paths,mag,h=getcurves(mi,m,tasks,d);center=60;diff=np.abs(h-h[center]);maxdiff=diff.max((1,2));ok=maxdiff<=.001;lo=hi=center
  while lo>0 and ok[lo-1]:lo-=1
  while hi<120 and ok[hi+1]:hi+=1
  diag=np.eye(h.shape[1],dtype=bool)
  # Both outer platforms, reference is midpoint of training range; complex element magnitude.
  for side,index in [('low',0),('high',120)]:
   delta=h[index]-h[center];ad=abs(delta);changed=ad>.001;diagpower=float(np.sum(abs(delta[diag])**2));totalpower=float(np.sum(ad**2))
   stats.append(dict(model=m['id'],material=m['material'],basis=m['basis'],stage=m['stage'],side=side,center_muB=float(mag[center]),platform_muB=float(mag[index]),changed_fraction=float(changed.mean()),changed_elements=int(changed.sum()),elements=ad.size,max_change_meV=float(ad.max()*1000),diagonal_changed_fraction=float(changed[diag].mean()),offdiagonal_changed_fraction=float(changed[~diag].mean()),diagonal_squared_change_fraction=diagpower/totalpower if totalpower else 0,stable_sampled_min_muB=float(mag[lo]),stable_sampled_max_muB=float(mag[hi]),unstable_adjacent_low_muB=float(mag[lo-1]) if lo>0 else None,unstable_adjacent_high_muB=float(mag[hi+1]) if hi<120 else None,training_min_muB=d['training_min_muB'],training_max_muB=d['training_max_muB'],training_range_all_stable=bool(ok[20:101].all()),max_training_change_meV=float(maxdiff[20:101].max()*1000)))
  if m['id'] in pairs[m['material']]['short']+pairs[m['material']]['long']:
   blocks=np.stack([x[2] for x in rr['direction']])*1000;y=np.stack([blocks.real,blocks.imag],axis=-1);f,amp,power,total=v2.transform(y);selected=np.argsort(total.ravel(),kind='stable')[::-1][:total.size//2];active=np.zeros(total.size,bool);active[selected]=True;active=active.reshape(total.shape);specamp=amp[:,active];median=np.median(specamp,axis=1);q25,q75=np.quantile(specamp,[.25,.75],axis=1);floor25,floor75=np.quantile(specamp[119:180],[.25,.75]);tail=np.maximum.accumulate(median[::-1])[::-1];hits=np.flatnonzero(tail<=floor75);hit=int(hits[0]+1) if len(hits) else None
   high=np.sqrt(np.sum(power[8:],axis=(0,3)));tot=np.sqrt(np.sum(total**2,axis=-1));heat=np.divide(high,tot,out=np.full_like(high,np.nan),where=tot>0)
   curves[m['id']]=dict(m=m,y=y,heat=heat,mag=mag,h=h,median=median,q25=q25,q75=q75,floor25=float(floor25),floor75=float(floor75),floor_hit=hit)
   for idx in [59,61,20,100,0,120]:checks.append(dict(model=m['id'],point=idx,magnitude_muB=float(mag[idx]),onsite_file=paths[('magnitude',idx)],magmom_readback_passed=True,other_atoms_unchanged=True,direction_unchanged=True))
  print('CHECKED',m['id'],flush=True)
 if not redraw:write(C/'magnitude-cliff-statistics-v3.csv',stats);save(C/'magnitude-input-readback-v3.json',checks)
 grouped=[];selections={}
 for mat,d in defs.items():
  ids=pairs[mat]['short']+pairs[mat]['long'];cv=[curves[i] for i in ids];ls=v2.labels(d,28);sel=load(C/f'{mat}-figure-selection-v2.json');xidx=(sel['first']['row'],sel['first']['column'],0 if sel['first']['component']=='real' else 1);ss=sel['second'];yidx=(ss['row'],ss['column'],0 if ss['component']=='real' else 1)
  # Preserve exact v2 panel a selection, including NiBr2's real diagonal ordinate.
  fig=plt.figure(figsize=(17,9.5));gs=fig.add_gridspec(2,4,height_ratios=[1.4,1],hspace=.8,wspace=.5);a=fig.add_subplot(gs[0,:2]);b=fig.add_subplot(gs[0,2:]);hm=[fig.add_subplot(gs[1,i]) for i in range(4)]
  palette=['#0072B2','#D55E00','#0072B2','#D55E00'];styles=['-','-','--','--'];allfloor=[]
  for k,(c,col,sty) in enumerate(zip(cv,palette,styles)):
   m=c['m'];lab=v2.label(m);x=c['y'][(slice(None),)+xidx];y=c['y'][(slice(None),)+yidx];x=x-x.mean();y=y-y.mean();a.plot(np.r_[x,x[0]],np.r_[y,y[0]],sty,color=col,label=lab,lw=1.8);a.scatter(x[0],y[0],color=col,s=20)
   a.annotate('',xy=(x[12],y[12]),xytext=(x[0],y[0]),arrowprops=dict(arrowstyle='->',color=col,lw=1.3))
   n=np.arange(1,41);b.semilogy(n,c['median'][:40],sty,color=col,label=lab,lw=1.8);b.fill_between(n,c['q25'][:40],c['q75'][:40],color=col,alpha=.12);b.axhline(m['validation_mae']*1000,ls=':',color=col,lw=1,label='验证误差' if k==0 else None);allfloor.extend([c['floor25'],c['floor75']])
   hit=c['floor_hit']
   if hit and hit<=40:
    b.scatter(hit,c['median'][hit-1],color=col,s=25,zorder=6);b.annotate(f'n={hit}',(hit,c['median'][hit-1]),xytext=(-50+35*k,22+19*(k%2)),textcoords='offset points',color=col,fontsize=11,arrowprops=dict(arrowstyle='-',color=col))
  a.set(xlabel=v2.ename(xidx,ls)+' − 均值（meV）',ylabel=v2.ename(yidx,ls)+' − 均值（meV）',title='(a) 固定大小，磁矩转一圈');a.set_aspect('equal',adjustable='box');a.legend(fontsize=10);a.grid(alpha=.2)
  b.axhspan(min(allfloor),max(allfloor),color='gray',alpha=.25,label='双精度数值底');b.set(xlim=(1,40),xlabel='谐波阶数 n',ylabel='谐波幅度中位数（meV）',title='(b) 变化最大的前一半分量');b.set_xticks([1,5,10,15,20,25,30,35,40]);b.grid(alpha=.15);b.legend(loc='upper center',bbox_to_anchor=(.5,-.20),ncol=2,fontsize=10,frameon=False)
  orbital=np.array([l for l in d['orbital_map'][str(d['element_Z'])] for _ in range(2*l+1)]);norb=len(orbital);group=[]
  for c in cv:
   g=np.full((3,9),np.nan)
   for l1 in range(3):
    ii=np.flatnonzero(orbital==l1)
    for l2 in range(3):
     jj=np.flatnonzero(orbital==l2)
     for sp,(oi,oj) in enumerate([(0,0),(norb,norb),(0,norb)]):
      vals=c['heat'][np.ix_(ii+oi,jj+oj)];valid=vals[np.isfinite(vals)];val=float(np.median(valid)) if len(valid) else np.nan;g[l1,l2*3+sp]=val;grouped.append(dict(material=mat,model=c['m']['id'],row_orbital='spd'[l1],column_orbital='spd'[l2],spin=['↑↑','↓↓','↑↓'][sp],median_element_ratio=val,element_count=len(valid)))
   group.append(g)
  positive=np.concatenate([g[np.isfinite(g)&(g>0)] for g in group]);norm=colors.LogNorm(vmin=max(positive.min(),1e-16),vmax=positive.max())
  for ax,g,c in zip(hm,group,cv):
   im=ax.imshow(g,norm=norm,cmap='magma',aspect='auto',extent=(-.5,8.5,2.5,-.5));ax.set_yticks(range(3),list('spd'),fontsize=15);ax.set_xticks(range(9),['↑↑','↓↓','↑↓']*3,fontsize=11,rotation=45);ax.set_title(v2.label(c['m']).replace(' 个基函数，','\n'),fontsize=13);ax.set_xlabel('s                 p                 d',fontsize=15);ax.set_ylabel('行轨道',fontsize=12)
   for xx in [2.5,5.5]:ax.axvline(xx,color='white',lw=2)
  fig.subplots_adjust(left=.07,right=.90,top=.88,bottom=.10);cbax=fig.add_axes([.925,.12,.015,.25]);fig.colorbar(im,cax=cbax,label='逐元素比值中位数（对数）');fig.text(.07,.43,'(c) 按 s / p / d 合并径向函数；每格依次 ↑↑、↓↓、↑↓',fontsize=14)
  fig.suptitle(f'{mat}：目标原子 onsite 的方向响应 | 结构 {d["structure_id"]}',fontsize=19);figure_save(fig,f'{mat}-main')
  # Original element-level heatmaps retained separately with exact v2 heat calculation.
  fig,axs=plt.subplots(1,4,figsize=(20,7));pos=np.concatenate([c['heat'][np.isfinite(c['heat'])&(c['heat']>0)] for c in cv]);norm=colors.LogNorm(vmin=max(pos.min(),1e-16),vmax=pos.max())
  for ax,c in zip(axs,cv):
   im=ax.imshow(c['heat'],norm=norm,cmap='magma');ax.set_xticks(range(28),ls,rotation=90,fontsize=7);ax.set_yticks(range(28),ls,fontsize=7);ax.set_title(v2.label(c['m']),fontsize=12)
  fig.colorbar(im,ax=axs,label='第9阶及以上 RMS / 总变化 RMS',shrink=.6);fig.suptitle(mat+'：补充图，逐矩阵元方向响应');figure_save(fig,f'{mat}-element-heatmap-supplement')
  # Three representative elements selected jointly across four models, based on maximum complex change.
  amp=np.mean([abs(c['h']-c['h'][60]).max(0) for c in cv],axis=0);big=tuple(map(int,np.unravel_index(np.argmax(amp),amp.shape)));di=np.flatnonzero(orbital==2);dd=int(di[np.argmax(np.diag(amp)[di])]);idxs=[big,(dd,dd),(xidx[0],xidx[1])];selections[mat]=dict(elements=idxs,floor_crossings={c['m']['id']:c['floor_hit'] for c in cv})
  fig,axs=plt.subplots(1,3,figsize=(17,6.5));fig.subplots_adjust(top=.77,bottom=.28,wspace=.35)
  for ax,(i,j),name in zip(axs,idxs,['变化最大元素','d 轨道对角元','(a) 自旋翻转元']):
   for c,col,sty in zip(cv,palette,styles):
    delta=(c['h'][:,i,j]-c['h'][60,i,j])*1000;ax.plot(c['mag'],delta.real,sty,color=col,label=v2.label(c['m']),lw=1.8)
    if i!=j:ax.plot(c['mag'],delta.imag,sty,color=col,alpha=.65,lw=1.1)
   ax.axvspan(d['training_min_muB'],d['training_max_muB'],color='#56B4E9',alpha=.16);ax.axhline(0,color='gray',lw=.7);ax.set(title=name+f'\nH[{ls[i]}, {ls[j]}]',xlabel='磁矩大小（μB）',ylabel='相对范围中心的变化（meV）');ax.grid(alpha=.15)
  handles,leglabels=axs[1].get_legend_handles_labels();fig.legend(handles,leglabels,loc='lower center',bbox_to_anchor=(.5,.07),ncol=2,fontsize=11,frameon=False)
  fig.suptitle(f'{mat}：训练集磁矩大小几乎不变，范围外为外推',fontsize=18,y=.96);fig.text(.5,.03,'浅色底：训练范围；非对角元同时画实部和虚部（虚部较淡）。大小直接标准化后送入16个 Gaussian 基函数。',ha='center',fontsize=12);figure_save(fig,f'{mat}-magnitude')
 if not redraw:write(C/'orbital-group-ratios-v3.csv',grouped)
 save(C/'figure-selections-v3.json',selections)
 # Report finalized after CPU reinference receipts arrive.
 print('FIGURES_DONE',flush=True)
if __name__=='__main__':main()
