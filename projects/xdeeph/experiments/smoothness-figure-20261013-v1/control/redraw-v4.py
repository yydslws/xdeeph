import os
from pathlib import Path
E=Path(__file__).resolve().parent.parent; C=E/'control'; R=E.parents[1]
os.environ.update(CUDA_VISIBLE_DEVICES='',JAX_PLATFORMS='cpu',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1',MPLBACKEND='Agg',MPLCONFIGDIR=str(C/'mpl-v4'))
import json,csv,hashlib,re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib import font_manager,colors
font_manager.fontManager.addfont(R/'control/energy-validation-20261009-v1/fonts/NotoSansCJKsc-Regular.otf')
plt.rcParams.update({'font.family':'Noto Sans CJK SC','axes.unicode_minus':False,'font.size':17,'pdf.fonttype':42})
load=lambda p:json.loads(Path(p).read_text())
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(8*2**20),b''):h.update(b)
 return h.hexdigest()
def labels(d):
 names=[];seen={}
 for l in d['orbital_map'][str(d['element_Z'])]:
  seen[l]=seen.get(l,0)+1
  names += [f'{"spd"[l]}{seen[l]}(m={mm})' for mm in range(-l,l+1)]
 return [s+t for t in ['↑','↓'] for s in names]
def label(m):return ('Gaussian ' if m['basis'][0]=='G' else 'Bessel ')+m['basis'][1:]+'，'+('短训练' if m['stage']=='short' else '长训练')
def savefig(fig,name):
 for ext in ['png','pdf']:
  with (E/f'{name}-v4.{ext}').open('xb') as f:fig.savefig(f,format=ext,dpi=300)
 plt.close(fig)
def main():
 defs=load(C/'scan-definition.json');models=load(C/'models.json');pairs=load(C/'matched-models.json');tasks=load(C/'tasks.json');selections=load(C/'figure-selections-v3.json')
 ids=[i for v in pairs.values() for i in v['short']+v['long']]
 protected=[p for p in E.iterdir() if p.is_file()]+[R/'HANDOFF.md']+list(C.glob('*v3*'))
 protected=[p for p in protected if p.is_file() and '-v4' not in p.name]
 before={str(p):sha(p) for p in protected}
 cache=C/'plot-data-v4.npz'
 if not cache.exists():
  buckets={i:[] for i in ids}
  for chunk in pd.read_csv(E/'spectrum-v2.csv',usecols=['model','harmonic_order','amplitude_meV','in_top_half'],chunksize=500000):
   ch=chunk[chunk.model.isin(ids)&(chunk.in_top_half==1)&(chunk.harmonic_order<=40)]
   for i,g in ch.groupby('model'):buckets[i].append(g[['harmonic_order','amplitude_meV']])
  data={}
  for i in ids:
   frame=pd.concat(buckets[i]);data[i+'__spectrum']=np.array([np.quantile(frame.loc[frame.harmonic_order==n,'amplitude_meV'],[.25,.5,.75]) for n in range(1,41)]).T
  for mi,m in enumerate(models):
   if m['id'] not in ids:continue
   d=defs[m['material']];rr={'direction':[],'magnitude':[]}
   for ti,t in enumerate(tasks):
    if t['model_index']!=mi:continue
    for kind,index,value in t['points']:
     p=E/'tasks'/f'{ti:04d}'/f'{d["structure_id"]}__{kind}-{index:03d}.npz'
     with np.load(p,allow_pickle=False) as z:rr[kind].append((index,z['onsite'].copy()))
   for kind in rr:
    rr[kind].sort();data[m['id']+'__'+kind]=np.stack([v for _,v in rr[kind]])
  with cache.open('xb') as f:np.savez_compressed(f,**data)
 data=np.load(cache,allow_pickle=False)
 summary={r['model']:r for r in csv.DictReader((E/'model-spectrum-summary-v2.csv').open())}
 groups=list(csv.DictReader((C/'orbital-group-ratios-v3.csv').open()))
 palette=['#0072B2','#D55E00','#0072B2','#D55E00']; styles=['-','-','--','--']; diagnostics={}
 footer=['(a) 每 1 度取一个已保存的值，共 360 点；两轴都减去一圈平均值，四个模型的圈在图上重合。',
 '(b) 360 个值拆成每圈起伏 1 次、2 次……的成分；取变化最大的一半实／虚分量的中位数，色带为中间一半。',
 '(c) 每个矩阵元先算第 9 阶以上的起伏占总变化的比例，再在每个轨道／自旋格里取中位数。']
 for mat,d in defs.items():
  mids=pairs[mat]['short']+pairs[mat]['long']; mods=[next(m for m in models if m['id']==i) for i in mids]; ls=labels(d)
  sel=load(C/f'{mat}-figure-selection-v2.json'); xx=sel['first']; yy=sel['second']; xij=(xx['row'],xx['column']);yij=(yy['row'],yy['column'])
  fig=plt.figure(figsize=(20,11.25));a=fig.add_axes([.075,.585,.35,.255]);b=fig.add_axes([.545,.585,.405,.255])
  atom='Cr' if mat=='CrI3' else 'Ni'
  fig.suptitle(f'{mat}：转动一个 {atom} 原子的磁矩，它自己的哈密顿量块怎么变',fontsize=25,y=.985)
  fig.text(.075,.915,'(a) 磁矩大小不变，方向转一圈',fontsize=21)
  if mat=='CrI3':subtitle='矩阵元 H[p1(m=−1)↑, p1(m=−1)↓]，自旋翻转项'
  else:subtitle='横轴：自旋翻转项；纵轴：同轨道自旋不翻转项'
  fig.text(.075,.873,subtitle,fontsize=16)
  fig.text(.545,.915,'(b) 把每条曲线拆成不同快慢的起伏',fontsize=21)
  fig.text(.545,.873,'第 n 阶 = 转一圈起伏 n 次的成分；降得越快越光滑',fontsize=16)
  diag=[]; floors=[]
  for m,col,sty in zip(mods,palette,styles):
   h=data[m['id']+'__direction']*1000; xv=h[:,xij[0],xij[1]].real; yv=getattr(h[:,yij[0],yij[1]],'real' if yy['component']=='real' else 'imag');xv=xv-xv.mean();yv=yv-yv.mean()
   a.plot(np.r_[xv,xv[0]],np.r_[yv,yv[0]],sty,color=col,lw=2.3);a.scatter(xv[0],yv[0],color=col,s=22);a.annotate('',xy=(xv[15],yv[15]),xytext=(xv[0],yv[0]),arrowprops=dict(arrowstyle='->',color=col,lw=1.8))
   z=h[:,xij[0],xij[1]]; zr=z.real-z.real.mean();zi=z.imag-z.imag.mean()
   diag.append(dict(model=m['id'],real_span_meV=float(np.ptp(zr)),imag_span_meV=float(np.ptp(zi)),real_imag_correlation=float(np.corrcoef(zr,zi)[0,1]),projection_correlation=float(np.corrcoef(xv,yv)[0,1])))
   q25,med,q75=data[m['id']+'__spectrum'];n=np.arange(1,41);b.semilogy(n,med,sty,color=col,lw=2.3,label=label(m));b.fill_between(n,q25,q75,color=col,alpha=.14);b.axhline(m['validation_mae']*1000,color=col,ls=':',lw=1.3)
   s=summary[m['id']];floors += [float(s['noise_floor_q25_meV']),float(s['noise_floor_q75_meV'])]
  if mat=='CrI3':a.set(xlabel='实部（meV，已减去一圈的平均值）',ylabel='虚部（meV，已减去一圈的平均值）')
  else:
   a.set(xlabel='H[d1(m=1)↑, d1(m=1)↓] 实部，自旋翻转项\n（meV，已减去一圈的平均值）',ylabel='H[d1(m=1)↑, d1(m=1)↑] 实部\n自旋不翻转项（meV，已减去一圈的平均值）');a.xaxis.label.set_fontsize(15);a.yaxis.label.set_fontsize(15)
  a.set_aspect('equal',adjustable='box');a.grid(alpha=.2)
  b.axhspan(min(floors),max(floors),color='gray',alpha=.25,label='数值底（计算机舍入误差）');b.plot([],[],':',color='gray',label='验证误差（模型的平均预测误差）')
  b.set(xlim=(1,40),xlabel='阶数 n（转一圈起伏的次数）',ylabel='第 n 阶起伏的幅度（meV，对数）');b.set_xticks([1,10,20,30,40]);b.grid(alpha=.15)
  handles,leglabels=b.get_legend_handles_labels();fig.legend(handles,leglabels,loc='center',bbox_to_anchor=(.5,.497),ncol=3,fontsize=16,frameon=False)
  fig.text(.075,.425,'(c) 所有矩阵元：细碎起伏占多少',fontsize=21)
  fig.text(.075,.385,'每个大格里三列依次是 ↑↑、↓↓、↑↓；颜色越暗越光滑',fontsize=17)
  gg=[]
  for mid in mids:
   g=np.full((3,9),np.nan)
   for r in groups:
    if r['model']==mid:g['spd'.index(r['row_orbital']),'spd'.index(r['column_orbital'])*3+['↑↑','↓↓','↑↓'].index(r['spin'])]=float(r['median_element_ratio'])
   gg.append(g)
  pos=np.concatenate([g[np.isfinite(g)&(g>0)] for g in gg]);norm=colors.LogNorm(vmin=max(pos.min(),1e-16),vmax=pos.max())
  for k,(g,m) in enumerate(zip(gg,mods)):
   ax=fig.add_axes([.075+k*.211,.205,.18,.125]);im=ax.imshow(g,norm=norm,cmap='magma',aspect='auto');ax.set_xticks([1,4,7],list('spd'));ax.set_yticks(range(3),list('spd'));ax.set_title(label(m),fontsize=16,pad=9)
   for v in [2.5,5.5]:ax.axvline(v,color='white',lw=2)
   if k==0:ax.set_ylabel('行轨道',fontsize=15)
  cbax=fig.add_axes([.927,.205,.013,.125]);cb=fig.colorbar(im,cax=cbax);cb.set_label('第 9 阶以上的起伏\n÷ 总变化（对数）',fontsize=15);cb.ax.tick_params(labelsize=13)
  for y,s in zip([.127,.09,.053],footer):fig.text(.075,y,s,fontsize=15)
  savefig(fig,mat+'-main')
  fig,axs=plt.subplots(1,3,figsize=(20,11.25));fig.subplots_adjust(left=.065,right=.97,top=.79,bottom=.36,wspace=.32)
  elements=selections[mat]['elements'];units=[]
  for ax,(i,j),name in zip(axs,elements,['四模型平均后变化最大的矩阵元','d 轨道对角元','主图 (a) 用的自旋翻转元']):
   deltas=[(data[m['id']+'__magnitude'][:,i,j]-data[m['id']+'__magnitude'][60,i,j])*1000 for m in mods]
   unit='eV' if max(np.max(np.abs(v)) for v in deltas)>=10000 else 'meV';units.append(unit);factor=1000 if unit=='eV' else 1
   for m,delta,col,sty in zip(mods,deltas,palette,styles):
    ax.plot(d['magnitude_grid_muB'],delta.real/factor,sty,color=col,label=label(m),lw=2.4)
    if i!=j:ax.plot(d['magnitude_grid_muB'],delta.imag/factor,sty,color=col,alpha=.5,lw=1.8)
   ax.axvspan(d['training_min_muB'],d['training_max_muB'],color='#56B4E9',alpha=.16);ax.axhline(0,color='gray',lw=.8)
   ax.set(title=name+f'\nH[{ls[i]}, {ls[j]}]',xlabel='磁矩大小（μB）',ylabel=f'相对训练范围中点的变化（{unit}）');ax.title.set_fontsize(18);ax.yaxis.label.set_fontsize(17);ax.grid(alpha=.15)
  fig.suptitle(f'{mat}：训练集磁矩大小几乎不变，范围外为外推',fontsize=25,y=.97)
  fig.text(.065,.865,'每条曲线减去同一模型在训练范围中点的值；实线为短训练，虚线为长训练；虚部用较淡的线。',fontsize=17)
  handles,leglabels=axs[1].get_legend_handles_labels();fig.legend(handles,leglabels,loc='center',bbox_to_anchor=(.5,.255),ncol=2,fontsize=18,frameon=False)
  magfooter=['浅蓝底 = 训练集里这种原子磁矩大小的最小值到最大值；范围外没有训练数据，是模型外推。','磁矩大小先按训练集的平均值和标准差归一化，再送进 16 个 Gaussian 函数；训练集里大小几乎不变，所以范围外的值没有约束。']
  for y,s in zip([.135,.085],magfooter):fig.text(.065,y,s,fontsize=16)
  savefig(fig,mat+'-magnitude');diagnostics[mat]=dict(panel_a=diag,magnitude_units=units,main_footer=footer,magnitude_footer=magfooter)
 for p,h in before.items():assert sha(Path(p))==h,p
 with (C/'redraw-check-v4.json').open('x') as f:json.dump(dict(no_inference=True,no_spectrum_transform=True,cpu_only=True,protected_hashes=before,unchanged=True,diagnostics=diagnostics),f,ensure_ascii=False,indent=2)
 print(json.dumps(diagnostics,ensure_ascii=False,indent=2))
if __name__=='__main__':main()
