import os
from pathlib import Path
E=Path(__file__).resolve().parent.parent; C=E/'control'; R=E.parents[1]
os.environ.update(CUDA_VISIBLE_DEVICES='',JAX_PLATFORMS='cpu',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1',MPLBACKEND='Agg',MPLCONFIGDIR=str(C/'mpl-v5'))
import json,csv,hashlib,re
import numpy as np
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
  with (E/f'{name}-v5.{ext}').open('wb') as f:fig.savefig(f,format=ext,dpi=300)
 fig.canvas.draw()
 renderer=fig.canvas.get_renderer()
 for ax in fig.axes:
  for lab,ticks in [(ax.xaxis.label,ax.get_xticklabels()),(ax.yaxis.label,ax.get_yticklabels())]:
   assert '\n' not in lab.get_text(), lab.get_text()
   if lab.get_text():
    box=lab.get_window_extent(renderer)
    assert not any(box.overlaps(t.get_window_extent(renderer)) for t in ticks if t.get_visible() and t.get_text()),lab.get_text()
 for t in fig.texts:
  for other in fig.texts:
   if t is not other and t.get_text() and other.get_text():
    assert not t.get_window_extent(renderer).overlaps(other.get_window_extent(renderer)),(t.get_text(),other.get_text())
 plt.close(fig)
def main():
 defs=load(C/'scan-definition.json');models=load(C/'models.json');pairs=load(C/'matched-models.json');tasks=load(C/'tasks.json');selections=load(C/'figure-selections-v3.json')
 ids=[i for v in pairs.values() for i in v['short']+v['long']]
 protected=[p for p in E.iterdir() if p.is_file()]+[R/'HANDOFF.md']+list(C.glob('*v3*'))
 protected=[p for p in protected if p.is_file() and '-v5' not in p.name]
 before={str(p):sha(p) for p in protected}
 cache=C/'plot-data-v4.npz'
 assert cache.exists(), 'Use saved v4 plot data only'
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
  else:subtitle='横轴：自旋翻转项 H[d1(m=1)↑, d1(m=1)↓]\n纵轴：同自旋项 H[d1(m=1)↑, d1(m=1)↑]' 
  fig.text(.075,.856 if mat=='NiBr2' else .873,subtitle,fontsize=16,va='bottom' if mat=='NiBr2' else 'baseline')
  fig.text(.545,.915,'(b) 把每条曲线拆成不同快慢的起伏',fontsize=21)
  fig.text(.545,.873,'第 n 阶 = 转一圈起伏 n 次的成分；降得越快越光滑',fontsize=16)
  diag=[]; floors=[]
  for m,col,sty in zip(mods,palette,styles):
   h=data[m['id']+'__direction']*1000; xv=h[:,xij[0],xij[1]].real; yv=getattr(h[:,yij[0],yij[1]],'real' if yy['component']=='real' else 'imag');xv=xv-xv.mean();yv=yv-yv.mean()
   a.plot(np.r_[xv,xv[0]],np.r_[yv,yv[0]],sty,color=col,lw=2.3);a.scatter(xv[0],yv[0],color=col,s=22);a.annotate('',xy=(xv[15],yv[15]),xytext=(xv[0],yv[0]),arrowprops=dict(arrowstyle='->',color=col,lw=1.8))
   q25,med,q75=data[m['id']+'__spectrum'];n=np.arange(1,41);b.semilogy(n,med,sty,color=col,lw=2.3,label=label(m));b.fill_between(n,q25,q75,color=col,alpha=.14);b.axhline(m['validation_mae']*1000,color=col,ls=':',lw=1.3)
   s=summary[m['id']];floors += [float(s['noise_floor_q25_meV']),float(s['noise_floor_q75_meV'])]
  if mat=='CrI3':a.set(xlabel='实部（meV）',ylabel='虚部（meV）')
  else:a.set(xlabel='自旋翻转项的实部（meV）',ylabel='同自旋项的实部（meV）')
  a.set_aspect('equal',adjustable='box');a.grid(alpha=.2)
  b.axhspan(min(floors),max(floors),color='gray',alpha=.25,label='数值底（计算机舍入误差）');b.plot([],[],':',color='gray',label='验证误差（模型的平均预测误差）')
  b.set(xlim=(1,40),xlabel='阶数 n（转一圈起伏的次数）',ylabel='起伏幅度（meV）');b.set_xticks([1,10,20,30,40]);b.grid(alpha=.15)
  handles,leglabels=b.get_legend_handles_labels();fig.legend(handles,leglabels,loc='center',bbox_to_anchor=(.5,.477),ncol=3,fontsize=16,frameon=False)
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
  cbax=fig.add_axes([.927,.205,.013,.125]);cb=fig.colorbar(im,cax=cbax);cb.set_label('细碎起伏占比',fontsize=15);cb.ax.tick_params(labelsize=13)
  for y,s in zip([.127,.09,.053],footer):fig.text(.075,y,s,fontsize=15)
  savefig(fig,mat+'-main')
 for p,h in before.items():assert sha(Path(p))==h,p
 with (C/'redraw-check-v5.json').open('w') as f:json.dump(dict(no_inference=True,no_spectrum_transform=True,cpu_only=True,protected_hashes=before,unchanged=True,diagnostics=diagnostics),f,ensure_ascii=False,indent=2)
 for p in (C/'mpl-v5').glob('*.json'):
  if not p.stem.endswith('-v5'):p.replace(p.with_name(p.stem+'-v5.json'))
 print('Two main figures saved; preserved inputs unchanged.')
if __name__=='__main__':main()
