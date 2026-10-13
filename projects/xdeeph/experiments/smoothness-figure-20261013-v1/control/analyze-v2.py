import os
os.environ.update(CUDA_VISIBLE_DEVICES='',JAX_PLATFORMS='cpu',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='4',PYTHONDONTWRITEBYTECODE='1',MPLBACKEND='Agg')
from pathlib import Path
import json,csv,hashlib,shutil,time
import numpy as np
E=Path(__file__).resolve().parent.parent;C=E/'control';R=E.parents[1]
os.environ['MPLCONFIGDIR']=str(C/'mpl-v2')
import matplotlib.pyplot as plt
from matplotlib import font_manager,colors
font_manager.fontManager.addfont(R/'control/energy-validation-20261009-v1/fonts/NotoSansCJKsc-Regular.otf')
plt.rcParams.update({'font.family':'Noto Sans CJK SC','axes.unicode_minus':False,'font.size':9,'pdf.fonttype':42})
load=lambda p:json.loads(Path(p).read_text())
def save(p,v):
 with Path(p).open('x') as f:json.dump(v,f,ensure_ascii=False,indent=2,allow_nan=False)
def write(p,rows):
 with Path(p).open('x',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(8*2**20),b''):h.update(b)
 return h.hexdigest()
def rms(y):return np.sqrt(np.mean(y*y,axis=0))
def label(m):return ('Gaussian' if m['basis'][0]=='G' else 'Bessel')+' '+m['basis'][1:]+' 个基函数，'+('短训练' if m['stage']=='short' else '长训练')
def labels(d,n):
 names=[];seen={}
 for l in d['orbital_map'][str(d['element_Z'])]:
  seen[l]=seen.get(l,0)+1
  names.extend(f'{"spdf"[l]}{seen[l]}(m={mm})' for mm in range(-l,l+1))
 assert len(names)*2==n
 return [s+t for t in ['↑','↓'] for s in names]
def ename(idx,ls):
 i,j,c=idx;return ('实部' if c==0 else '虚部')+f' H[{ls[i]}, {ls[j]}]'
def transform(y):
 centered=y-y.mean(0);f=np.fft.rfft(centered,axis=0)/len(y);amp=2*np.abs(f[1:]);amp[-1]*=.5
 power=amp**2/2;power[-1]*=2 # Nyquist cosine has RMS=A, not A/sqrt(2)
 total=rms(centered)
 assert np.allclose(np.sum(power,axis=0),total**2,rtol=1e-9,atol=1e-16)
 return f,amp,power,total

def main():
 assert not (E/'spectrum-v2.csv').exists()
 # All pre-existing experiment files are frozen, including onsite inputs and v1 code/results.
 old={str(p):sha(p) for p in E.rglob('*') if p.is_file() and '-v2' not in str(p.relative_to(E))};old[str(R/'HANDOFF.md')]=sha(R/'HANDOFF.md')
 save(C/'preservation-start-v2.json',old)
 assert not (C/'energy-unit-v1.json').exists();shutil.copyfile(C/'energy-unit.json',C/'energy-unit-v1.json')
 unit=dict(native_unit='eV',native_to_meV=1000,validation_MAE_unit='μeV',native_to_microeV=1e6,confirmed=True,evidence=['CrI3 best MAE about 50–66 μeV and NiBr2 about32 μeV correspond to native training MAE5e-5 and3e-5 only with native eV.','NiBr2 bands288/289 gap1.301101959–1.552642844 native units in experiments/j-error-decomposition-20261012-v2/boundary-gap-summary.json corresponds to1.30–1.55eV, consistent with insulating material; meV interpretation is incorrect.'],old_record='energy-unit-v1.json copied verbatim; original energy-unit.json and all original onsite npz metadata left unchanged; corrected interpretation applied at read time')
 save(C/'energy-unit-v2.json',unit)
 models=load(C/'models.json');tasks=load(C/'tasks.json');defs=load(C/'scan-definition.json');pairs=load(C/'matched-models.json');curves={};stats=[];spectra={}
 header=['model','material','basis','stage','seed','row','column','component','harmonic_order','amplitude_meV','relative_amplitude_to_component_rms','component_variation_rms_meV','in_top_half']
 with (E/'spectrum-v2.csv').open('x',newline='') as output:
  writer=csv.writer(output);writer.writerow(header)
  for mi,m in enumerate(models):
   dd=[];mm=[]
   for ti,t in enumerate(tasks):
    if t['model_index']!=mi:continue
    assert load(E/'tasks'/f'{ti:04d}'/'completion.json')['done']
    for kind,index,val in t['points']:
     p=E/'tasks'/f'{ti:04d}'/(f'{defs[m["material"]]["structure_id"]}__{kind}-{index:03}.npz')
     with np.load(p,allow_pickle=False) as z:
      block=z['onsite'];assert block.dtype==np.complex128 and int(z['index'])==index
      (dd if kind=='direction' else mm).append((index,val,block.copy()))
   dd.sort();mm.sort();assert len(dd)==360 and len(mm)==121
   blocks=np.stack([r[2] for r in dd])*1000;y=np.stack([blocks.real,blocks.imag],axis=-1);f,amp,power,total=transform(y)
   flat=total.ravel();selected=np.argsort(flat,kind='stable')[::-1][:flat.size//2];selected=selected[flat[selected]>0];active=np.zeros(flat.size,bool);active[selected]=True;active=active.reshape(total.shape)
   rel=np.divide(amp,total[None],out=np.zeros_like(amp),where=total[None]>0)
   spec=amp[:,active];rspec=rel[:,active];median=np.median(spec,axis=1);q25,q75=np.quantile(spec,[.25,.75],axis=1);rmedian=np.median(rspec,axis=1)
   floor=float(np.median(spec[119:180]));floor25,floor75=map(float,np.quantile(spec[119:180],[.25,.75]))
   # A sustained crossing avoids labelling an accidentally tiny harmonic as spectral decay.
   tail=np.maximum.accumulate(rmedian[::-1])[::-1];hits=np.flatnonzero(tail<1e-6);threshold=int(hits[0]+1) if len(hits) else None
   first=np.flatnonzero(rmedian<1e-6);first=int(first[0]+1) if len(first) else None
   high=np.sqrt(np.sum(power[8:],axis=0));complex_high=np.sqrt(np.sum(high**2,axis=-1));complex_total=np.sqrt(np.sum(total**2,axis=-1));heat=np.divide(complex_high,complex_total,out=np.full_like(complex_high,np.nan),where=complex_total>0)
   row=dict(model=m['id'],material=m['material'],basis=m['basis'],stage=m['stage'],seed=m['seed'],validation_MAE_microeV=m['validation_mae']*1e6,noise_floor_meV=floor,noise_floor_microeV=floor*1000,noise_floor_q25_meV=floor25,noise_floor_q75_meV=floor75,lowest_sustained_below_1e_6=threshold,first_below_1e_6=first,high9_component_rms_median_microeV=float(np.median(high))*1000,high9_component_rms_p90_microeV=float(np.quantile(high,.9))*1000,active_components=int(active.sum()))
   for n in [5,10,20]:row[f'harmonic_{n}_median_meV']=float(median[n-1]);row[f'harmonic_{n}_relative_median']=float(rmedian[n-1])
   stats.append(row);spectra[m['id']]=dict(median=median,q25=q25,q75=q75,relative=rmedian,floor=floor,floor25=floor25,floor75=floor75)
   ym=np.stack([x[2] for x in mm])*1000;ym=np.stack([ym.real,ym.imag],axis=-1);mag=np.array([x[1] for x in mm]);d=defs[m['material']];inside=(mag>=d['training_min_muB'])&(mag<=d['training_max_muB'])
   if m['id'] in pairs[m['material']]['short']+pairs[m['material']]['long']:curves[m['id']]=dict(y=y,total=total,heat=heat,ym=ym,mag=mag,inside=inside,f=f)
   batch=[]
   for i,j,c in np.ndindex(total.shape):
    for n in range(1,181):batch.append([m['id'],m['material'],m['basis'],m['stage'],m['seed'],i,j,['real','imaginary'][c],n,float(amp[n-1,i,j,c]),float(rel[n-1,i,j,c]) if total[i,j,c]>0 else '',float(total[i,j,c]),int(active[i,j,c])])
    if len(batch)>10000:writer.writerows(batch);batch=[]
   if batch:writer.writerows(batch)
   print('ANALYZED',mi+1,'/52',m['id'],flush=True)
 write(E/'model-spectrum-summary-v2.csv',stats)
 bs=[]
 keys=['validation_MAE_microeV','lowest_sustained_below_1e_6','noise_floor_meV']+[f'harmonic_{n}_{s}' for n in [5,10,20] for s in ['median_meV','relative_median']]
 for mat in defs:
  for stage in ['short','long']:
   for basis in ['G96','G128','G160','B12','B16','B20']:
    group=[r for r in stats if r['material']==mat and r['stage']==stage and r['basis']==basis];row=dict(material=mat,basis=basis,stage=stage,seeds=','.join(str(r['seed']) for r in group))
    for key in keys:
     vals=[r[key] for r in group if r[key] is not None]
     for stat,fn in [('mean',np.mean),('min',np.min),('max',np.max)]:row[key+'_'+stat]=float(fn(vals)) if vals else None
     if key=='lowest_sustained_below_1e_6':row['threshold_not_reached_seeds']=sum(r[key] is None for r in group)
    bs.append(row)
 write(E/'basis-table-v2.csv',bs)
 ratios=[]
 for mat in defs:
  for n in [5,10,20]:
   for mode in ['median_meV','relative_median']:
    key=f'harmonic_{n}_{mode}_mean'
    for basis in ['G96','G128','G160','B12','B16','B20']:
     g=[next(r for r in bs if r['material']==mat and r['basis']==basis and r['stage']==stage)[key] for stage in ['short','long']];ratios.append(dict(material=mat,order=n,metric=mode,comparison='long/short',group=basis,ratio=g[1]/g[0]))
    for stage in ['short','long']:
     g=[np.mean([r[key] for r in bs if r['material']==mat and r['stage']==stage and r['basis'].startswith(fam)]) for fam in ['G','B']];ratios.append(dict(material=mat,order=n,metric=mode,comparison='Gaussian/Bessel',group=stage,ratio=g[0]/g[1]))
 write(E/'spectrum-ratios-v2.csv',ratios)
 selections={};comparison=[]
 for mat in defs:
  selections[mat]=figure(mat,models,curves,spectra,defs[mat],pairs[mat]);table(mat,[r for r in bs if r['material']==mat])
  ids=pairs[mat]['short']+pairs[mat]['long']
  for name,aa,bb in [('Gaussian long/short',ids[2],ids[0]),('Bessel long/short',ids[3],ids[1]),('short Gaussian/Bessel',ids[0],ids[1]),('long Gaussian/Bessel',ids[2],ids[3])]:
   a,b=spectra[aa],spectra[bb];ratio=a['median']/np.maximum(b['median'],np.finfo(float).tiny);valid=(a['median']>10*a['floor'])&(b['median']>10*b['floor']);sep=valid&((ratio>=2)|(ratio<=.5));starts=[n for n in range(1,59) if sep[n-1:n+2].all()];first=starts[0] if starts else None
   comparison.append(dict(material=mat,comparison=name,numerator=aa,denominator=bb,first_3_consecutive_factor2_above10floor=first,ratio_at_first=float(ratio[first-1]) if first else None,ratios_at_5_10_20={str(n):float(ratio[n-1]) for n in [5,10,20]}))
 save(C/'spectrum-comparison-v2.json',comparison)
 notes(stats,selections,comparison,defs)
 end={p:sha(Path(p)) for p in old};assert old==end,'v1 source modified'
 save(E/'preservation-check-v2.json',dict(start=old,end=end,unchanged=True,files=len(old),no_inference=True,no_jobs_modified=True))
 save(E/'completion-v2.json',dict(done=True,models=52,spectrum_rows=52*28*28*2*180,native_unit='eV',native_to_meV=1000,v1_unchanged=True))
 print('COMPLETE',flush=True)

def figure(mat,models,curves,spectra,d,pairs):
 ids=pairs['short']+pairs['long'];mods=[next(m for m in models if m['id']==i) for i in ids];cv=[curves[i] for i in ids];ls=labels(d,cv[0]['y'].shape[1]);prior=load(C/f'{mat}-figure-selection.json')['components'][0];xidx=(prior['row'],prior['column'],0 if prior['component']=='real' else 1)
 avg=np.mean([c['y']-c['y'].mean(0) for c in cv],axis=0);reference=avg[(slice(None),)+xidx];norm=rms(avg);corr=np.divide(np.mean(avg*reference[:,None,None,None],axis=0),norm*rms(reference),out=np.full_like(norm,np.nan),where=norm>0)
 eligible=np.isfinite(corr)&(np.abs(corr)<.3);yidx=tuple(np.unravel_index(np.argmax(np.where(eligible,np.mean([c['total'] for c in cv],axis=0),-np.inf)),norm.shape)) if eligible.any() else None
 selection=dict(first=dict(row=xidx[0],column=xidx[1],component=['real','imaginary'][xidx[2]],label=ename(xidx,ls)),second=dict(row=int(yidx[0]),column=int(yidx[1]),component=['real','imaginary'][yidx[2]],label=ename(yidx,ls)) if yidx else None,correlation=float(corr[yidx]) if yidx else None,fallback=yidx is None,rule='first unchanged from v1; second highest four-model mean RMS among abs(correlation of mean centered trajectories)<0.3',models=ids)
 save(C/f'{mat}-figure-selection-v2.json',selection)
 fig=plt.figure(figsize=(17,12),layout='constrained');gs=fig.add_gridspec(3,4,height_ratios=[1.15,1.25,1]);a=fig.add_subplot(gs[0,:2]);b=fig.add_subplot(gs[0,2:]);hm=[fig.add_subplot(gs[1,i]) for i in range(4)];dax=fig.add_subplot(gs[2,:3]);inset=fig.add_subplot(gs[2,3]);palette=['#0072B2','#D55E00','#0072B2','#D55E00'];theta=2*np.pi*np.arange(360)/360
 # Retain v1 magnitude component selection exactly.
 mamp=np.mean([rms(c['ym'][c['inside']]-c['ym'][c['inside']].mean(0)) for c in cv],axis=0);midx=np.unravel_index(np.argmax(mamp),mamp.shape)
 allfloor=[]
 for m,c,col in zip(mods,cv,palette):
  sty='-' if m['stage']=='short' else '--';key=(slice(None),)+xidx;x=c['y'][key]-c['y'][key].mean()
  if yidx:y=c['y'][(slice(None),)+yidx]-c['y'][(slice(None),)+yidx].mean()
  else:
   ff=c['f'][(1,)+xidx];x=2*ff.real*np.cos(theta);y=-2*ff.imag*np.sin(theta)
  a.plot(np.r_[x,x[0]],np.r_[y,y[0]],sty,color=col,label=label(m));a.scatter(x[0],y[0],s=22,color=col);a.annotate('',xy=(x[12],y[12]),xytext=(x[0],y[0]),arrowprops=dict(arrowstyle='->',color=col,lw=1.5))
  s=spectra[m['id']];n=np.arange(1,61);b.semilogy(n,s['median'][:60],sty,color=col,label=label(m));b.fill_between(n,s['q25'][:60],s['q75'][:60],color=col,alpha=.13);b.axhline(m['validation_mae']*1000,ls=':',color=col,alpha=.75,lw=1);allfloor.extend([s['floor25'],s['floor75']])
  k=(slice(None),)+midx;dax.plot(c['mag'],c['ym'][k],sty,color=col,label=label(m));lo,hi=d['training_min_muB'],d['training_max_muB'];scaled=(c['mag']-(hi+lo)/2)/((hi-lo)/2);X=np.vander(scaled,5,increasing=True);vals=c['ym'][k];coef=np.linalg.lstsq(X[c['inside']],vals[c['inside']],rcond=None)[0];res=vals-X@coef;inset.plot(c['mag'][c['inside']],res[c['inside']],sty,color=col)
 b.axhspan(max(min(allfloor),1e-20),max(allfloor),color='gray',alpha=.22,label='120–180 阶：各模型噪声底四分位带的包络')
 a.set(xlabel=ename(xidx,ls)+' − 角度均值（meV）' if yidx else '第一元素一阶余弦贡献（meV）',ylabel=ename(yidx,ls)+' − 角度均值（meV）' if yidx else '第一元素一阶正弦贡献（meV）',title=f'(a) 磁矩转一圈；平均轨迹相关系数 {selection["correlation"]:.3g}' if yidx else '(a) 第一元素一阶谐波正交贡献');a.set_aspect('equal',adjustable='box');a.legend(fontsize=7);a.grid(alpha=.2)
 b.set(xlabel='磁矩转一圈的谐波阶数 n',ylabel='逐分量谐波幅度（meV；对数坐标）',xlim=(1,60),title='(b) 变化最大的前一半分量：中位数与25%–75%带\n同色水平点线：验证 MAE（换算为 meV）');b.legend(fontsize=7,ncol=2);b.grid(alpha=.15)
 heats=[c['heat'] for c in cv];positive=np.concatenate([h[np.isfinite(h)&(h>0)] for h in heats]);vmin=max(float(positive.min()),1e-16);vmax=max(float(positive.max()),vmin*1.01);normal=colors.LogNorm(vmin=vmin,vmax=vmax)
 for ax,h,m in zip(hm,heats,mods):
  im=ax.imshow(np.ma.masked_invalid(np.ma.masked_less_equal(h,0)),norm=normal,cmap='magma');ax.set_title('(c) '+label(m)+f'\n验证 MAE {m["validation_mae"]*1e6:.2f} μeV',fontsize=8);ax.set_xticks(range(len(ls)),ls,rotation=90,fontsize=4.5);ax.set_yticks(range(len(ls)),ls,fontsize=4.5);ax.set_xlabel('列轨道及自旋');ax.set_ylabel('行轨道及自旋')
 fig.colorbar(im,ax=hm,label='第9阶及以上均方根 / 总变化均方根（无量纲；对数色标）',shrink=.7)
 dax.axvspan(d['training_min_muB'],d['training_max_muB'],alpha=.14,color='#56B4E9',label='训练集磁矩范围');dax.set(xlabel='目标原子磁矩大小（μB），方向固定',ylabel=ename(midx,ls)+'（meV）',title='(d) 大小扫描：训练范围外仅是外推，无 DFT 对照');dax.legend(fontsize=7);dax.grid(alpha=.2);inset.set(xlabel='磁矩大小（μB）',ylabel='四次拟合残差（meV）',title='训练范围内（沿用 v1）');inset.ticklabel_format(axis='y',style='sci',scilimits=(0,0))
 fig.suptitle(f'{mat}：目标原子 onsite 块的磁矩响应与频谱 | 结构 {d["structure_id"]}，原子 {d["target_atom_0based"]}（从0编号）\n实线：短训练；虚线：长训练；圈上圆点为0°，箭头为旋转方向；原生 eV → meV',fontsize=12)
 fig.savefig(E/f'{mat}-main-v2.png',dpi=300);fig.savefig(E/f'{mat}-main-v2.pdf');plt.close(fig)
 return selection

def table(mat,rs):
 heads=['模型／种子','验证 MAE\nμeV']+[f'第{n}阶幅度\nmeV / 相对' for n in [5,10,20]]+['持续低于1e−6\n最低阶数']
 cells=[]
 def fmt(r,k):return f'{r[k+"_mean"]:.3g} [{r[k+"_min"]:.3g}, {r[k+"_max"]:.3g}]' if r[k+'_mean'] is not None else '未达到'
 for r in rs:cells.append([label(r)+'\n'+r['seeds'],fmt(r,'validation_MAE_microeV')]+[fmt(r,f'harmonic_{n}_median_meV')+'\n'+fmt(r,f'harmonic_{n}_relative_median') for n in [5,10,20]]+[fmt(r,'lowest_sustained_below_1e_6')])
 fig,ax=plt.subplots(figsize=(18,9));ax.axis('off');t=ax.table(cellText=cells,colLabels=heads,loc='center',cellLoc='center',colWidths=[.20,.14,.18,.18,.18,.12]);t.auto_set_font_size(False);t.set_fontsize(8);t.scale(1,3);ax.set_title(mat+'：先逐种子汇总前一半变化分量，再取种子平均 [最小, 最大]\n相对幅度 = 单分量谐波幅度 / 该分量总变化均方根；阈值要求该阶至180阶全部低于1e−6',pad=20);fig.savefig(E/f'{mat}-table-v2.png',dpi=300,bbox_inches='tight');fig.savefig(E/f'{mat}-table-v2.pdf',bbox_inches='tight');plt.close(fig)

def notes(stats,selections,comparison,defs):
 text=['磁矩稍微转动时，模型给出的哈密顿量应当平稳变化；预测精度高不自动保证响应光滑。这次沿一个完整大圆每度采样，用频谱区分主要响应和细小的高阶变化，不再把某个傅里叶截断阶数之后的一切都叫随机毛刺。原生单位已从 v1 错误的 meV 改正为 eV：哈密顿量和谐波幅度统一换成 meV，验证 MAE 用 μeV；原始 onsite 小块及 v1 文件都保持原样。','图(a)横轴沿用v1最大变化分量，纵轴从与横轴平均轨迹绝对相关系数小于0.3的分量里选变化幅度最大者，四模型共同选取，减去各自均值并用等比例坐标。图(b)对每个矩阵元实部和虚部分别做360点离散傅里叶变换：1至179阶幅度=2|傅里叶系数|/360，180阶幅度=|系数|/360；取每模型总变化均方根排前一半的分量，画幅度中位数及25%–75%带。水平点线为各模型验证MAE换成meV的参照。120–180阶幅度的合并中位数作为经验数值噪声底；灰带为各模型该频段四分位带的包络，它只是高频代理，未通过独立重复推理校准。图(c)每格用该复数元素9至180阶功率之和开根，除以该元素全部非零阶总变化均方根；实部虚部功率相加，含180阶的正确Nyquist权重，零变化格留空；没有跨矩阵元取范数。表中相对幅度按每个实/虚分量自己的变化均方根归一后取中位数；“最低阶数”要求从该阶直到180阶都低于1e−6，避免偶然接近零的一阶导致误判，同时CSV保留第一次穿越。图(d)保持v1大小扫描与元素选择，仅纠正单位；训练磁矩大小几乎不变（CrI3约3.30–3.60 μB，NiBr2约1.379–1.388 μB）。训练范围外是模型外推，没有DFT数据对照，不能当作光滑性结论，只说明模型没有学过大小变化。','能看出什么：高阶幅度相对MAE很小，但高阶谐波可以是光滑函数的真实组成，不能直接等同于随机噪声。下面给出具体幅度和配对比值；只在高于各自经验噪声底10倍、连续3阶出现至少2倍差异时，描述为“开始分开”，这是报告规则，不是统计显著性检验。']
 text.append('这张图只看被转动原子自己的 onsite 块。之前的分析发现，长训练多出来的粗糙相对于响应主要在远处的跃迁矩阵元，这张图没有覆盖那部分，因此不能据此否定或替代全哈密顿量的结论。')
 for mat,sel in selections.items():
  text.append(f'{mat} (a)：'+json.dumps(sel,ensure_ascii=False))
  for r in stats:
   if r['model'] in sel['models']:text.append(f'{r["model"]}：MAE {r["validation_MAE_microeV"]:.6g} μeV；9阶及以上逐分量RMS中位数 {r["high9_component_rms_median_microeV"]:.6g} μeV、90%分位 {r["high9_component_rms_p90_microeV"]:.6g} μeV；经验数值底 {r["noise_floor_microeV"]:.6g} μeV；相对幅度持续低于1e−6的最低阶 {r["lowest_sustained_below_1e_6"]}。')
 for r in comparison:text.append(json.dumps(r,ensure_ascii=False))
 (E/'figure-notes-v2.md').write_text('\n\n'.join(text)+'\n')
if __name__=='__main__':main()
