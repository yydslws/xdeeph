import os
os.environ.update(MPLBACKEND='Agg',PYTHONDONTWRITEBYTECODE='1',OPENBLAS_NUM_THREADS='1')
import sys,json,csv
from pathlib import Path
os.environ['MPLCONFIGDIR']=str(Path(__file__).resolve().parent/'mpl')
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import font_manager,colors
E=Path(__file__).resolve().parent.parent;C=E/'control';R=E.parents[1]
sys.path.insert(0,str(C));import workflow as w
font_manager.fontManager.addfont(R/'control/energy-validation-20261009-v1/fonts/NotoSansCJKsc-Regular.otf')
plt.rcParams.update({'font.family':'Noto Sans CJK SC','axes.unicode_minus':False,'font.size':9,'pdf.fonttype':42})
load=w.load;save=w.save;write=w.write

def components(block):return np.stack([block.real,block.imag],axis=-1)
def periodic(y,k):
 f=np.fft.rfft(y,axis=0);f[k+1:]=0;return np.fft.irfft(f,n=len(y),axis=0)
def rms(x):return np.sqrt(np.mean(x*x,axis=0))
def relative(res,amp):
 # Select exactly the highest varying half, exclude exact zero amplitudes. No epsilon denominator.
 idx=np.argsort(amp.ravel(),kind='stable')[::-1][:amp.size//2];a=amp.ravel()[idx];r=res.ravel()[idx];keep=a>0
 return float(np.median(r[keep]/a[keep])) if keep.any() else None

def analyze():
 unit=load(C/'energy-unit.json');assert unit['confirmed'];factor=unit['native_to_meV']
 models=load(C/'models.json');tasks=load(C/'tasks.json');defs=load(C/'scan-definition.json');matched=load(C/'matched-models.json')
 stats=[];sensitivity=[];elementrows=[];curves={};summaries=[]
 for mi,m in enumerate(models):
  dd=[];mm=[]
  for ti,t in enumerate(tasks):
   if t['model_index']!=mi:continue
   done=load(E/'tasks'/f'{ti:04d}'/'completion.json');assert done['done'] and done['model']==m['id']
   for kind,idx,val in t['points']:
    sid=f'{defs[m["material"]]["structure_id"]}__{kind}-{idx:03}'
    with np.load(E/'tasks'/f'{ti:04d}'/(sid+'.npz')) as z:
     assert str(z['kind'])==kind and int(z['index'])==idx and float(z['value'])==val;block=z['onsite'];assert block.dtype==np.complex128
    (dd if kind=='direction' else mm).append((idx,val,block))
  dd.sort();mm.sort();assert [x[0] for x in dd]==list(range(360)) and [x[0] for x in mm]==list(range(121))
  y=components(np.stack([x[2] for x in dd]))*factor;ym=components(np.stack([x[2] for x in mm]))*factor;mag=np.array([x[1] for x in mm]);d=defs[m['material']];inside=(mag>=d['training_min_muB'])&(mag<=d['training_max_muB']);assert inside.sum()>=5
  # Scale magnitude into [-1,1] before the quartic fit for numerical conditioning.
  t=(mag-(d['training_max_muB']+d['training_min_muB'])/2)/((d['training_max_muB']-d['training_min_muB'])/2);design=np.vander(t,5,increasing=True);coef=np.linalg.lstsq(design[inside],ym[inside].reshape(inside.sum(),-1),rcond=None)[0];smooth_m=(design@coef).reshape(ym.shape);rm=ym-smooth_m
  amp=rms(y-y.mean(0));am=rms(ym[inside]-ym[inside].mean(0));mr=rms(rm[inside]);outside=~inside;mr_out=rms(rm[outside]);mamp_out=rms(ym[outside]-ym[outside].mean(0))
  for k in [4,8,12,16]:
   smooth=periodic(y,k);res=rms(y-smooth)
   row=dict(model=m['id'],material=m['material'],basis=m['basis'],stage=m['stage'],seed=m['seed'],validation_mae_meV=m['validation_mae']*factor,K=k,direction_median_meV=float(np.median(res)),direction_p90_meV=float(np.quantile(res,.9)),direction_relative_median=relative(res,amp),magnitude_inside_median_meV=float(np.median(mr)),magnitude_inside_p90_meV=float(np.quantile(mr,.9)),magnitude_inside_relative_median=relative(mr,am),magnitude_outside_median_meV=float(np.median(mr_out)),magnitude_outside_p90_meV=float(np.quantile(mr_out,.9)),inside_points=int(inside.sum()),outside_points=int(outside.sum()))
   sensitivity.append(row)
   if k==8:stats.append(row);res8=res;sm8=smooth
   for i,j,c in np.ndindex(res.shape):elementrows.append(dict(model=m['id'],material=m['material'],basis=m['basis'],stage=m['stage'],seed=m['seed'],row=i,column=j,component='real' if c==0 else 'imaginary',K=k,direction_residual_rms_meV=float(res[i,j,c]),direction_variation_rms_meV=float(amp[i,j,c]),magnitude_inside_residual_rms_meV=float(mr[i,j,c]),magnitude_inside_variation_rms_meV=float(am[i,j,c]),magnitude_outside_residual_rms_meV=float(mr_out[i,j,c]),magnitude_outside_variation_rms_meV=float(mamp_out[i,j,c])))
  curves[m['id']]=dict(y=y,smooth=sm8,residual=y-sm8,amp=amp,res=res8,ym=ym,mag=mag,rm=rm,inside=inside)
 write(E/'matrix-element-smoothness.csv',elementrows);write(E/'model-smoothness.csv',stats);write(E/'K-sensitivity.csv',sensitivity)
 for mat in defs:
  matstats=[s for s in stats if s['material']==mat]
  for stage in ['short','long']:
   for basis in ['G96','G128','G160','B12','B16','B20']:
    group=[s for s in matstats if s['stage']==stage and s['basis']==basis];row=dict(material=mat,basis=basis,stage=stage,seeds=','.join(str(s['seed']) for s in group),seed_count=len(group))
    for key in ['validation_mae_meV','direction_median_meV','direction_p90_meV','direction_relative_median','magnitude_inside_median_meV','magnitude_inside_p90_meV','magnitude_outside_median_meV']:
     vals=[s[key] for s in group];row[key+'_mean']=float(np.mean(vals));row[key+'_min']=float(min(vals));row[key+'_max']=float(max(vals))
    summaries.append(row)
 write(E/'basis-table.csv',summaries)
 relation=[]
 for mat in defs:
  for k in [4,8,12,16]:
   group=[s for s in sensitivity if s['material']==mat and s['K']==k]
   for metric in ['direction_median_meV','direction_p90_meV','direction_relative_median']:
    g=lambda stage,fam:[float(np.mean([s[metric] for s in group if s['stage']==stage and s['basis']==basis])) for basis in sorted(set(s['basis'] for s in group if s['stage']==stage and s['basis'].startswith(fam)))]
    short=np.mean(g('short','G')+g('short','B'));long=np.mean(g('long','G')+g('long','B'))
    relation.append(dict(material=mat,K=k,metric=metric,long_over_short=float(long/short) if short else None,short_gaussian_over_bessel=float(np.mean(g('short','G'))/np.mean(g('short','B'))) if np.mean(g('short','B')) else None,long_gaussian_over_bessel=float(np.mean(g('long','G'))/np.mean(g('long','B'))) if np.mean(g('long','B')) else None))
 write(E/'K-conclusion-sensitivity.csv',relation)
 for mat in defs:figure(mat,matched[mat],models,curves,defs[mat]);table(mat,[s for s in summaries if s['material']==mat])
 notes(models,defs,matched,relation,summaries,unit)
 p=load(E/'preservation-check.json');p['end']={f:w.st.sha(f) for f in p['start']};p['unchanged']=p['start']==p['end'];save(E/'preservation-check.json',p);assert p['unchanged']
 save(E/'completion.json',dict(done=True,models=len(models),inference_points=52*481,units=unit,protected_sources_unchanged=True))

def label(m):return ('Gaussian' if m['basis'][0]=='G' else 'Bessel')+' '+m['basis'][1:]+' 个基函数，'+('短训练' if m['stage']=='short' else '长训练')
def orbital_labels(d,n):
 ls=d['orbital_map'][str(d['element_Z'])];names=[];seen={}
 # DeepH/OpenMX real spherical orbital order is l, radial zeta, m=-l..l; preserve explicit m labels rather than invent p_x/d_xy ordering.
 for l in ls:
  seen[l]=seen.get(l,0)+1
  for m in range(-l,l+1):names.append(f'{"spdf"[l]}{seen[l]}(m={m})')
 assert 2*len(names)==n
 return [name+spin for spin in ['↑','↓'] for name in names]
def element_name(idx,labels):i,j,c=idx;return ('实部' if c==0 else '虚部')+f' H[{labels[i]}, {labels[j]}]'
def select(cvs,count=2):
 amps=np.mean([cv['amp'] for cv in cvs],axis=0);cand=sorted(np.ndindex(amps.shape),key=lambda i:amps[i],reverse=True);chosen=[];used=set()
 for i in cand:
  pair=tuple(sorted(i[:2]))
  if pair not in used:chosen.append(i);used.add(pair)
  if len(chosen)==count:break
 return chosen

def figure(mat,pair,models,curves,d):
 mids=pair['short']+pair['long'];mods=[next(m for m in models if m['id']==mid) for mid in mids];cv=[curves[mid] for mid in mids];n=cv[0]['y'].shape[1];labs=orbital_labels(d,n);idx=select(cv);xidx,yidx=idx
 save(C/f'{mat}-figure-selection.json',dict(models=[dict(id=m['id'],MAE_native=m['validation_mae']) for m in mods],components=[dict(row=i,column=j,component=['real','imaginary'][c],label=element_name((i,j,c),labs)) for i,j,c in idx],rule='four MAE-matched models pooled mean component RMS; select largest two distinct matrix positions; Hermitian-conjugate duplicate positions excluded',trajectory_centering='each model each component subtracts its own angular mean'))
 fig=plt.figure(figsize=(16,12),layout='constrained');gs=fig.add_gridspec(3,4,height_ratios=[1.1,1.25,1.1]);a=fig.add_subplot(gs[0,:2]);b=fig.add_subplot(gs[0,2:]);hm=[fig.add_subplot(gs[1,i]) for i in range(4)];axm=fig.add_subplot(gs[2,:3]);inset=fig.add_subplot(gs[2,3]);palette=['#0072B2','#D55E00','#0072B2','#D55E00'];resrange=0;trajrange=0;theta=np.arange(360)
 midx=select([dict(amp=rms(c['ym'][c['inside']]-c['ym'][c['inside']].mean(0))) for c in cv],1)[0]
 for pos,(m,c,col) in enumerate(zip(mods,cv,palette)):
  style='-' if m['stage']=='short' else '--';key=(slice(None),)+xidx;key2=(slice(None),)+yidx;x=c['y'][key]-c['y'][key].mean();y=c['y'][key2]-c['y'][key2].mean();a.plot(np.r_[x,x[0]],np.r_[y,y[0]],style,color=col,label=label(m));a.scatter(x[0],y[0],color=col,s=28,marker='o');a.annotate('',xy=(x[10],y[10]),xytext=(x[0],y[0]),arrowprops=dict(arrowstyle='->',color=col))
  for j,k in enumerate([key,key2]):
   r=c['residual'][k];b.plot(theta,r,style,color=col,alpha=1 if j==0 else .45,label=label(m)+'，'+('横轴元素' if j==0 else '纵轴元素'));resrange=max(resrange,float(np.ptp(r)))
  trajrange=max(trajrange,float(np.ptp(x)),float(np.ptp(y)));k=(slice(None),)+midx;axm.plot(c['mag'],c['ym'][k],style,color=col,label=label(m));inset.plot(c['mag'][c['inside']],c['rm'][k][c['inside']],style,color=col)
 a.set(xlabel=element_name(xidx,labs)+' − 角度平均值（meV）',ylabel=element_name(yidx,labs)+' − 角度平均值（meV）',title='(a) 一个磁矩转一圈：多矩阵元轨迹');a.legend(fontsize=8);a.grid(alpha=.2)
 b.set(xlabel='磁矩沿大圆转动的角度（度）',ylabel='减去 8 阶周期傅里叶曲线后的残差（meV）',title=f'(b) 毛刺：按数据峰峰值相对 (a) 放大 {trajrange/resrange:.1f} 倍' if resrange else '(b) 残差为零');b.legend(fontsize=6,ncol=2);b.grid(alpha=.2)
 # Heatmap colour combines independent real/imaginary residual RMS within ONE element, never across the block.
 heat=[np.sqrt(np.sum(c['res']**2,axis=-1)) for c in cv];positive=np.concatenate([h[h>0] for h in heat]);norm=colors.LogNorm(vmin=float(positive.min()),vmax=float(positive.max()))
 for ax,h,m in zip(hm,heat,mods):
  im=ax.imshow(np.ma.masked_less_equal(h,0),norm=norm,cmap='magma');ax.set_title('(c) '+label(m)+f'\n验证 MAE {m["validation_mae"]*load(C/"energy-unit.json")["native_to_meV"]:.4g} meV',fontsize=8);ax.set_xticks(range(n),labs,rotation=90,fontsize=4.5);ax.set_yticks(range(n),labs,fontsize=4.5);ax.set_xlabel('列轨道及自旋');ax.set_ylabel('行轨道及自旋')
 fig.colorbar(im,ax=hm,label='单个复数矩阵元的残差均方根（meV；对数色标）',shrink=.65)
 axm.axvspan(d['training_min_muB'],d['training_max_muB'],color='#56B4E9',alpha=.13,label='训练集实际磁矩范围');axm.set(xlabel='目标原子磁矩大小（μB），方向固定',ylabel=element_name(midx,labs)+'（meV）',title='(d) 磁矩大小响应；浅色区是训练范围');axm.legend(fontsize=8);axm.grid(alpha=.2)
 inset.set(xlabel='磁矩大小（μB）',ylabel='四次拟合残差（meV）',title='训练范围内残差');inset.tick_params(labelsize=7)
 fig.suptitle(f'{mat}：哈密顿量随磁矩的光滑性 | 结构 {d["structure_id"]}，磁性原子 {d["target_atom_0based"]}（从 0 编号）\n实线短训练、虚线长训练；逐元素统计，主图元素按四模型共同变化幅度选择；0° 起点圆点、箭头标转向',fontsize=12)
 fig.savefig(E/f'{mat}-main.png',dpi=300);fig.savefig(E/f'{mat}-main.pdf');plt.close(fig)

def table(mat,rr):
 keys=['validation_mae_meV','direction_median_meV','direction_p90_meV','direction_relative_median','magnitude_inside_median_meV','magnitude_outside_median_meV'];heads=['模型及训练','验证 MAE\n(meV)','方向毛刺中位数\n(meV)','方向毛刺90%分位\n(meV)','相对毛刺\n(无量纲)','大小毛刺范围内\n(meV)','大小拟合残差范围外\n(meV)'];cells=[]
 for r in rr:
  cells.append([label(r)+'\n种子 '+r['seeds']]+[f'{r[k+"_mean"]:.4g}\n[{r[k+"_min"]:.4g}, {r[k+"_max"]:.4g}]' for k in keys])
 fig,ax=plt.subplots(figsize=(16,10));ax.axis('off');t=ax.table(cellText=cells,colLabels=heads,loc='center',cellLoc='center',colWidths=[.24]+[.125]*6);t.auto_set_font_size(False);t.set_fontsize(9);t.scale(1,3.3);ax.set_title(mat+'：每个种子先逐元素统计，再报告种子平均 [最小值, 最大值]\n方向 K=8；相对毛刺只用变化幅度最大的前一半实/虚分量；训练范围外是四次曲线的外推偏离',pad=25);fig.savefig(E/f'{mat}-table.png',dpi=300,bbox_inches='tight');fig.savefig(E/f'{mat}-table.pdf',bbox_inches='tight');plt.close(fig)

def notes(models,defs,matched,relation,summary,unit):
 lines=['磁矩稍微变化时，模型给出的哈密顿量也应当有连续、可解释的变化。验证误差告诉我们预测离标签多远，但不保证磁矩变化时曲线没有毛刺。这次用正式模型，比较相近验证误差的 Gaussian 和 Bessel，同时看方向与大小。每种材料只取一个结构、一个原子，结果是这一条路径的描述，不能推广到所有结构。','', '图 (a) 用两个变化最大的不同矩阵元的实部或虚部作横纵轴，每个模型减去各自角度平均值，避免常量偏移遮住轨迹。四个主图模型共同决定选取的元素；不重复选择厄米共轭的位置。圆点是起点，箭头是正向旋转。图 (b) 从相同元素中减去 8 阶傅里叶周期曲线，纵轴保留残差的实际 meV；放大倍数是 (a) 最大元素峰峰值除以残差最大峰峰值。图 (c) 每格只表示一个复数矩阵元，颜色等于 sqrt(实部残差均方根²+虚部残差均方根²)，所有格共用对数色标，零值空白。表格先对每个实部、虚部分别拟合，算残差平方平均再开根，取所有分量的中位数和90%分位；没有先对整个块取范数。相对毛刺是残差均方根除以该分量的变化均方根，只在变化最大的一半分量上算，其中精确零幅度跳过。图 (d) 方向固定，只改变磁矩大小，浅底标出训练范围；训练范围内用四次多项式拟合，残差单独展示，范围外只报告相同曲线的外推偏离。范围外偏离也可能来自平滑非多项式响应，不能直接说是噪声。大小共121点，范围内81点、两侧各20点，解决 Ni 训练范围太窄无法拟合的问题。轨道名按已有轨道表标记角动量、径向序号与 m；自旋顺序与原生输出一致。','', '结果：']
 for mat in defs:
  d=defs[mat];lines.append(f'{mat}：结构 {d["structure_id"]}，原子 {d["target_atom_0based"]}；训练范围 {d["training_min_muB"]:.8g}–{d["training_max_muB"]:.8g} μB，扫描 {d["scan_min_muB"]:.8g}–{d["scan_max_muB"]:.8g} μB。旋转平面由原始方向与晶格 a 轴的垂直分量张成，其他原子磁矩不变。')
  for stage in ['short','long']:
   ids=matched[mat][stage];mm=[next(m for m in models if m['id']==i) for i in ids];lines.append('主图精度配对：'+ '；'.join(label(m)+f' MAE={m["validation_mae"]*unit["native_to_meV"]:.6g} meV' for m in mm))
  for metric in ['direction_median_meV','direction_p90_meV','direction_relative_median']:
   rr=[r for r in relation if r['material']==mat and r['metric']==metric];r=next(r for r in rr if r['K']==8);lines.append(f'{metric}：K=8 的 long/short={r["long_over_short"]:.4g}，short Gaussian/Bessel={r["short_gaussian_over_bessel"]:.4g}，long Gaussian/Bessel={r["long_gaussian_over_bessel"]:.4g}。K=4/8/12/16 分别为 '+str([{k:v for k,v in row.items() if k not in ['material','metric']} for row in rr]))
 for mat in defs:
  rr=[r for r in relation if r['material']==mat and r['metric']=='direction_p90_meV'];r=next(r for r in rr if r['K']==8)
  lines.append(f'与旧结论逐项比较（按方向毛刺90%分位、先种子平均再basis等权）：{mat} long/short={r["long_over_short"]:.4g}，与旧约2倍数值见此直接比较；short Gaussian/Bessel={r["short_gaussian_over_bessel"]:.4g}，'+('支持旧Gaussian更光滑的方向。' if r['short_gaussian_over_bessel']<1 else '不支持旧short中Gaussian更光滑的方向。')+f' long Gaussian/Bessel={r["long_gaussian_over_bessel"]:.4g}；是否没有差别无法由单结构确立。')
  for field in ['long_over_short','short_gaussian_over_bessel','long_gaussian_over_bessel']:
   vals=[x[field] for x in rr];lines.append(f'{mat} {field} 的 K 敏感性：'+('跨越1，比较方向随K改变。' if min(vals)<1<max(vals) else '没有跨越1；仍应检查具体倍数变化。'))
  best={}
  for stage in ['short','long']:
   for k in [4,8,12,16]:
    samples=[x for x in w.rows(E/'K-sensitivity.csv') if x['material']==mat and x['stage']==stage and int(x['K'])==k]
    means={basis:np.mean([float(x['direction_p90_meV']) for x in samples if x['basis']==basis]) for basis in set(x['basis'] for x in samples)};best[f'{stage}-K{k}']=min(means,key=means.get)
  lines.append(f'{mat} 各训练长度与K下毛刺90%分位最低的basis：{best}。'+('本路径所有设置相同，但不能据此建立普遍最光滑basis。' if len(set(best.values()))==1 else '最优basis不稳定，与旧结论方向一致。'))
 lines+=['','与旧结论的关系：旧结果是5/10/20度的局部三次拟合、块范数和多结构聚合，本次是1度完整大圆、逐元素周期残差与单结构，两个数不能直接当作同一个指标的重复测量。上面的 long/short 比值可检查“约2倍”的描述是否仍出现；Gaussian/Bessel 小于1才支持同方向的 Gaussian 更光滑描述。long 比值接近1只是描述，不能宣称统计上没有差别。K 改变时比值方向或 basis 排名变化都记录在 K 表，必须如实报告，不能据单路径挑选普遍最光滑 basis。旧局部结论不自动继承。','', '单位核验：'+json.dumps(unit,ensure_ascii=False),'所有单位换算在分析时执行，npz 保留原生复数值。没有制作 PPT。']
 (E/'figure-notes.md').write_text('\n'.join(lines)+'\n')
if __name__=='__main__':analyze()
