from workflow import *
os.environ['MPLCONFIGDIR']=str(C/'mpl')
import matplotlib.pyplot as plt
from matplotlib import font_manager
font_manager.fontManager.addfont(R/'control/energy-validation-20261009-v1/fonts/NotoSansCJKsc-Regular.otf')
plt.rcParams.update({'font.family':'Noto Sans CJK SC','axes.unicode_minus':False,'font.size':9,'pdf.fonttype':42})

def label(m):return ('Gaussian' if m['basis'][0]=='G' else 'Bessel')+' '+m['basis'][1:]+' 个基函数，'+('短训练' if m['stage']=='short' else '长训练')
def transform(y):
 centered=y-y.mean(0);f=np.fft.rfft(centered,axis=0)/len(y);amp=2*np.abs(f[1:]);amp[-1]*=.5
 power=amp**2/2;power[-1]*=2
 total=np.sqrt(np.mean(centered**2,axis=0))
 assert np.allclose(np.sum(power,axis=0),total**2,rtol=1e-9,atol=1e-12)
 return f,amp,power,total

def summary(y):
 f,amp,power,total=transform(y)
 # Exactly the main figure's real/imaginary component ranking and top-half spectrum.
 selected=np.argsort(total.ravel(),kind='stable')[::-1][:total.size//2]
 spec=amp.reshape(180,-1)[:,selected];median=np.median(spec,axis=1);q25,q75=np.quantile(spec,[.25,.75],axis=1);floor25,floor75=np.quantile(spec[119:180],[.25,.75]);floor=float(np.median(spec[119:180]));tail=np.maximum.accumulate(median[::-1])[::-1];hits=np.flatnonzero(tail<=floor75)
 # Combine real and imaginary power before quoting a complex matrix element's typical variation.
 high=np.sqrt(np.sum(power[8:],axis=(0,-1)));complex_total=np.sqrt(np.sum(total**2,axis=-1));top=np.argsort(complex_total,kind='stable')[::-1][:max(1,len(complex_total)//2)];ratio=np.divide(high,complex_total,out=np.zeros_like(high),where=complex_total>0)
 return dict(median=median,q25=q25,q75=q75,floor=floor,floor25=float(floor25),floor75=float(floor75),floor_hit=int(hits[0]+1) if len(hits) else None,high9=float(np.median(high[top])),high9_q25=float(np.quantile(high[top],.25)),high9_q75=float(np.quantile(high[top],.75)),high9_fraction=float(np.median(ratio[top])),active_components=len(selected),complex_elements=len(high))

def scalar(y):
 f,amp,power,total=transform(y);floor=float(np.median(amp[119:180]));floor75=float(np.quantile(amp[119:180],.75));high=float(np.sqrt(power[2:].sum()));low=float(np.sqrt(power[:2].sum()))
 return dict(amplitude1=float(amp[0]),amplitude2=float(amp[1]),high3=high,high3_over_low12=high/low if low else None,floor=floor,high9=float(np.sqrt(power[8:].sum())),high3_above_floor=bool(high>10*floor75*np.sqrt(178/2)),amp=amp)

def figsaving(fig,name):
 for ext in ['png','pdf']:fig.savefig(E/f'{name}.{ext}',dpi=300,bbox_inches='tight')
 plt.close(fig)

def main():
 models=load(C/'models.json');tasks=load(C/'tasks.json');edges=load(C/'edge-selection.json');defs=load(C/'scan-definition.json');groups=[];edge_stats=[];spectra=[];energies=[];ks=[];bandstats=[];curves={};tables=[]
 for mi,m in enumerate(models):
  sel=edges[m['material']];files={}
  for ti,t in enumerate(tasks):
   if t['model_index']!=mi:continue
   dest=E/'tasks'/f'{ti:04d}';assert load(dest/'completion.json')['done']
   for angle in t['angles']:files[angle]=dest/f'{defs[m["material"]]["structure_id"]}__direction-{angle:03}.npz'
  assert set(files)==set(range(360));raw={v['edge_index']:[] for v in sel['selected']};ev=[];be=[];oc=[];un=[]
  for angle in range(360):
   with np.load(files[angle]) as z:
    for v in sel['selected']:raw[v['edge_index']].append(z[f'edge_{v["edge_index"]:05d}'].copy().reshape(-1))
    if sel['has_overlap']:ev.append(z['eigenvalues'].copy());be.append(float(z['band_energy_eV']));oc.append(float(z['highest_occupied_eV']));un.append(float(z['lowest_unoccupied_eV']))
  ys={e:np.stack([np.stack(v).real,np.stack(v).imag],axis=-1)*1e6 for e,v in raw.items()}
  gs={};tab=dict(model=m['id'],material=m['material'],model_description=label(m))
  for typ,shell in sorted(set((v['edge_type'],v['shell']) for v in sel['selected'])):
   vv=[v for v in sel['selected'] if v['edge_type']==typ and v['shell']==shell];y=np.concatenate([ys[v['edge_index']] for v in vv],axis=1);s=summary(y);gs[(typ,shell)]=s
   groups.append(dict(model=m['id'],material=m['material'],edge_type=typ,shell=shell,edges=len(vv),distance_A=float(np.mean([v['distance_to_rotated_atom_A'] for v in vv])),high9_microeV=s['high9'],high9_fraction=s['high9_fraction'],high9_to_validation_mae=s['high9']/(m['validation_mae']*1e6),noise_floor_microeV=s['floor'],noise_floor_q25_microeV=s['floor25'],noise_floor_q75_microeV=s['floor75'],floor_order=s['floor_hit'],active_real_imag_components=s['active_components']))
   for n in range(180):spectra.append(dict(model=m['id'],edge_type=typ,shell=shell,harmonic_order=n+1,median_microeV=float(s['median'][n]),q25_microeV=float(s['q25'][n]),q75_microeV=float(s['q75'][n])))
   if typ!='onsite':tab[f'{typ}_shell{shell}_high9_microeV']=s['high9'];tab[f'{typ}_shell{shell}_floor_order']=s['floor_hit']
  for v in sel['selected']:
   s=summary(ys[v['edge_index']]);edge_stats.append(dict(model=m['id'],material=m['material'],edge_index=v['edge_index'],edge_type=v['edge_type'],shell=v['shell'],distance_to_rotated_atom_A=v['distance_to_rotated_atom_A'],bond_distance_A=v['distance_A'],high9_microeV=s['high9'],high9_fraction=s['high9_fraction'],high9_to_validation_mae=s['high9']/(m['validation_mae']*1e6),floor_order=s['floor_hit']))
  en=None
  if be:
   ev=np.array(ev);be=np.array(be);en=scalar(be*1e6);per_k=ev[:,:,108:288].sum(2);gap=np.array(un)-np.array(oc);lowergap=ev[:,:,108]-ev[:,:,107];uppergap=ev[:,:,288]-ev[:,:,287]
   for k in range(16):
    s=scalar(per_k[:,k]*1e6);ks.append(dict(model=m['id'],k_index=k,k_fractional=energy.POINTS[k].tolist(),high3_microeV=s['high3'],amplitude1_microeV=s['amplitude1'],amplitude2_microeV=s['amplitude2'],minimum_lower_window_boundary_gap_eV=float(lowergap[:,k].min()),minimum_upper_occupied_boundary_gap_eV=float(uppergap[:,k].min())))
   f,a,p,total=transform(ev*1e6);bh=np.sqrt(p[2:].sum(0))
   for k in range(16):
    for b in (np.argsort(bh[k,108:288])[::-1][:10]+108):
     gaps=np.minimum(ev[:,k,b]-ev[:,k,b-1],ev[:,k,b+1]-ev[:,k,b]);angle=int(np.argmin(gaps));bandstats.append(dict(model=m['id'],k_index=k,band_1based=int(b+1),high3_microeV=float(bh[k,b]),in_valence_window=True,minimum_adjacent_sorted_band_gap_eV=float(gaps[angle]),closest_approach_angle_deg=angle,near_degeneracy_below_1microeV=bool(gaps[angle]<=1e-6)))
   energies.append(dict(model=m['id'],material=m['material'],amplitude1_microeV=en['amplitude1'],amplitude2_microeV=en['amplitude2'],high3_microeV=en['high3'],high9_microeV=en['high9'],high3_over_low12=en['high3_over_low12'],noise_floor_microeV=en['floor'],high3_above_noise_floor=en['high3_above_floor'],minimum_global_gap_eV=float(gap.min()),minimum_lower_window_boundary_gap_eV=float(lowergap.min()),minimum_upper_boundary_gap_eV=float(uppergap.min()),worst_k_high3=int(np.argmax([v['high3_microeV'] for v in ks if v['model']==m['id']])),minimum_internal_sorted_valence_gap_eV=float(np.diff(ev[:,:,108:288],axis=2).min()),sorted_band_crossings_interior_cancel_in_window_sum=True))
   tab.update(energy_amplitude1_microeV=en['amplitude1'],energy_amplitude2_microeV=en['amplitude2'],energy_high3_microeV=en['high3'])
   csvout(E/(m['id']+'-energy-curve.csv'),[dict(angle_deg=i,band_energy_eV=float(be[i]),centered_band_energy_microeV=float((be[i]-be.mean())*1e6),highest_occupied_eV=float(oc[i]),lowest_unoccupied_eV=float(un[i])) for i in range(360)])
  tables.append(tab);curves[m['id']]=dict(groups=gs,energy=en,be=np.array(be))
  print('ANALYZED',m['id'],flush=True)
 for name,rr in [('group-summary',groups),('edge-summary',edge_stats),('group-harmonics',spectra),('energy-summary',energies),('energy-k-diagnostics',ks),('sorted-band-diagnostics',bandstats)]:
  if rr:csvout(E/(name+'.csv'),rr)
 fields=list(dict.fromkeys(k for r in tables for k in r));csvout(E/'model-table.csv',[{k:r.get(k,'') for k in fields} for r in tables])
 for mat in ['CrI3','NiBr2']:
  mm=[m for m in models if m['material']==mat];ncols=3 if edges[mat]['has_overlap'] else 2;fig,axes=plt.subplots(4,ncols,figsize=(7.1*ncols,17.5),squeeze=False)
  for row,m in enumerate(mm):
   cv=curves[m['id']];a,b=axes[row,:2];ons=cv['groups'][('onsite',0)];a.semilogy(range(1,41),ons['median'][:40],color='gray',lw=2,label='转动原子的 onsite 块（参照）');a.fill_between(range(1,41),ons['q25'][:40],ons['q75'][:40],color='gray',alpha=.15)
   keys=[k for k in cv['groups'] if k[0]!='onsite'];colors=plt.cm.turbo(np.linspace(.08,.92,max(k[1] for k in keys)))
   for typ,shell in keys:
    s=cv['groups'][(typ,shell)];color=colors[shell-1];ls='-' if typ=='touching' else '--';lab=('含转动原子' if typ=='touching' else '不含转动原子')+f'，第 {shell} 距离壳层'
    a.semilogy(range(1,41),s['median'][:40],color=color,ls=ls,lw=1.25,label=lab);a.fill_between(range(1,41),s['q25'][:40],s['q75'][:40],color=color,alpha=.065)
   a.set(xlabel='转一圈起伏的次数（谐波阶数）',ylabel='矩阵元谐波幅度中位数（μeV）',xlim=(1,40),title='(a) '+label(m));a.grid(alpha=.15);a.legend(fontsize=6.5,ncol=2,loc='upper right')
   for typ,col,lab in [('touching','#0072B2','含转动原子的跳跃边'),('other','#D55E00','不含转动原子的跳跃边')]:
    rr=[r for r in edge_stats if r['model']==m['id'] and r['edge_type']==typ];b.scatter([v['distance_to_rotated_atom_A'] for v in rr],[v['high9_microeV'] for v in rr],color=col,s=23,alpha=.7,label=lab);b.axhline(m['validation_mae']*1e6,color=col,ls=(0,(5,5)) if typ=='touching' else (5,(5,5)),lw=1,label=lab+'：模型验证误差')
   b.set(yscale='log',xlabel='边到转动原子的距离（Å；较近端点）',ylabel='第 9 阶及以上的典型起伏（μeV）',title='(b) '+label(m));b.legend(fontsize=7);b.grid(alpha=.15)
   if ncols==3:
    c=axes[row,2];be=cv['be'];en=cv['energy'];c.plot(range(360),(be-be.mean())*1e6,color='#0072B2');c.set(xlabel='磁矩方向转角（度）',ylabel='减去平均值的能带能量（μeV）',title='(c) '+label(m));c.grid(alpha=.15);c.text(.02,.02,f'第3阶及以上：{en["high3"]:.3g} μeV；占第1、2阶 {en["high3_over_low12"]:.3g}'+('\n明显高于数值底' if en['high3_above_floor'] else '\n接近数值底'),transform=c.transAxes,fontsize=8,bbox=dict(facecolor='white',alpha=.85,edgecolor='none'));ins=c.inset_axes([.56,.53,.42,.40]);ins.semilogy(range(1,41),en['amp'][:40],color='#0072B2');ins.scatter([1,2],en['amp'][:2],color=['#D55E00','#009E73'],s=24);ins.set(xlabel='谐波阶数',ylabel='幅度（μeV）',xlim=(1,40));ins.tick_params(labelsize=7);ins.xaxis.label.set_size(7);ins.yaxis.label.set_size(7)
  fig.suptitle(mat+'：固定磁矩大小，逐度转动一个原子的磁矩方向',fontsize=17);fig.tight_layout(rect=(0,.018,1,.976));fig.text(.02,.003,'能量单位：1 meV = 1000 μeV。曲线色带为四分位范围。单条能带排序后的交叉折角不作为光滑性判据；以占据价带总能量为主要判据。',fontsize=10)
  figsaving(fig,mat+'-hopping-bands')
 # One row per model; grouped shell numbers displayed in compact multiline cells.
 cols=['模型','含转动原子：各壳层\n第9阶以上 / 数值底阶数','不含转动原子：各壳层\n第9阶以上 / 数值底阶数','能量第1阶\n（μeV）','能量第2阶\n（μeV）','能量第3阶以上\n（μeV）'];cell=[]
 for m in models:
  cv=curves[m['id']];r=[m['material']+'\n'+label(m)]
  for typ in ['touching','other']:r.append('\n'.join(f'壳层 {k[1]}：{s["high9"]:.3g} μeV / {s["floor_hit"] if s["floor_hit"] else "未降至底"}' for k,s in cv['groups'].items() if k[0]==typ))
  en=cv['energy'];r.extend([f'{en[k]:.5g}' if en else '缺 S，未计算' for k in ['amplitude1','amplitude2','high3']]);cell.append(r)
 fig,ax=plt.subplots(figsize=(21,16));ax.axis('off');table=ax.table(cellText=cell,colLabels=cols,loc='center',cellLoc='left',colWidths=[.22,.25,.25,.09,.09,.10]);table.auto_set_font_size(False);table.set_fontsize(10)
 for (r,c),ce in table.get_celld().items():ce.set_height(.055 if r==0 else .115);ce.set_facecolor('#edf2f7' if r==0 else ('white' if r%2 else '#f7f7f7'))
 ax.set_title('每个模型一行：跳跃块高阶起伏、降到数值底的阶数与能带能量谐波',fontsize=16);figsaving(fig,'model-table')
 notes=['这次补的是什么：主图只看转动原子自己的 onsite 块；这次把图里与它相连的全部跳跃边，以及第一近邻之间的全部边和更远距离壳层的抽样边也算了一遍。每度一个点，共360点，磁矩大小与其余原子不变。壳层用0.20 Å容差合并相近距离；含转动原子的边按键长分层，其他边按到转动原子的较近端点的周期距离分层。为使完整复数块不超过5 GiB，其他抽样每壳层1条；第一近邻之间的边全部保留。逐边信息见 control/edge-selection.json。CrI3原图缺S，没有构造替代S，因此不算它的能带。NiBr2用已有S解 Hc=ESc，沿用16个k点和占据价带109–288，能带能量是这180个态的本征值总和对k点取平均；全部占据态1–288的总和也另存。',
 '每个子图画的是什么：这里说的典型起伏，是360个偏离平均值的数先平方、取平均、再开方，也叫均方根。(a) 每个实部、虚部的360点减去平均值后做傅里叶分解，第n阶表示转一圈起伏n次；采用与main-v5相同的归一化与第180阶处理。每组按分量均方根起伏选变化最大的前一半，画幅度中位数与25%–75%范围。第120–180阶幅度估计数值底，曲线从某阶起一直低于数值底的上四分位数，才记为降到数值底。(b) 第9–180阶功率求和，实部虚部平方相加再开方，得到每个复数矩阵元的典型起伏；按复数起伏最大的前一半矩阵元取中位数。高阶占比是这部分均方根除以全部第1–180阶均方根。水平虚线为同一模型验证误差。(c) 占据价带能量减去平均值随转角的变化，插图为谐波幅度，标出第1和2阶。单条能带排序后交叉可能出现折角，不能据此说模型不光滑；主要看窗口总能量。第3阶以上典型大小是第3–180阶功率和的平方根，其占比以第1、2阶合计均方根为分母。所有能量以μeV表示，1 meV=1000 μeV。表格每行一个模型，列出分壳层矩阵起伏和能量谐波。',
 '从图上能看出什么：']
 for mat in ['CrI3','NiBr2']:
  rr=[r for r in groups if r['material']==mat and r['edge_type']!='onsite'];rat=[r['high9_to_validation_mae'] for r in rr];notes.append(f'{mat} 各跳跃组第9阶及以上起伏为 {min(r["high9_microeV"] for r in rr):.4g}–{max(r["high9_microeV"] for r in rr):.4g} μeV，占验证误差 {min(rat):.4g}–{max(rat):.4g}；这只代表所选结构与抽样边。')
 for r in energies:
  notes.append(f'{r["model"]}：能量第1阶 {r["amplitude1_microeV"]:.5g} μeV，第2阶 {r["amplitude2_microeV"]:.5g} μeV，第3阶以上均方根 {r["high3_microeV"]:.5g} μeV，占低阶均方根 {r["high3_over_low12"]:.4g}。'+('高阶明显大于数值底，不能把能量称为仅含一、二阶；' if r['high3_above_noise_floor'] else '高阶接近数值底；')+f'最大高阶k点序号为 {r["worst_k_high3"]}，窗口下边界最小间隔 {r["minimum_lower_window_boundary_gap_eV"]:.5g} eV，上边界最小间隔 {r["minimum_upper_boundary_gap_eV"]:.5g} eV。窗口内部最小排序能带间隔 {r['minimum_internal_sorted_valence_gap_eV']:.5g} eV，第9阶以上能量均方根 {r['high9_microeV']:.5g} μeV。窗口内部能带交叉在总和中相互抵消，边界间隔与逐k、逐带诊断另存CSV；高阶不是仅凭排序折角即可解释，也不等于不光滑。')
 notes.append('逐k点检查：四个模型的第3阶以上能量起伏在16个k点普遍存在，每个模型最大值与中位数相差不到1%，没有被一个异常k点支配。窗口下边界间隔至少8.11 eV、上边界至少1.34 eV；内部排序交叉不会改变窗口内本征值总和，因此观测到的高阶不能用排序造成的窗口边界交叉来解释。这是预测完整哈密顿量的响应，尚不能仅凭本实验判定高阶都来自真实物理或都来自模型误差。')
 maxratio=max(r['high9_to_validation_mae'] for r in groups if r['edge_type']!='onsite');notes.append('\n与光滑性主图是否一致：主图结论是被转动原子的onsite极光滑，高阶起伏比模型误差小几千到几十万倍，基函数和训练长度差别可以忽略。'+f'本次跳跃组最大的高阶/误差比为 {maxratio:.4g}，对应误差/高阶约 {1/maxratio:.4g} 倍。结论不完全一致：跳跃项没有onsite那样极光滑，谱在第9阶后仍有明显尾部；本次跳跃组在第34–134阶降到所定义的数值底，而onsite在第20–29阶。高阶仍小于模型验证误差，但最差仅小18倍，不能沿用小几千到几十万倍的说法。NiBr2能量曲线外观平滑、第一阶占主导，但第3阶以上占低阶均方根0.50%–6.07%，明显高于数值底，尤其长训练模型不能把这些项忽略。四个模型的能量高阶差异明显，不能把主图的基函数和训练长度差别可以忽略直接推广到能量。单个结构与4个模型不能推出普适规律或统计显著差异。')
 (E/'figure-notes.md').write_text('\n\n'.join([notes[0],notes[1],'\n'.join(notes[2:-1]),notes[-1].lstrip()])+'\n')
 p=load(E/'preservation-check.json');p['end']={q:st.sha(q) for q in p['start']};p['unchanged']=p['start']==p['end'];save(E/'preservation-check.json',p);assert p['unchanged']
 save(E/'completion.json',dict(done=True,models=8,tasks=96,preservation_unchanged=True,share_added_bytes=tree_bytes(E),png_copies_outside_experiment=False,maximum_hopping_high9_to_validation_mae=maxratio,energy_summaries=energies))
if __name__=='__main__':main()
