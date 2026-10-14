from workflow import *
import matplotlib.pyplot as plt
from matplotlib import font_manager
font_manager.fontManager.addfont(R/'control/energy-validation-20261009-v1/fonts/NotoSansCJKsc-Regular.otf')
plt.rcParams.update({'font.family':'Noto Sans CJK SC','axes.unicode_minus':False,'font.size':12,'pdf.fonttype':42})
def trend(spec):
 a=np.asarray(spec);floor75=float(np.quantile(a[119:180],.75));bins=[(0,2),(2,4),(4,8),(8,16),(16,32),(32,64),(64,119)];b=[float(np.median(a[i:j])) for i,j in bins];rebounds=[i for i in range(1,len(b)) if b[i]>max(b[i-1]*1.25,floor75*10)];tail=np.maximum.accumulate(a[::-1])[::-1];hits=np.flatnonzero(tail<=floor75)
 return dict(floor_order=int(hits[0]+1) if len(hits) else None,bin_medians_eV=b,above_floor_rebound_bins=rebounds,descends_to_floor=bool(len(hits) and hits[0]+1<=119 and not rebounds))
def originals(m):
 refs=load(C/'references.json')[m['id']];sel=load(C/'edge-selection.json')[m['material']+':0'];ys={v['edge_index']:[] for v in sel['selected']};be=[]
 for a in range(360):
  with np.load(refs[str(a)]['hopping']) as z:
   for v in sel['selected']:ys[v['edge_index']].append(z[f'edge_{v["edge_index"]:05d}'].reshape(-1).copy())
   if m['material']=='NiBr2':be.append(float(z['band_energy_eV']))
 gs=[]
 for typ,shell in sorted(set((v['edge_type'],v['shell']) for v in sel['selected'])):
  vv=[v for v in sel['selected'] if v['edge_type']==typ and v['shell']==shell];y=np.concatenate([np.stack(ys[v['edge_index']]) for v in vv],axis=1);s=summary(np.stack([y.real,y.imag],axis=-1));gs.append(dict(model=m['id'],material=m['material'],scan=0,edge_type=typ,shell=shell,edges=len(vv),high9_eV=s['high9'],high9_to_validation_mae=s['high9']/m['validation_mae'],floor_eV=s['floor'],floor_order=s['floor_hit'],platform20_40_eV=float(np.median(s['median'][19:40])),spectrum=s['median'].tolist()))
 en=None
 if be:
  s=scalar(np.asarray(be));amp=s.pop('amp');s.update(spectrum=amp.tolist());en=s
 return gs,en

def main():
 models=load(C/'models.json');scans=load(C/'scans.json');rows=[];groups=[];spectra=[];energy_spectra=[];all_en=[]
 for mi,m in enumerate(models):
  for si in range(5):
   if si==0:gs,en=originals(m)
   else:
    dest=E/'tasks'/f'{mi:02d}-{si}';assert load(dest/'completion.json')['done'];gs=load(dest/'group-summary.json');en=load(dest/'energy-summary.json') if m['material']=='NiBr2' else None
   ons=next(g for g in gs if g['edge_type']=='onsite');hop=[g for g in gs if g['edge_type']!='onsite'];worst=max(hop,key=lambda g:g['high9_to_validation_mae']);d=load(OLD/'control/scan-definition.json')[m['material']] if si==0 else scans[m['material']][si-1];tr=trend(ons['spectrum']);et=trend(en['spectrum']) if en else None
   row=dict(model=m['id'],material=m['material'],model_description=label(m),scan=si,structure_id=d['structure_id'],rotated_atom_0based=d['target_atom_0based'],rotation_plane_axis='a' if si==0 else d['plane_axis'],validation_error_eV=m['validation_mae'],onsite_floor_order=ons['floor_order'],onsite_high9_eV=ons['high9_eV'],onsite_high9_to_validation_error=ons['high9_to_validation_mae'],onsite_spectrum_descends_to_floor=bool(ons['floor_order'] is not None and ons['floor_order']<=119),hopping_max_high9_eV=worst['high9_eV'],hopping_max_high9_to_validation_error=worst['high9_to_validation_mae'],hopping_worst_group=f'{worst["edge_type"]}:shell{worst["shell"]}',hopping_platform20_40_max_eV=max(g['platform20_40_eV'] for g in hop),energy_amplitude1_eV=en['amplitude1'] if en else '',energy_amplitude2_eV=en['amplitude2'] if en else '',energy_high3_eV=en['high3'] if en else '',energy_floor_order=et['floor_order'] if en else '',energy_spectrum_descends_to_floor=et['descends_to_floor'] if en else '',energy_spectrum_smoothly_descends=bool(not et['above_floor_rebound_bins']) if en else '')
   rows.append(row)
   for g in gs:
    groups.append({k:v for k,v in g.items() if k!='spectrum'})
    spectra.extend(dict(model=m['id'],scan=si,edge_type=g['edge_type'],shell=g['shell'],harmonic_order=n+1,median_amplitude_eV=v) for n,v in enumerate(g['spectrum']))
   if en:
    all_en.append({'model':m['id'],'scan':si,**{k:v for k,v in en.items() if k!='spectrum'},**et});energy_spectra.extend(dict(model=m['id'],scan=si,harmonic_order=n+1,amplitude_eV=v) for n,v in enumerate(en['spectrum']))
   print('SUMMARY',m['id'],si,flush=True)
 csvout(E/'model-scan-summary.csv',rows);csvout(E/'hopping-group-summary.csv',groups);csvout(E/'group-harmonics.csv',spectra);csvout(E/'energy-harmonics.csv',energy_spectra);save(E/'energy-diagnostics.json',all_en)
 ranges=[]
 for m in models:
  rr=[r for r in rows if r['model']==m['id']];out=dict(model=m['id'],material=m['material'])
  for k in ['onsite_high9_to_validation_error','hopping_max_high9_to_validation_error','energy_high3_eV']:
   v=[r[k] for r in rr if r[k]!=''];out[k+'_minimum']=min(v) if v else '';out[k+'_maximum']=max(v) if v else ''
  ranges.append(out)
 csvout(E/'five-location-ranges.csv',ranges)
 fig,axes=plt.subplots(2,3,figsize=(19,10),squeeze=False);palette=['#0072B2','#D55E00','#009E73','#CC79A7'];markers=['o','s','^','D'];keys=['onsite_high9_to_validation_error','hopping_max_high9_to_validation_error','energy_high3_eV'];names=['(a) 原子自身块的高阶起伏 / 验证误差','(b) 跳跃块最大组的高阶起伏 / 验证误差','(c) NiBr2 能带能量的高阶起伏']
 for ri,mat in enumerate(['CrI3','NiBr2']):
  for ci,key in enumerate(keys):
   ax=axes[ri,ci]
   if ci==2 and mat=='CrI3':ax.axis('off');ax.text(.5,.5,'CrI3 原图没有重叠矩阵\n本次不计算能带能量',ha='center',va='center',transform=ax.transAxes);continue
   for j,m in enumerate(v for v in models if v['material']==mat):
    rr=[r for r in rows if r['model']==m['id']];vv=[r[key]*(1e6 if ci==2 else 1) for r in rr];ax.plot([r['scan']+(j-1.5)*.045 for r in rr],vv,marker=markers[j],ls='none',color=palette[j],label=label(m),ms=7)
   if ci<2:ax.axhline(1,color='gray',ls='--',lw=1,label='等于模型验证误差')
   ds=scans[mat];xl=['原结构\n原原子，a 轴']+[f'{d["structure_id"]}\n原子 {d["target_atom_0based"]}，{d["plane_axis"]} 轴' for d in ds];ax.set_xticks(range(5),xl,fontsize=9);ax.set(yscale='log',xlabel='结构、转动原子与转动平面（原子编号从 0 开始）',ylabel='第 3–180 阶均方根起伏（μeV）' if ci==2 else '第 9–180 阶均方根起伏 / 验证误差（无量纲）',title=mat+' '+names[ci]);ax.grid(alpha=.2);ax.legend(fontsize=8,loc='best')
 fig.tight_layout()
 for ext in ['png','pdf']:fig.savefig(E/f'smoothness-robustness.{ext}',dpi=300,bbox_inches='tight')
 plt.close(fig)
 onsite_fail=[r for r in rows if r['onsite_high9_to_validation_error']>=.01 or not r['onsite_spectrum_descends_to_floor']];hop_fail=[r for r in rows if r['hopping_max_high9_to_validation_error']>.05];en_fail=[r for r in rows if r['material']=='NiBr2' and not r['energy_spectrum_smoothly_descends']]
 ident=lambda rr:'；'.join(f'{r["model"]}，位置 {r["scan"]}（结构 {r["structure_id"]}，原子 {r["rotated_atom_0based"]}，{r["rotation_plane_axis"]} 轴）' for r in rr)
 notes=['本次固定磁矩大小、原子位置和其他原子的磁矩，只换结构、被转动原子和一次转动平面。横轴位置0是两个旧实验直接读出的原扫描，位置1是原结构原原子换c轴平面，位置2、3是编号最小的两个可用验证结构，位置4是编号最小的可用训练结构；新结构都转最小的且编号不同于旧原子的磁性原子。每次一圈360点、每1度一点，均为CPU、N3双精度、每批1点、float64磁矩和complex128哈密顿量。',
 '原子自身块（onsite）是被转动原子与自己的哈密顿量矩阵。跳跃块是两个原子之间的矩阵，分为含转动原子和不含转动原子两类，再按距离壳层分组。距离相差不超过0.20 Å归为同层；含转动原子的边按键长分层，其他边按到转动原子较近端点的周期距离分层。含转动原子的边、第一近邻之间的边全部保留，更远每层按图中顺序保留1条。',
 '谐波表示转一圈起伏几次：360点减去一圈平均值后做傅里叶分解，系数除以360，第1–179阶幅度为系数绝对值的2倍，第180阶只取1倍。实部和虚部分别分解，保存的每个复数矩阵元幅度是两者平方和的开方。普通阶功率为幅度平方的一半，第180阶功率为幅度平方。典型高阶大小：每个复数矩阵元把第9–180阶功率相加再开方，然后按全部阶的起伏选变化最大的前一半矩阵元，取其中位数。验证误差是同一个模型旧记录中的验证平均绝对误差。比值为典型高阶大小除以验证误差，1表示二者相等。跳跃项图中每点取该扫描所有组中最大的比值；逐组值在hopping-group-summary.csv。',
 '谱曲线按全部阶均方根变化选最大的一半实部/虚部分量，再逐阶取幅度中位数；第120–180阶分量幅度估计数值底。降到底的阶数是从该阶起后面所有阶的中位数都不超过数值底上四分位数的第一阶，与旧图一致。第20–40阶平台高度是这21阶幅度中位数。另对NiBr2能量谱的下降趋势检查1–2、3–4、5–8、9–16、17–32、33–64、65–119阶分箱幅度中位数：高于数值底10倍的区域，后一个箱不应比前一个箱回升超过25%，；能量谱到第119阶之前落到底另记为更严格的检验，不能将其不通过等同于谱不平滑。onsite只沿用旧图的降底阶数，不对前几阶强加下降要求，因为第一、二阶的相对大小可以不同。这是有限采样谱的描述，不证明数学上每一阶严格单调。',
 'NiBr2能带能量沿用已有重叠矩阵解广义本征值问题，取价带第109–288个态的能量总和，对同样16个k点取平均；没有重新构造重叠矩阵。第1、2阶幅度按上述归一化；第3阶以上典型大小是第3–180阶功率和的开方。图里能量用微电子伏特，1 μeV = 1e-6 eV。CrI3没有原有重叠矩阵，因此不算能带。',
 '所有新逐点完整哈密顿量和跳跃块只在节点本地暂存，成功提取和读回核验后删除；共享盘保存每个矩阵元的180阶幅度、360点onsite审计、NiBr2能带能量曲线和收据。起止SHA256检查覆盖使用到的checkpoint、训练图和两个旧实验读到的结果。',
 '五个位置的范围逐模型列在five-location-ranges.csv。'+f'原子自身块高阶/验证误差范围 {min(r["onsite_high9_to_validation_error"] for r in rows):.4g}–{max(r["onsite_high9_to_validation_error"] for r in rows):.4g}；跳跃项最大组范围 {min(r["hopping_max_high9_to_validation_error"] for r in rows):.4g}–{max(r["hopping_max_high9_to_validation_error"] for r in rows):.4g}。',
 '换位置、换平面后：'+('原子自身块高阶远小于模型误差且谱降到底的结论均成立。' if not onsite_fail else '原子自身块结论有例外：'+ident(onsite_fail)+'。')+('跳跃高阶最多5%这一数值界限成立。' if not hop_fail else '跳跃高阶最多5%这一界限不成立：'+ident(hop_fail)+'。')+('NiBr2能量谱平滑下降的结论均成立，但360点谱尚不能确认已经降到真正数值底。' if not en_fail else 'NiBr2能量谱平滑下降的判据有例外：'+ident(en_fail)+'。')+'本次只有五个位置，不能把观察推广为所有结构的保证。']
 (E/'figure-notes.md').write_text('\n\n'.join(notes)+'\n')
 p=load(E/'preservation-check.json');p['end']={q:st.sha(q) for q in p['start']};p['unchanged']=p['start']==p['end'];save(E/'preservation-check.json',p);assert p['unchanged']
 save(E/'completion.json',dict(done=True,models=8,new_scans=32,summary_rows=len(rows),preservation_unchanged=True,share_added_bytes=tree_bytes(E),onsite_exception_locations=[r['model']+':'+str(r['scan']) for r in onsite_fail],hopping_above_5percent_locations=[r['model']+':'+str(r['scan']) for r in hop_fail],energy_spectrum_exception_locations=[r['model']+':'+str(r['scan']) for r in en_fail],conclusion_paragraph=notes[-1]))
 print(notes[-1],flush=True)
if __name__=='__main__':main()
