import workflow as w
from workflow import np,Path,E,C,load,save,csvout,MODELS,protect,sha
import json,itertools,csv,time,os,subprocess

def paper(kind):
 z=np.load(E/'paper-source-data'/('fig1b-'+kind+'.npz'));e=z['energy'];ticks=np.array([0,59,119,179,239] if kind=='DFT' else [0,9,49,59,99]);coord=np.interp(np.arange(len(e)),ticks,np.arange(5));return dict(energy=e,band=np.arange(1,e.shape[1]+1),coordinate=coord,midgap=float(z['midgap']))
def comparison(dft,other,model,mode):
 # Compare on the DFT sample grid; linear interpolation occurs within each aligned segment.
 common=np.intersect1d(dft['band'],other['band']);d=dft['energy'][:,common-1].copy();o=other['energy'][:,np.searchsorted(other['band'],common)].copy()
 dz=dft['midgap'];oz=other['midgap'];d-=dz
 # Source-zero keeps the original DFT energy convention, applying its shift to ours.
 # Own predictions have no documented common absolute reference: own midgap is mapped to DFT's raw midgap.
 if mode=='midgap':o-=oz
 elif model=='paper-xDeepH':d+=dz
 else:o-=oz;d+=dz;o+=dz
 interp=np.column_stack([np.interp(dft['coordinate'],other['coordinate'],col) for col in o.T]);mask=((d>=.6)&(d<=1.0))|((d>=-1.0)&(d<=-.6));err=abs(interp-d)[mask]*1000
 return dict(model=model,alignment=mode,MAE_meV=float(err.mean()),max_error_meV=float(err.max()),samples=int(len(err)),bands=int(np.sum(mask.any(0))))
def main():
 import matplotlib
 matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 from matplotlib import font_manager
 font=C/'NotoSansCJKsc-Regular.otf'
 if font.exists() and font.stat().st_size>100000:font_manager.fontManager.addfont(str(font));plt.rcParams['font.family']=font_manager.FontProperties(fname=str(font)).get_name()
 plt.rcParams.update({'font.size':19,'axes.unicode_minus':False,'pdf.fonttype':42})
 dft=paper('DFT');pp=paper('xDeepH');comparisons=[comparison(dft,pp,'paper-xDeepH',mode) for mode in ['midgap','paper_source_zero']];datasets={};summary=[]
 for m in MODELS:
  mid=m['id'];dest=E/'results'/mid;z=np.load(dest/'bands.npz');s=load(dest/'summary.json');summary.append(s);coord=np.interp(np.arange(len(z['k'])),z['ticks'],np.arange(5));o=dict(energy=z['energy'],band=z['band'],coordinate=coord,midgap=0.)
  datasets[mid]=o
  comparisons.append(comparison(dft,o,mid,'midgap'));comparisons.append(comparison(dft,o,mid,'paper_source_zero'))
 csvout(E/'paper-comparison.csv',comparisons);csvout(E/'summary.csv',summary)
 with (E/'bands.csv').open('w',newline='') as out:
  writer=None
  for m in MODELS:
   with (E/'results'/m['id']/'bands.csv').open() as f:
    rr=csv.DictReader(f)
    if writer is None:writer=csv.DictWriter(out,fieldnames=rr.fieldnames);writer.writeheader()
    writer.writerows(rr)
 pairs=[]
 for a,b in itertools.combinations(datasets,2):
  da=datasets[a];db=datasets[b];common=np.intersect1d(da['band'],db['band']);ea=da['energy'][:,np.searchsorted(da['band'],common)];eb=db['energy'][:,np.searchsorted(db['band'],common)];mask=(abs(ea)<=1.2)&(abs(eb)<=1.2);delta=abs(ea-eb)[mask]*1000;pairs.append(dict(model_A=a,model_B=b,MAE_meV=float(delta.mean()),max_error_meV=float(delta.max()),samples=len(delta),window='both within [-1.2,1.2] eV'))
 csvout(E/'model-differences.csv',pairs)
 figdir=E/'figures';figdir.mkdir(exist_ok=True)
 def plot(mids,name):
  fig,(up,down)=plt.subplots(2,1,figsize=(14,9),sharex=True,gridspec_kw={'hspace':.08});colors=['#0072B2','#D55E00','#009E73','#CC79A7']
  for mid in mids:
   d=datasets[mid];color=colors[[m['id'] for m in MODELS].index(mid)]
   for ax in [up,down]:
    shown=False
    for band,y in zip(d['band'],d['energy'].T):
     lo,hi=(.6,1.) if ax is up else (-1.,-.6)
     if not np.any((y>=lo)&(y<=hi)):continue
     ax.plot(d['coordinate'],y,color=color,lw=1.0,alpha=.85,label=mid if not shown else None);shown=True
  for ax in [up,down]:
   for x in range(5):ax.axvline(x,color='.75',lw=.8)
   e=dft['energy']-dft['midgap'];lo,hi=(.6,1.) if ax is up else (-1.,-.6);mask=(e>=lo)&(e<=hi);ii,jj=np.where(mask);ax.scatter(dft['coordinate'][ii],e[ii,jj],s=7,facecolors='none',edgecolors='black',lw=.45,label='论文 DFT',zorder=5,rasterized=True);ax.set_ylim(lo,hi);ax.set_xlim(0,4);ax.set_yticks(np.linspace(lo,hi,3));ax.grid(axis='y',alpha=.15)
  up.spines['bottom'].set_visible(False);down.spines['top'].set_visible(False);up.tick_params(axis='x',bottom=False,labelbottom=False);down.set_xticks(range(5),['Γ','X','S','Y','Γ']);down.set_xlabel('高对称点路径（各段按端点对齐）');fig.supylabel('能量（eV；各自带隙中点为零）',x=.025);up.legend(fontsize=13,loc='lower center',bbox_to_anchor=(.5,1.01),ncol=min(3,len(mids)+1));up.set_title('单层 NiBr$_2$：19×1 面内螺旋磁结构',pad=75)
  diag=.012
  for ax,y in [(up,0),(down,1)]:
   for x in [0,1]:ax.plot((x-diag,x+diag),(y-diag,y+diag),transform=ax.transAxes,color='k',clip_on=False,lw=1.3)
  fig.subplots_adjust(left=.13,right=.98,bottom=.12,top=.81)
  for ext in ['png','pdf']:fig.savefig(figdir/(name+'.'+ext),dpi=220)
  plt.close(fig)
 for mid in datasets:plot([mid],mid)
 plot(list(datasets),'four-models')
 preserved=protect();assert preserved['unchanged'];receipts=[load(C/'pilot-metrics.json')]+[load(C/('task-'+str(i)+'-metrics.json')) for i in [0,1,3]];receipt=dict(status='complete',initial_stopped_job_id='22895',aggregation_job_id=os.environ.get('SLURM_JOB_ID'),production_job_ids=['22902','22910','22911','22912'],initial_aggregation_job_id='22913',job_ids=[r['job_id'] for r in receipts]+[os.environ.get('SLURM_JOB_ID')],tasks=receipts,elapsed_task_seconds=sum(r['elapsed_seconds'] for r in receipts),peak_local_bytes=max(r['peak_local_bytes'] for r in receipts),peak_process_tree_rss_bytes=max(r['peak_process_tree_rss_bytes'] for r in receipts),sha256=preserved,paper_source=load(C/'download.json'),cpu_only=True,training=False,share_retained_bytes=w.tree_bytes(E),audit_structures=1,outputs_sha256={str(p.relative_to(E)):sha(p) for p in [E/'bands.csv',E/'summary.csv',E/'paper-comparison.csv',*figdir.glob('*')]});save(E/'completion.json',receipt)
 report=['# 结论','',f'已取得论文 Extended Data Fig. 1b 的 DFT 与 xDeepH 数字，并完成四个模型的 CPU fp64 复现。论文 DFT 带隙为 {load(C/"paper-inventory.json")[0]["gap_eV"]:.6f} eV。B20-short最接近论文DFT：中点对齐MAE=1.781881meV、最大误差12.419361meV。四模型带隙为1.270528–1.294307eV，short两模型在本结构上比long更接近论文DFT。下面优先列出相对论文 DFT 的误差。','', '平均绝对误差（MAE）是所有配对能量差绝对值的算术平均；最大误差是这些绝对差的最大值，均乘1000换算为meV。各k点按价带从最高到最低、导带从最低到最高配对，等价于按1216/1217附近的排序带号配对；以DFT点为公共采样网格，分段线性插值，掩码采用对照DFT中位于论文两段显示窗口的点。','', '|模型|零点约定|MAE (meV)|最大误差 (meV)|样本数|','|---|---|---:|---:|---:|']
 for r in comparisons:report.append(f'|{r["model"]}|{r["alignment"]}|{r["MAE_meV"]:.4f}|{r["max_error_meV"]:.4f}|{r["samples"]}|')
 report+=['','带隙为整条路径最低导带（第1217带）的最小值减去最高价带（第1216带）的最大值；带隙中点是上述两值的平均。本任务未做DFT，也未获得论文DFT的原始输入，比较反映现有模型与现有原始3×3几何的复现能力。','', '|模型|带隙 (eV)|价带顶k编号（0起）|导带底k编号（0起）|','|---|---:|---:|---:|']
 for s in summary:report.append(f'|{s["model"]}|{s["gap_eV"]:.6f}|{s["vbm_k_index"]}|{s["cbm_k_index"]}|')
 report+=['','四模型差异：在同一k点、同一排序带号上比较，两个能量都落在−1.2到1.2 eV才计入；各模型均先减去自己的带隙中点。平均差是绝对差的算术平均，最大差是绝对差最大值。','', '|模型A|模型B|平均差 (meV)|最大差 (meV)|','|---|---|---:|---:|']
 for r in pairs:report.append(f'|{r["model_A"]}|{r["model_B"]}|{r["MAE_meV"]:.4f}|{r["max_error_meV"]:.4f}|')
 report+=['','## 论文源数据与对齐','', 'MOESM3下载网址、字节数与SHA256见control/download.json。该工作簿有六个工作表：Fig 1b的DFT/xDeepH各一张，以及Fig 1d左右两图各自的DFT/xDeepH。文件没有Extended Fig 2的表。A列为从1起的带号，各后续列为k点，单元格为能量；与论文能量尺度一致按eV处理，文件本身没有单独单位或零点说明。','', 'Fig 1b的DFT为3952带×240点（高对称点编号1/60/120/180/240），xDeepH为3952带×100点（1/10/50/60/100）。横轴是k点编号而非明确长度单位。映射每个高对称段到0–1后插值，保留端点，避免不同网格直接逐行相减。图中四个高对称段按论文源数据DFT的相同段宽显示。','', '论文源数据DFT的VBM=-0.650526、CBM=0.640526 eV，中点=-0.005 eV；论文xDeepH的VBM=-0.652937、CBM=0.644937 eV，中点=-0.004 eV。没有文档解释零点，不能断言其为精确带隙中点。midgap行各自减去中点；paper_source_zero行保留论文两组数据原样，我们的数据将中点移至DFT的−0.005 eV，因为独立Hamiltonian没有可确认的共同绝对能量参考。这不是额外的绝对零点验证。','', '## 结构、数值与保护','', '超胞矩阵（行向量）[[19,0,0],[1,2,0],[0,0,1]]，行列式38，114原子、38 Ni；继承原图微小几何偏差，胞内夹角见control/geometry-validation.json（约90.00016°），未任意理想化原始几何。a轴取原始第一基矢，层内垂直方向由叉积构造。磁矩按θ=180°−360°x/(19a)，Ni=1.3833400011062622 μB，Br=0。','', '边按7.5Å枚举再由原DFT边几何集合过滤，S按同一几何映射复制。校正复用旧实验runner，Qpad_ref为每模型16验证结构平均；四模型114原子面内FM与3×3 FM的几何边Frobenius相对差均须≤1e−8，见checks.json。','', '广义本征问题Hc=ESc采用复数fp64，按原方法检查厄米性后只对浮点舍入反厄米部分作平均。总占据1216带，Γ–X–S–Y–Γ共205点，各段间隔数9/93/9/93，按倒易路径长度分配。论文3×15×1属于其自洽DFT设置，本次不做DFT；零点与带隙只用本次能带路径上的极值。','', '每模型图和四模型叠图在figures/，均为PNG/PDF，论文DFT空心点覆盖于模型曲线。bands.csv仅存−1.2到1.2eV内逐点能量；results中NPZ保留穿越窗口能带的完整路径以保证插值不因裁剪丢失。summary.csv包含VBM/CBM位置及Γ/X/S/Y能量。','', '所有作业仅CPU，未训练、未申请GPU，排除qdd10nb24a01g1。试点8核32GiB4小时，正式资源为试点实测×1.5，未设置并发上限。scratch使用复用Reservation，空间不足等待；仅删除本任务生成的本地临时文件。audit只保留一个模型的一份螺旋结构原始输出。','',f'受保护输入SHA256一致={preserved["unchanged"]}（{preserved["file_count"]}文件）；HANDOFF未修改。每任务耗时、进程树采样峰值RSS、本地scratch峰值、作业号与输出校验见completion.json。']
 report+=['','## 四模型FM开跑前实测检查','','|模型|相对差|阈值|测量作业|','|---|---:|---:|---|']
 for check in load(E/'checks.json'):report.append(f"|{check['model']}|{check['relative_Frobenius']:.12e}|1e-8|{check['measurement_job_id']}|")
 (E/'report.md').write_text('\n'.join(report)+'\n')
 receipt['outputs_sha256']['report.md']=sha(E/'report.md');receipt['outputs_sha256']['checks.json']=sha(E/'checks.json');save(E/'completion.json',receipt)
 print(json.dumps(receipt,ensure_ascii=False),flush=True)
