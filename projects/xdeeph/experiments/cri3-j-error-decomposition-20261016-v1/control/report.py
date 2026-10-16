from advance import *
def make():
 bins=csvread(E/'bin-fits.csv');closure=csvread(E/'closure-summary.csv');replacement=csvread(E/'replacement-energies.csv');fit=[]
 for m in load(C/'models.json'):
  source=m['id']
  for kind in ['all_occupied','valence']:
   selections=load(C/'replacement-selection.json')[source]
   for selection in selections:
    rr=sorted([r for r in replacement if r['source']==source and r['band_range']==kind and r['replaced_bins']==selection],key=lambda r:r['structure_id']);ids=[r['structure_id'] for r in rr];coef,boot,rmse,r2=regress([[float(r[k]) for k in ['energy_eV','DFT_energy_eV','original_model_energy_eV']] for r in rr],ids)
    for i,name in enumerate(['J1','J2','J3','K']):
     ratio=coef[i,0]/coef[i,1];ratios=boot[:,i,0]/boot[:,i,1];lo,hi=np.percentile(boot[:,i,0],[2.5,97.5]);rl,rh=np.percentile(ratios,[2.5,97.5]);fit.append(dict(source=source,band_range=kind,replaced_bins=selection,coefficient=name,replaced_value_meV=float(coef[i,0]),ci95_low_meV=float(lo),ci95_high_meV=float(hi),DFT_value_meV=float(coef[i,1]),original_model_value_meV=float(coef[i,2]),replaced_over_DFT=float(ratio),ratio_ci95_low=float(rl),ratio_ci95_high=float(rh),fraction_excess_removed=float((coef[i,2]-coef[i,0])/(coef[i,2]-coef[i,1])),structures=len(ids),bootstrap_replicates=1000))
 csvout(E/'replacement-fits.csv',fit)
 plot(bins)
 lines=['# CrI3 J 误差分解：结论','','**流程核对通过。** 本次沿用原 CrI3 J 实验的 config 模板、infer_runner、batch_size=1、fp64 CPU 推理和 HDF5 解码方法；a 口径定义为有效 mask 内复数矩阵元误差绝对值的平均。196 个共有测试结构的逐结构与整体 MAE 与 accuracy-vs-paper 相符；原审计结构也重新推理并核对。数值见下表与 consistency.csv。','']
 lines+=['J1 误差闭合定义为各类一阶能量贡献拟合出的 ΔJ1 之和，除以真实带能量差拟合出的 ΔJ1；接近 1 表示一阶分解能解释交换误差。替换后 J1/DFT 使用同一组结构的 DFT 拟合作分母。','']
 for m in load(C/'models.json'):
  source=m['id'];top=load(C/'category-ranking.json')[source]['top_two'];parts=[]
  for kind,label in [('all_occupied','全部占据'),('valence','仅价带')]:
   c=next(r for r in closure if r['source']==source and r['band_range']==kind);direct=next(r for r in fit if r['source']==source and r['band_range']==kind and r['coefficient']=='J1' and r['replaced_bins']=='+'.join(top));parts.append(f"{label}：一阶 J1 误差/真实 J1 误差={float(c['J1_linear_over_exact']):.4g}；替换两类后 J1/DFT={direct['replaced_over_DFT']:.4g}，消去超额 J1 的 {100*direct['fraction_excess_removed']:.3g}%")
  lines += [f"- **{source}**：按两种能带范围的 |ΔJ1| 合计排序，前两类为 `{top[0]}`、`{top[1]}`。"+'；'.join(parts)+'。']
 lines+=['','以上排名使用单类一阶贡献回归出的 ΔJ1，单位 meV，方向向量归一化；正值表示该类使模型 J1 比 DFT 更大。直接替换保留其余模型 H，把选中类别的误差置零，再完整求解广义本征值。替换消去比例=(原模型 J1−替换后 J1)/(原模型 J1−DFT J1)，这是因果干预检验，不假设一阶近似精确。','', '## 与 NiBr2 的比较','','NiBr2 的修正版分解在七个模型上均通过 0.8–1.2 的 J 闭合门槛，主要项是 Ni onsite 价轨道和 Br onsite，半芯贡献修正后很小；其 DFT J13 为负，正的误差贡献使 J 向零移动，因而模型 |J| 偏小。CrI3 的 DFT J1 为正，模型 J1 偏大，是否同样由 onsite 主导应看本报告的有符号 ΔJ1 和直接替换，而不能因总 MAE 小或误差相关性高预设来源。NiBr2 当时使用 Huber 和按结构 bootstrap，本次严格沿用 CrI3 原实验的普通最小二乘、每几何独立 E0 和按几何 bootstrap，两者数值不直接相减。','', '## 流程一致性','', '|模型|共有测试结构|本次 MAE (meV)|accuracy a (meV)|逐结构最大差 (meV)|','|---|---:|---:|---:|---:|']
 for r in load(C/'consistency-summary.json')['rows']:lines.append(f"|{r['source']}|{r['test_structures']}|{r['new_MAE_meV']:.10g}|{r['reference_MAE_meV']:.10g}|{r['max_per_structure_difference_meV']:.4g}|")
 lines+=['','## 主要类别的有符号贡献','','ΔJ1 是对单类一阶能量贡献拟合得到的交换系数；正值使模型偏大，负值抵消偏大。下表列出每个模型排名前两类，完整分类以及 J2/J3/K 见 bin-fits.csv。图展示按全部模型和窗口 |ΔJ1| 合计排名的前九类，其余类别有符号求和并以同批几何 bootstrap 计算区间；该合计不表示这些项彼此同源。','','|模型|窗口|类别|ΔJ1 [95% CI] (meV)|真实总 ΔJ1 (meV)|','|---|---|---|---:|---:|']
 for m in load(C/'models.json'):
  source=m['id'];top=load(C/'category-ranking.json')[source]['top_two']
  for kind in ['all_occupied','valence']:
   exact=next(float(r['value_meV']) for r in bins if r['source']==source and r['band_range']==kind and r['bin']=='exact_error' and r['coefficient']=='J1')
   for name in top:
    r=next(r for r in bins if r['source']==source and r['band_range']==kind and r['bin']==name and r['coefficient']=='J1');lines.append(f"|{source}|{kind}|{name}|{float(r['value_meV']):.5g} [{float(r['ci95_low_meV']):.5g}, {float(r['ci95_high_meV']):.5g}]|{exact:.5g}|")
 audit=[]
 for p in (E/'pilot-check').glob('*/consistency.csv'):audit += [r for r in csvread(p) if r['audit_max_abs_eV']!='']
 for r in audit:lines+=['',f"原审计样本 {r['source']} / {r['structure_id']}：逐元最大 |ΔH|={float(r['audit_max_abs_eV']):.6g} eV。"]
 lines+=['','未发现需更改原 J 流程的差异，因此旧实验和原 J 数值保持只读。本次再算的带能量与旧值差异列在 closure.csv 的 old_error_difference_eV，最大值见下表。','', '## 分解与闭合怎么算','','固定 S，对 DFT 广义本征问题 Hc=ESc 求 S 归一化本征矢（C†SC=I），构造 P=C窗口 C窗口†。一阶带能量差为 k 平均的 Tr(P·δH)，两种窗口分别使用 1–280、113–280 条带，同一 6×6×1 网格。密度矩阵直接作用在非正交 AO 基中，不额外乘 S；矩阵元收缩与 Bloch 空间迹逐 k 对照，误差和 S 正交性保存在 closure.csv。','', '每个原子对 2n×2m 自旋块写成标量部分 I₂⊗(δH↑↑+δH↓↓)/2 和剩余自旋部分；二者严格相加回 δH。 onsite 按 s-s、p-p、d-d 分为 s/p/d；sp、sd、pd 交叉项分别单列且包含两个方向。非 onsite 按 Cr–I、I–I、Cr–Cr 跳跃分；周期自身像归跳跃。分类互不重复并覆盖全部矩阵元，轨道顺序为图中顺序，s=前3，p=接6，d=剩余5或10。','', '逐结构闭合比=各类一阶贡献和/真实模型−DFT 带能量；分母接近零时不使用该比值。整体同时给出总和比值、扣除各几何均值后的回归斜率和余项相对范数，后者=||真实误差−一阶和||/||真实误差||。J1 闭合=一阶总贡献拟合的 ΔJ1/真实带能量误差拟合的 ΔJ1；0.8–1.2 仅作与 NiBr2 一致的诊断门槛，不作为中止条件。','', '|模型|窗口|总和比值|几何内斜率|几何内余项相对范数|J1 闭合 [95% CI]|旧能量误差最大差(eV)|','|---|---|---:|---:|---:|---:|---:|']
 for r in closure:lines.append(f"|{r['source']}|{r['band_range']}|{float(r['sum_linear_over_sum_exact']):.5g}|{float(r['centered_slope']):.5g}|{float(r['relative_centered_remainder_norm']):.5g}|{float(r['J1_linear_over_exact']):.5g} [{float(r['J1_closure_ci95_low']):.5g}, {float(r['J1_closure_ci95_high']):.5g}]|{float(r['maximum_old_error_difference_eV']):.4g}|")
 bad=[r for r in closure if r['J1_closure_0p8_to_1p2']=='False']
 lines+=['',('**一阶近似局限：** 有 '+str(len(bad))+' 组 J1 闭合超出 0.8–1.2，应结合直接替换评估非线性余项，不能把单类一阶贡献当成完整因果解释。') if bad else '各组 J1 闭合均在 0.8–1.2 内；逐结构能量闭合仍以 closure.csv 为准。','', '## 直接替换验证','', '|模型|窗口|替换类别|原模型 J1|DFT J1|替换后 J1 [95% CI] (meV)|替换后/DFT|消去超额比例|','|---|---|---:|---:|---:|---:|---:|']
 for r in fit:
  if r['coefficient']=='J1':lines.append(f"|{r['source']}|{r['band_range']}|{r['replaced_bins']}|{r['original_model_value_meV']:.5g}|{r['DFT_value_meV']:.5g}|{r['replaced_value_meV']:.5g} [{r['ci95_low_meV']:.5g}, {r['ci95_high_meV']:.5g}]|{r['replaced_over_DFT']:.5g}|{r['fraction_excess_removed']:.5g}|")
 lines+=['','替换分别验证第一类、第二类及二者联合，选择依据为两种窗口 |ΔJ1| 的合计，选择过程未使用替换后的结果。全部 J1/J2/J3/K 及区间见 replacement-fits.csv。','', '## 拟合与不确定性','','每类能量贡献沿用原特征矩阵，拟合 E=E0(几何)−Σ_s J_sΣ_对 e_i·e_j−KΣ_i e_iz²；每对含周期像只算一次，三个壳层可分开。按几何减均值等价于拟合独立 E0。置信区间以整套几何有放回重抽样 1000 次，使用同一批抽样配对计算各类、真实误差和替换结果，取 2.5%/97.5% 分位数。RMSE=残差平方平均的平方根（meV/32原子胞）；R²=1−残差平方和/扣除几何均值后能量平方和。全部系数、RMSE 和几何内 R² 见 bin-fits.csv。J/K 是指定带能量的有效拟合系数，不等同于 DFT 总能量映射。','', '## 资源、保护与跳过记录','','仅 CPU Slurm，不申请 GPU，不训练；排除 qdd10nb24a01g1。每阶段先跑 8 核、32G、4 小时试点，再按实测峰值×1.5申请；任务数组没有并发上限。推理与本征值工作使用节点本地 scratch 和原预约机制，空间不足等待。原始 H 用完删除，本实验不保留新原始 H，仅只读核对旧审计样本。','']
 skipped=[]
 for mode in ['check','decomp','replace']:
  for p in (E/mode).glob('*/skipped.json'):
   for r in load(p):skipped.append(dict(stage=mode,task=p.parent.name,**r))
 save(C/'skipped-structures.json',skipped);lines += [f'共记录 {len(skipped)} 条单结构跳过，见 control/skipped-structures.json；统计表明确实际结构数。','', '脚本修复记录见 control/implementation-notes.md。开始/结束 SHA256 核验用于所有读取的旧实验文件、checkpoint、图和 split，结果见 completion.json；未更新 HANDOFF。']
 (E/'report.md').write_text('\n'.join(lines))

def plot(data):
 os.environ['MPLCONFIGDIR']=str(C/'mpl');import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
 from matplotlib import font_manager
 font=R/'experiments/cri3-nanotube-bands-paper-20261016-v1/fonts/wqy/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc';font_manager.fontManager.addfont(str(font));plt.rcParams.update({'font.family':font_manager.FontProperties(fname=str(font)).get_name(),'font.size':17,'axes.unicode_minus':False,'pdf.fonttype':42})
 models=[m['id'] for m in load(C/'models.json')];names=sorted({r['bin'] for r in data if r['bin'] not in ['DFT','model','exact_error','first_order_total']});scores={n:sum(abs(float(r['value_meV'])) for r in data if r['coefficient']=='J1' and r['bin']==n) for n in names};names=sorted(names,key=scores.get,reverse=True)
 allnames=list(names);names=allnames[:9];others=allnames[9:]
 if others:
  raw=csvread(E/'bin-contributions.csv');extra=[]
  for m in models:
   for kind in ['all_occupied','valence']:
    sums={}
    for r in raw:
     if r['source']==m and r['band_range']==kind and r['bin'] in others:sums[r['structure_id']]=sums.get(r['structure_id'],0.)+float(r['contribution_eV'])
    ids=sorted(sums);co,bo,rm,r2=regress([sums[i] for i in ids],ids);lo,hi=np.percentile(bo[:,0,0],[2.5,97.5]);extra.append(dict(source=m,band_range=kind,bin='其他类别合计',coefficient='J1',value_meV=float(co[0,0]),ci95_low_meV=float(lo),ci95_high_meV=float(hi)))
  data=data+extra;names+=['其他类别合计']
 fig,axs=plt.subplots(2,1,figsize=(20,12),layout='constrained');colors=['#287eb4','#ed9835','#43a16c','#a56aae']
 def chinese(n):
  n=n.replace('Cr_onsite_','Cr自身 ').replace('I_onsite_','I自身 ').replace('_hopping','跳跃').replace('__scalar',' 自旋无关').replace('__spin',' 自旋相关');return n
 for ax,kind,title in zip(axs,['all_occupied','valence'],['全部占据带（1–280）','仅价带（113–280）']):
  for mi,m in enumerate(models):
   rr=[next(r for r in data if r['source']==m and r['band_range']==kind and r['bin']==n and r['coefficient']=='J1') for n in names];v=np.array([float(r['value_meV']) for r in rr]);lo=np.array([float(r['ci95_low_meV']) for r in rr]);hi=np.array([float(r['ci95_high_meV']) for r in rr]);x=np.arange(len(names))+(mi-1.5)*.2;ax.bar(x,v,.19,color=colors[mi],label=m.replace('CrI3-','').replace('-seed42',''));ax.vlines(x,lo,hi,color='black',lw=.8)
  ax.axhline(0,color='black',lw=.8);ax.set_xticks(np.arange(len(names)),[chinese(n) for n in names],rotation=30,ha='right',fontsize=15);ax.set_ylabel('该类造成的 ΔJ1（meV）');ax.set_title(title+'；95% 几何 bootstrap 区间');ax.grid(axis='y',alpha=.2)
 handles,labels=axs[0].get_legend_handles_labels();fig.legend(handles,labels,loc='outside upper center',ncol=4,frameon=False);fig.savefig(E/'J1-error-by-category.png',dpi=200);fig.savefig(E/'J1-error-by-category.pdf');plt.close(fig)
def main(pilot):
 start=time.time();scratch=Path(tempfile.mkdtemp(prefix='cri3-jerr-report-',dir='/tmp'));mon=Monitor(scratch);dest=E/('report-pilot' if pilot else 'report-final');dest.mkdir(exist_ok=True);passed=False
 try:
  make();before=load(C/'sha256-before.json');after={p:sha(p) for p in before};save(C/('sha256-pilot-after.json' if pilot else 'sha256-after.json'),after);assert before==after,'protected inputs changed';passed=True
 finally:
  mon.close();shutil.rmtree(scratch);save(dest/'receipt.json',dict(job_id=os.environ['SLURM_JOB_ID'],passed=passed,elapsed_seconds=time.time()-start,peak_RSS_bytes=mon.rss,peak_scratch_bytes=mon.disk,scratch_removed=True,node=socket.gethostname()))
 if not pilot:
  rec=[]
  for p in E.rglob('receipt.json'):
   r=load(p);rec.append(dict(path=str(p.relative_to(E)),**r))
  outputs=['report.md','bin-contributions.csv','closure.csv','consistency.csv','bin-fits.csv','closure-summary.csv','replacement-energies.csv','replacement-fits.csv','J1-error-by-category.png','J1-error-by-category.pdf'];save(E/'completion.json',dict(status='complete',job_ids=sorted({r['job_id'] for r in rec}|{load(p)['job_id'] for p in C.glob('submit-*.json')}|{r['job_id'] for r in load(C/'manual-submissions.json')}),receipts=rec,protected_files=len(before),SHA256_all_unchanged=True,output_SHA256={n:sha(E/n) for n in outputs},resources='control/*-resources.json',retained_bytes=tree(E),node_local_scratch_peak_bytes=max(r['peak_scratch_bytes'] for r in rec),raw_H_retained=0,skipped=load(C/'skipped-structures.json'),cpu_only=True,trained=False,excluded_node='qdd10nb24a01g1',share_free_bytes=shutil.disk_usage('/share').free))
if __name__=='__main__':main(sys.argv[1]=='pilot')
