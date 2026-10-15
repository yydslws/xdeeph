def finish(allrows):
 import matplotlib
 matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 from matplotlib.font_manager import FontProperties,fontManager
 font=R/'control/energy-validation-20261009-v1/fonts/NotoSansCJKsc-Regular.otf';fontManager.addfont(str(font));fp=FontProperties(fname=str(font));plt.rcParams.update({'font.family':fp.get_name(),'font.size':20,'axes.unicode_minus':False,'pdf.fonttype':42})
 cycl=[r for r in allrows if r['task']['plane']=='cycloidal'];zero={(r['model'],r['task']['direction']):r['energy']['energy_meV_per_Ni'] for r in cycl if Fraction(r['task']['fraction'])==0};rows=[]
 for r in cycl:
  t=r['task'];rel=r['energy']['energy_meV_per_Ni']-zero[r['model'],t['direction']];r['relative_energy_meV_per_Ni']=rel
  rows.append(dict(model=r['model'],direction=t['direction'],fraction=t['fraction'],q_primitive_fractional=json.dumps(t['q_fractional']),q_cartesian_per_A=json.dumps(r['q_cartesian_per_A']),supercell=json.dumps(t['matrix']),atoms=t['atoms'],Ni=r['energy']['Ni'],primitive_k_grid=json.dumps(r['sampling']['primitive_grid']),folded_k_count=r['sampling']['folded_k_count'],energy_meV_per_Ni=r['energy']['energy_meV_per_Ni'],relative_energy_meV_per_Ni=rel,period_lattice_constants=r['period_lattice_constants'],stage=t['stage'],plane=t['plane']))
 def csvout(path,values):
  if not values:return
  with Path(path).open('w',newline='') as f:
   writer=csv.DictWriter(f,fieldnames=list(values[0]));writer.writeheader();writer.writerows(values)
 csvout(E/'E-q.csv',rows)
 plat=np.array(load(w.geo.OLD/'preflight.json')['primitive_lattice_A']);vectors=np.array([[i,j,0]@plat for i in range(-3,4) for j in range(-3,4) if (i,j)!=(0,0)]);radii=np.linalg.norm(vectors,axis=1);shells=[];last=0
 for n in range(3):
  radius=min(x for x in radii if x>last+.01);shells.append(vectors[abs(radii-radius)<.01]);last=radius
 assert all(len(v)==6 for v in shells)
 save(C/'exchange-shells.json',dict(vectors_A=[v.tolist() for v in shells],moment_muB=1.3833400011062622,formula='DeltaE_meV_per_Ni=-S^2*sum_n(J_n_meV_per_muB2*sum_all_6_delta(cos(q.dot(delta))-1))',legacy_conversion='J_undirected_eV_per_muB2=2*J_formula_meV_per_muB2/1000',DFT_J13_legacy=-.094167))
 fitrows=[];minima=[];residuals=[];normrows=[];planechecks=[]
 train=list(csv.DictReader((R/'experiments/supercell-size-test-20261015-v1/C-norm-statistics.csv').open()))
 for m in w.MODELS:
  mid=m['id'];rr=[r for r in cycl if r['model']==mid];qq=np.array([r['q_cartesian_per_A'] for r in rr]);X=-1.3833400011062622**2*np.column_stack([np.cos(qq@v.T).sum(axis=1)-len(v) for v in shells]);y=np.array([r['relative_energy_meV_per_Ni'] for r in rr]);j,_,rank,singular=np.linalg.lstsq(X,y,rcond=None);assert rank==3;residual=y-X@j
  fitrows.append(dict(model=mid,J1_meV_per_muB2=float(j[0]),J2_meV_per_muB2=float(j[1]),J3_meV_per_muB2=float(j[2]),J1_plus_J3_meV_per_muB2=float(j[0]+j[2]),J13_legacy_eV_per_muB2=float(2*(j[0]+j[2])/1000),DFT_J13_legacy_eV_per_muB2=-.094167,J13_ratio_to_DFT=float(2*(j[0]+j[2])/1000/(-.094167)),residual_RMSE_meV_per_Ni=float(np.sqrt(np.mean(residual**2))),residual_max_abs_meV_per_Ni=float(abs(residual).max()),fit_rank=int(rank),condition_number=float(singular[0]/singular[-1]),points=len(rr),S_muB=1.3833400011062622))
  for r,pred,err in zip(rr,X@j,residual):residuals.append(dict(model=mid,direction=r['task']['direction'],fraction=r['task']['fraction'],relative_energy_meV_per_Ni=r['relative_energy_meV_per_Ni'],fit_meV_per_Ni=float(pred),residual_meV_per_Ni=float(err)))
  best=min(rr,key=lambda r:r['relative_energy_meV_per_Ni']);minima.append(best)
  for stat in best['norms'][0]:
   tr=next(r for r in train if r['model']==mid and r['layer']==stat['path'] and r['time_reversal_group']==stat['sector']);effective=stat['effective_reference_S_per_row'];lo,hi=float(tr['S_per_row_min']),float(tr['S_per_row_max']);normrows.append(dict(model=mid,direction=best['task']['direction'],fraction=best['task']['fraction'],layer=stat['path'],sector=stat['sector'],raw_S_per_row=stat['S_per_row'],effective_corrected_S_per_reference_row=effective,training_min=lo,training_median=float(tr['S_per_row_median']),training_max=hi,in_training_range=lo<=effective<=hi,real_rows=stat['real_rows'],rows=stat['rows']))
  for r in allrows:
   if r['model']!=mid or r['task']['plane']!='proper_screw':continue
   ref=next(a for a in rr if a['task']['direction']==r['task']['direction'] and a['task']['fraction']==r['task']['fraction']);delta=r['energy']['energy_meV_per_Ni']-ref['energy']['energy_meV_per_Ni'];planechecks.append(dict(model=mid,direction=r['task']['direction'],fraction=r['task']['fraction'],cycloidal_meV_per_Ni=ref['energy']['energy_meV_per_Ni'],proper_screw_meV_per_Ni=r['energy']['energy_meV_per_Ni'],plane_difference_meV_per_Ni=delta))
  fig,ax=plt.subplots(figsize=(12.8,7.2))
  for direction,label in [('GM','Γ–M 方向'),('GK','Γ–K 方向')]:
   vals=sorted([r for r in rr if r['task']['direction']==direction],key=lambda r:Fraction(r['task']['fraction']));end=.5 if direction=='GM' else 1/3;ax.plot([float(Fraction(r['task']['fraction']))/end for r in vals],[r['relative_energy_meV_per_Ni'] for r in vals],marker='o',markersize=5,linewidth=2.5,label=label)
  ax.axhline(0,color='gray',linewidth=.8);ax.set_xlabel('波矢占该方向布里渊区边界的比例');ax.set_ylabel('相对铁磁态的占据带能量\n（毫电子伏／镍原子）');ax.set_title(mid);ax.legend();ax.grid(alpha=.2);fig.tight_layout();fig.savefig(E/(mid+'-E-q.png'),dpi=200);fig.savefig(E/(mid+'-E-q.pdf'));plt.close(fig)
 csvout(E/'fit.csv',fitrows);csvout(E/'fit-residuals.csv',residuals);csvout(E/'minimum-norm-statistics.csv',normrows);csvout(E/'spiral-plane.csv',planechecks)
 checks=load(E/'checks.json');checks['k_convergence']=[dict(model=r['model'],direction=r['task']['direction'],fraction=r['task']['fraction'],**r['k_convergence']) for r in allrows if r.get('k_convergence')];checks['spiral_plane']=planechecks;checks['norm_range']=normrows;checks['formal_completed']=True;save(E/'checks.json',checks)
 preservation=w.protect_after();assert preservation['unchanged'];pilot=load(E/'completion.json');jobs=[load(C/(stage+'-submission.json')) for stage in ['coarse','refined']];peak=max([pilot['peak_local_bytes']]+[r['peak_local_bytes'] for r in allrows]);completion=dict(status='complete',pilot=pilot,submissions=jobs,job_ids=[pilot['job_id']]+[x for j in jobs for x in [j['array_job'],j['collect_job']]],aggregate_job_id=os.environ['SLURM_JOB_ID'],cpu_only=True,training=False,elapsed_task_seconds=sum(r['elapsed_seconds'] for r in allrows),pilot_elapsed_seconds=pilot['elapsed_seconds'],peak_local_bytes=peak,peak_process_tree_rss_bytes=max(r['peak_process_tree_rss_bytes'] for r in allrows),all_task_scratch_deleted=all(r['scratch_deleted'] for r in allrows),sha256=preservation,share_retained_bytes=w.tree_bytes(E),share_free_bytes=shutil.disk_usage('/share').free,completed_tasks=len(allrows),audit_structures_retained=1)
 save(E/'completion.json',completion)
 lines=['# 结论','', '以下最低波矢是两个方向及局部加密后的已计算点中的最低值，不是连续波矢上的严格全局最小值。螺旋周期按λ=2π/|q|计算，再除以原胞面内晶格常数|a₁|；铁磁态的周期为无穷。能量降低量为E(0)−E(q)，单位meV/Ni。','', '|模型|方向|原胞倒易分数波矢|周期（晶格常数）|相对铁磁态能量（meV/Ni）|','|---|---|---|---:|---:|']
 for r in minima:lines.append(f'|{r["model"]}|{r["task"]["direction"]}|{r["task"]["q_fractional"]}|{r["period_lattice_constants"] if r["period_lattice_constants"] is not None else "∞"}|{r["relative_energy_meV_per_Ni"]:.10g}|')
 lines += ['', '**没有DFT螺旋对照；训练数据分不开第一、第三近邻。** 训练仅用3×3胞，第一、第三近邻是同一原子的不同周期像，方向从未独立。因此下面独立J1/J3及最低螺旋波矢属于模型外推，不能视为已验证的DFT物理结论。这里的能量是占据带本征值和，不是包含全部DFT项的磁性总能量。','', '## 能量与结构定义','', '每个k点占据32×Ni数条spinor能带，求本征值之和，在k点平均、除以Ni数，再从eV乘1000得到meV/Ni。E(q)−E(0)在同一模型、同一扫描方向的铁磁参考上计算。Γ–M采用倒易分数坐标(s,0)，0≤s≤1/2；Γ–K采用(2t,−t)，0≤t≤1/3。两个方向的铁磁参考分别沿其q→0的面内方向。所有实际波矢、超胞矩阵、原胞采样密度见E-q.csv。','', '螺旋为cos(q·r)e1+sin(q·r)e3，e1沿面内q，e3为原胞面法向；Ni模长固定1.3833400011062622 μB。通过Br检查后Br设零。既约分数p/d分别用[[d,0],[0,1]]及[[1,2],[0,d]]的最小超胞，行列式d≤36，至多108原子。按7.5 Å枚举邻居、用原3×3 DFT边的几何集合过滤，overlap按几何复制。','', '## 交换常数与残差','', '两个方向全部摆线点联合做无截距最小二乘：ΔE=−S²ΣₙJₙΣδ[cos(q·δ)−1]，每壳取全部6个向量，S=1.3833400011062622 μB。正J偏好平行。下表J按此全有向壳层公式给出，单位meV/μB²。旧analyze.py按无向键计数，比较时J旧约定(eV/μB²)=2×J本表/1000；DFT J13沿用给定−0.094167，不能把两种计数直接相除。残差为每个点实际ΔE减拟合ΔE的均方根，单位meV/Ni。','', '|模型|J1|J2|J3|J1+J3|转换为旧约定J13|与DFT J13之比|拟合残差均方根|','|---|---:|---:|---:|---:|---:|---:|---:|']
 for r in fitrows:lines.append('|'+r['model']+'|'+ '|'.join(f'{r[k]:.9g}' for k in ['J1_meV_per_muB2','J2_meV_per_muB2','J3_meV_per_muB2','J1_plus_J3_meV_per_muB2','J13_legacy_eV_per_muB2','J13_ratio_to_DFT','residual_RMSE_meV_per_Ni'])+'|')
 lines += ['', '独立J1/J3只描述这批模型螺旋点的有效参数；有磁各向异性或非海森堡项时，残差反映这三壳双线性形式不能表达的变化。逐点残差见fit-residuals.csv。','', '## 三项一致性检查','', '所有比较都将同一12×12原胞网格严格折叠。铁磁3×3、6×1、4×1分别为4×4、2×12、3×12；q=(1/3,0)的3×3正式不注入路径、3×1及6×1校正路径分别用4×4、4×12、2×12。阈值均为1e-4 meV/Ni。','']
 for r in checks['consistency']:lines.append(f'- {r["model"]} 检查{r["test"]}：{r.get("maximum_difference_meV_per_Ni",r.get("difference_meV_per_Ni")):.8g} meV/Ni，通过={r["passed"]}。')
 lines += ['', '## 波矢积分与螺旋面','', '正式网格由每个原胞方向至少12点的等权网格折叠并去重，折叠重数均相等。每模型每方向在三个波矢将线性k密度加倍，检查能量变化绝对值<0.01 meV/Ni；此采样误差与模型超胞误差分开验证。']
 for m in w.MODELS:
  vals=[abs(r['difference_meV_per_Ni']) for r in checks['k_convergence'] if r['model']==m['id']];lines.append(f'- {m["id"]}：加密k点最大变化{max(vals):.8g} meV/Ni。')
 lines += ['', '在每方向三个波矢将螺旋面从(q,e3)改为(q的面内垂线,e3)，后者的磁矩转动平面垂直于q。下面是换面能量减摆线能量，单位meV/Ni；这测量模型对螺旋面方向的能量响应，不等于已由DFT验证的磁各向异性常数。','', '|模型|方向|分数参数|换面能量差（meV/Ni）|','|---|---|---|---:|']
 for r in planechecks:lines.append(f'|{r["model"]}|{r["direction"]}|{r["fraction"]}|{r["plane_difference_meV_per_Ni"]:.9g}|')
 lines += ['', '## 最低态归一化统计','', '逐层S是各不可约表示通道平方和按2l+1归一、再按E/O组的表示块数平均。比较新校正的有效参考统计(Qreal/c_real+Qpad_ref)/1053与训练3×3的S/行数分布；原始超胞S/实际行数也一并保存，避免混淆。Qpad_ref为每模型16个原验证结构、batch_size=1的算术平均。训练范围来自指定C-norm-statistics.csv；这是验证结构分布的经验范围，不是理论外推保证。','']
 for m in w.MODELS:
  vals=[r for r in normrows if r['model']==m['id']];outside=[r['layer'].split('/')[-3]+'/'+r['sector'] for r in vals if not r['in_training_range']];lines.append(f'- {m["id"]}：{len(vals)-len(outside)}/{len(vals)}项在经验范围；范围外：{outside}。')
 lines += ['', '## 曲线','']
 for m in w.MODELS:lines += [f'![{m["id"]}]({m["id"]}-E-q.png)','']
 lines += ['## 执行、存储与保护','',f'CPU试点及正式Slurm作业号见completion.json。正式资源按试点实测峰值×1.5申请，数组没有并发上限，排除qdd10nb24a01g1；未申请或使用GPU，未训练、未做DFT。节点本地scratch按共享Reservation协议预约，空间不足等待；原始Hamiltonian计算完成后删除，只保留一个结构的审计输出。全部本任务scratch删除={completion["all_task_scratch_deleted"]}，单任务本地空间峰值{peak/2**30:.4g}GiB。','',f'结束SHA256：{preservation["file_count"]}个保护文件全部一致；两个旧实验目录无新增文件。旧模型、checkpoint、图、split和HANDOFF未修改。新增/share文件约{completion["share_retained_bytes"]/2**30:.4g}GiB，剩余空间{completion["share_free_bytes"]/2**30:.4g}GiB。失败试点尝试及修复记录保留于control/submissions.json，不计作科学检查失败。']
 (E/'report.md').write_text('\n'.join(lines)+'\n')
 completion['report_sha256']=sha(E/'report.md');completion['share_retained_bytes']=w.tree_bytes(E);save(E/'completion.json',completion)
