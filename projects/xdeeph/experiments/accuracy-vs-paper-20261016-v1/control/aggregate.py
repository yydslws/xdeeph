from workflow import *
import re,datetime
receipts=[];missing=[];rawrows=[];variants=[];checks=[]
for m in MODELS:
 dest=E/'tasks'/m['id'];p=dest/'completion.json'
 if not p.exists() or load(p)['status']!='done':missing.append(m['id']);continue
 rec=load(p);receipts.append(rec)
 with (dest/'per-structure.csv').open() as f:rows=list(csv.DictReader(f))
 assert [x['structure_id'] for x in rows]==m['test_ids']
 for r in rows:
  for k in r:
   if k not in ['material','model','structure_id']:r[k]=float(r[k])
 rawrows+=rows;paper={'NiBr2':.56,'CrI3':.36}[m['material']]
 definitions=[('a_valid_complex','valid_abs_sum_eV',lambda r:r['valid_n']),('b_valid_real_imag','valid_ri_sum_eV',lambda r:2*r['valid_n']),('c_valid_plus_zero_padding_complex','valid_abs_sum_eV',lambda r:r['valid_n']+r['padding_n']),('c_valid_plus_zero_padding_real_imag','valid_ri_sum_eV',lambda r:2*(r['valid_n']+r['padding_n'])),('physical_all_complex','physical_abs_sum_eV',lambda r:r['physical_n']),('physical_all_real_imag','physical_ri_sum_eV',lambda r:2*r['physical_n']),('padded_all_complex','physical_abs_sum_eV',lambda r:r['padded_n']),('padded_all_real_imag','physical_ri_sum_eV',lambda r:2*r['padded_n'])]
 values={}
 for name,key,den in definitions:
  for avg in ['structure_mean','element_pool']:
   value=(sum(r[key]/den(r) for r in rows)/len(rows) if avg=='structure_mean' else sum(r[key] for r in rows)/sum(den(r) for r in rows))*1000
   values[(name,avg)]=value;variants.append(dict(material=m['material'],model=m['id'],algorithm=name,aggregation=avg,MAE_meV=value,paper_MAE_meV=paper,paper_over_ours=paper/value,structures=len(rows),status='computed'))
 for avg in ['structure_mean','element_pool']:
  a=values[('a_valid_complex',avg)];b=values[('b_valid_real_imag',avg)];assert a/2-1e-12<=b<=a/2**.5+1e-12
  assert values[('c_valid_plus_zero_padding_complex',avg)]<=a+1e-12
 checks.append(dict(model=m['id'],structures=len(rows),valid_count_min=min(r['valid_n'] for r in rows),valid_count_max=max(r['valid_n'] for r in rows),excluded_physical_n=sum(r['excluded_physical_n'] for r in rows),padding_n=sum(r['padding_n'] for r in rows),padded_label_nonzero=sum(r['padded_label_nonzero'] for r in rows),a_min_meV=min(r['valid_abs_sum_eV']/r['valid_n']*1000 for r in rows),a_max_meV=max(r['valid_abs_sum_eV']/r['valid_n']*1000 for r in rows)))
 variants.append(dict(material=m['material'],model=m['id'],algorithm='e_paper_exact_not_specified',aggregation='not_specified',MAE_meV='',paper_MAE_meV=paper,paper_over_ours='',structures=len(rows),status='补充材料里没有可复现的精确定义，不能计算'))
if variants:csvout(E/'mae-variants.csv',variants)
if rawrows:csvout(E/'per-structure.csv',rawrows)
save(C/'metric-checks.json',checks)
v=verify();save(C/'sha256-after.json',v);assert v['passed'],v['changed']
# Preserve Slurm accounting as a receipt; do not alter any job.
ids=sorted(set(x['job_id'] for x in receipts));accounting=''
if ids:
 result=subprocess.run(['sacct','-j',','.join(ids),'--units=M','--format=JobID,JobName%50,State,ElapsedRaw,AllocCPUS,ReqMem,MaxRSS,NodeList%30,ExitCode','-P'],text=True,capture_output=True);accounting=result.stdout+result.stderr;(C/'slurm-accounting.txt').write_text(accounting)
 for job in ids:
  result=subprocess.run(['scontrol','show','job',job],text=True,capture_output=True);(C/('job-'+job+'.txt')).write_text(result.stdout+result.stderr)
code={str(p.relative_to(E)):sha(p) for p in C.glob('*.py')};save(C/'code-receipt.json',code)
paper_file=E/'paper-si/43588_2023_424_MOESM1_ESM.pdf';paper_receipt=load(E/'paper-si/download.json');assert sha(paper_file)==paper_receipt['sha256']
audit_checks=[]
for p in (E/'audit').rglob('hamiltonian_pred.h5'):
 receipt=load(p.parent/'receipt.json');actual=sha(p);assert actual==receipt['sha256'];audit_checks.append(dict(path=str(p.relative_to(E)),passed=True,sha256=actual))
completion=dict(status='complete' if not missing else 'incomplete',generated_at=datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat(),job_ids=ids,aggregate_job_id=os.environ.get('SLURM_JOB_ID'),tasks=receipts,missing_models=missing,total_task_elapsed_seconds=sum(x['elapsed_seconds'] for x in receipts),sha256=dict(passed=v['passed'],files=v['files'],changed=v['changed'],before='control/sha256-before.json',after='control/sha256-after.json'),paper_download=paper_receipt,paper_sha256_passed=True,audit_sha256=audit_checks,raw_audit_files=[str(p.relative_to(E)) for p in (E/'audit').rglob('*.h5')],all_task_raw_scratch_deleted=all(r['raw_scratch_deleted'] for r in receipts),share_bytes_before_final=tree_bytes(E))
assert len(completion['raw_audit_files'])<=1;completion['orchestration']={name:load(C/(name+'-submission.json')) for name in ['pilot','dispatch','aggregate'] if (C/(name+'-submission.json')).exists()}
completion['formal_resources']=load(C/'formal-resources.json') if (C/'formal-resources.json').exists() else {}
completion['pilot_memory']=load(C/'pilot-memory.json') if (C/'pilot-memory.json').exists() else {}
save(E/'completion.json',completion)
settings=[]
for m in MODELS:
 cfg=m['train_config'];adv=cfg['model']['advanced'];sched=cfg['process']['train']['scheduler'];log=Path(m['train_log']).read_text(errors='replace');epochs=[int(x) for x in re.findall(r'\[train\] Epoch (\d+)',log)];lmax=max(map(int,re.findall(r'x(\d+)[eo]',adv['net_irreps'])));s=m['split_counts']
 settings.append(dict(model=m['id'],params=m['params_size'],blocks=adv['num_blocks'],feature_lmax=lmax,basis_rmax_A=adv['basis_rmax'],gaussian_basis_rmax_A=adv['gaussian_basis_rmax'],third_center_rcut_A=cfg['data']['dataloader']['third_center_rcut'],initial_lr=cfg['process']['train']['optimizer']['init_learning_rate'],optimizer=cfg['process']['train']['optimizer']['type'],warmup_steps=sched['wcd_warmup_steps'],decay_steps=sched['wcd_decay_steps'],warmup_init_scale=sched['wcd_init_scale'],end_scale=sched['wcd_end_scale'],completed_epochs=len(set(epochs)),completed_final_epoch=max(epochs),checkpoint_epoch=m['epoch'],configured_max_epoch=cfg['process']['train']['max_epoch'],batch_size=cfg['data']['dataloader']['batch_size'],train=s['train'],validate=s['validate'],test=s['test'],train_precision=cfg['system']['float_type'],parameter_source=str(Path(m['source'])/'variables.json'),config_source=str(Path(m['source'])/'train.toml'),log_source=m['train_log']))
csvout(E/'settings.csv',settings)
get=lambda mid,alg,agg:next(x for x in variants if x['model']==mid and x['algorithm']==alg and x['aggregation']==agg)
if not missing:
 aa=[x for x in variants if x['algorithm']=='a_valid_complex' and x['aggregation']=='structure_mean'];ratios=[x['paper_over_ours'] for x in aa];conclusion=f'结论：在本次完整测试集上，差距主要体现为当前模型预测误差更低，已检验的复数处理、补零和平均权重差异不能解释 {min(ratios):.2f}–{max(ratios):.2f} 倍差距；但已读取的论文正文和补充材料未给出足够精确的 MAE 定义与逐样本 split，尚不能证明在完全相同的论文评测协议下也提升同样倍数。'
else:conclusion='结论：计算尚未全部完成，不能对全部八个模型下结论。缺失模型：'+', '.join(missing)+'。下表只列完成且核验通过的实测结果。'
text=conclusion+'\n\nMAE（平均绝对误差）是预测 Hamiltonian 与 DFT 标签的逐元素绝对差均值；eV 乘1000得到 meV，复数处理和纳入元素范围在下文逐一明确。“论文/我们”倍数是论文 test MAE 除以本次 test MAE，越大仅表示两数差距越大。参数量表示可学习标量的数量；球谐最高阶 lmax 表示纳入的最大角动量表示阶数。\n\n本实验只做 CPU、fp64、batch_size=1 推理，无训练。每个模型使用自己的固定 test split，NiBr2 100 个、CrI3 196 个；四个同材料模型各自 split 的集合是否相同见下文。论文验证集误差与我们的验证集误差不是本报告的比较对象：下面统一比较论文 test 均值与我们重测的 test 均值。\n\n'
text+='## 论文证据\n\n'+(E/'paper-si/findings.md').read_text()+'\n\n'
download=load(E/'paper-si/download.json');text+=f"补充材料收据：登录节点 `{download['node']}` 下载，{download['bytes']:,} 字节，SHA256 `{download['sha256']}`。原始网址：{download['url']}。正文网址：https://www.nature.com/articles/s43588-023-00424-3 。本地保存 PDF、正文 HTML、逐页提取文字与图页渲染，便于复查。\n\n"
text+='## 指标定义与实测误差\n\nMAE（平均绝对误差）是预测 Hamiltonian 与图内 DFT 标签之间的绝对差之和除以元素数；eV 乘 1000 转为 meV。所有变体使用同一批原始预测、原版厄米后处理（target_symmetrize=true），不重新训练、不改网络归一化，不因算法不同重新推理。只统计输入图已有 edge_key 原子对，不虚构图外零块。\n\na（当前算法，复用 bs4-model-fix-check 的写法）：将图标签从四个自旋块还原为物理矩阵，在 shape_mask & mask 有效监督元素上算 |Hpred−HDFT|=sqrt(ΔRe²+ΔIm²)，每个复数算一个元素。只计算存在的原子对块，排除轨道补零；“先结构后平均”给每个结构同样权重，“矩阵元合并”用总绝对差除以总有效元素数。\n\nb：在相同有效元素上算 (Σ|ΔRe|+Σ|ΔIm|)/(2N)，实部、虚部各算一个数，零值分量也计入分母。数学上 b/a 在 [1/2, 1/√2] 内，改用这种定义只会让我们的数值更小，不能把我们的低 MAE 放大到论文值。\n\nc：保持 a 的有效监督集合，另外把每个已有块补到 common_orbital_num 的轨道补零位置计入分母；补零预测和标签都为 0，故分子不变，分母 N+Npadding。HDF5 本来只保存物理块，这里显式零扩展，不能将此数值说成网络对未保存 padding 通道的原始误差。另列 physical_all（所有物理矩阵元，包含未监督位置）及 padded_all（所有物理矩阵元再补零）作口径核查；实虚拆分同理。CSV 保留全部 8 种集合/复数口径 × 2 种聚合，另给 e 缺失标记。\n\nd：两种聚合都在表中列出；结构平均为 S⁻¹Σs(Σe error/Ns)，矩阵元合并为 ΣsΣe error/Σs Ns。e（论文精确算法）：补充材料里没有足够定义，不能猜；留空，不将 a 或 b 冒称论文算法。\n\n“论文/我们”用论文 test MAE 0.56 或 0.36 meV 除以同一行我们的 test MAE，仅表示数值比例；不包含未公开协议差异的校正。每格写“MAE meV / 倍数”。\n\n'
text+='| 材料 | 模型 | 聚合 | a 有效复数 | b 实虚分开 | c 有效+补零 | 论文 meV |\n|---|---|---|---:|---:|---:|---:|\n'
for m in MODELS:
 if m['id'] in missing:continue
 for avg,lab in [('structure_mean','先结构后平均'),('element_pool','矩阵元合并')]:
  vv=[get(m['id'],a,avg) for a in ['a_valid_complex','b_valid_real_imag','c_valid_plus_zero_padding_complex']];text+=f"| {m['material']} | {m['id']} | {lab} | "+' | '.join(f"{x['MAE_meV']:.8f} / {x['paper_over_ours']:.2f}×" for x in vv)+f" | {vv[0]['paper_MAE_meV']:.2f} |\n"
text+='\n补充口径（同一预测，每格仍为 meV / 论文倍数）：\n\n| 模型 | 聚合 | c 实虚+补零 | 所有物理复数 | 所有物理实虚 | 全补零复数 | 全补零实虚 |\n|---|---|---:|---:|---:|---:|---:|\n'
for m in MODELS:
 if m['id'] in missing:continue
 for avg,lab in [('structure_mean','结构'),('element_pool','元素')]:
  vv=[get(m['id'],a,avg) for a in ['c_valid_plus_zero_padding_real_imag','physical_all_complex','physical_all_real_imag','padded_all_complex','padded_all_real_imag']];text+='| '+m['id']+' | '+lab+' | '+' | '.join(f"{x['MAE_meV']:.8f} / {x['paper_over_ours']:.2f}×" for x in vv)+' |\n'
text+='\n各模型的有效元素数范围、补零数量及 mask 排除数量保存在 control/metric-checks.json；逐结构的分子和分母保存在 per-structure.csv，可独立复算所有平均。\n\n'
for mat in ['NiBr2','CrI3']:
 ms=[m for m in MODELS if m['material']==mat];same=all(set(m['test_ids'])==set(ms[0]['test_ids']) for m in ms);text+=f"{mat} 四个模型的 test ID 集合一致：{same}；每个模型均检查 test 与 train/validate 无交集。该检查只针对我们自己的 split，不能据此断言与论文作者的划分一致。\n\n"
if checks:
 text+='有效元素数核对：'+'；'.join(f"{c['model']} 每结构 {int(c['valid_count_min']):,}–{int(c['valid_count_max']):,} 个，未监督物理元素合计 {int(c['excluded_physical_n']):,}" for c in checks)+'。\n\n'
text+='## 设置对比\n\n参数量是 variables.json 中记录的 params_size（可学习标量参数总数），论文数值取补充表 3；不能用 checkpoint 文件字节数当参数量。我们的 num_blocks 与论文 vertex/edge/magnetic moment layers 属于不同架构计数，分别保留原名；lmax 为配置特征的最高球谐表示阶数。训练轮数区分日志实际最后 epoch、所选最佳 checkpoint epoch 和配置 max_epoch，不能把预算上限当成实际训练量。\n\n'
text+='| 设置 | 论文 NiBr2 | 论文 CrI3 | 我们 NiBr2 | 我们 CrI3 |\n|---|---|---|---|---|\n'
text+='| 参数量 | 2,125,259 | 2,126,632 | 15,207,528–15,327,336 | 22,426,218–22,601,322 |\n| 层数 | 3 vertex + 3 edge + 3 magnetic（正文） | 同左 | num_blocks=3 | num_blocks=5 |\n| 最高球谐阶数 | lmax=4（正文） | lmax=4（正文） | 特征 lmax=5 | 特征 lmax=5 |\n| 截断半径 | 补充材料里没有；正文未明确网络数值 | 同左 | basis_rmax=7.5 Å；Gaussian=7.2 Å；third_center=6 Å | 同左 |\n| 初始学习率 | 0.002（正文） | 0.002（正文） | 0.00025 | 0.0005 |\n| 学习率调度 | loss 连续120 epochs不降则乘0.5（正文） | 同左 | warmup_cosine_decay | warmup_cosine_decay |\n| 训练轮数 | 补充材料里没有；正文也未给总轮数 | 同左 | short 最后144/best143；long 最后661/best661 | short 最后74/best74；long 最后338/best338 |\n| batch size | 1（正文；SI表2效率测试同为1） | 1 | 1 | 1 |\n| train/validation/test | 300/100/100 | 588/196/196 | 300/100/100 | 588/196/196 |\n| 训练精度 | 补充材料里没有；正文也未说明 | 同左 | fp32 | fp32 |\n| 本次推理精度 | 未说明（论文） | 未说明（论文） | CPU fp64 | CPU fp64 |\n| 训练目标 | MSE（正文） | MSE（正文） | MAE，Muon 优化器 | MAE，Muon 优化器 |\n\n'
text+='我们的短预算 warmup=1000 steps、decay=44000 steps；长预算 warmup=4000、decay=202000；wcd_init_scale=0.01、wcd_end_scale=0.0001、min_learning_rate_scale=0.001，按配置原名保留。step 指优化器更新次数，epoch 指遍历训练集一轮，两者不能直接互换。Gaussian 和 Bessel 使用不同径向基；参数详见 settings.csv 与各源模型 train.toml。我们的 cutoff 配置分别控制径向基与 third-center 范围，不能直接认作与论文未公开的网络半径相同。\n\n'
text+='| 正式模型 | 参数量 | 实际最后 epoch | best epoch | 配置 max_epoch |\n|---|---:|---:|---:|---:|\n'
for s in settings:text+=f"| {s['model']} | {s['params']:,} | {s['completed_final_epoch']} | {s['checkpoint_epoch']} | {s['configured_max_epoch']} |\n"
text+='\n## 如何解释差距\n\n已枚举的定义差异都不足以把当前误差放大到论文：实虚分开和纳入零补位会降低数值；结构权重的实际影响可由两行聚合直接比较。我们的网络约为论文的 NiBr2 7.16–7.21 倍、CrI3 10.55–10.63 倍参数，最高特征阶数更高，优化器、损失和调度也不同；long 模型在同材料固定 test 上相对 short 的改善可支持当前训练方案确有更低预测误差。容量或某个训练设置各自贡献了多少，不能从本次无训练观察中做因果拆分。\n\n严格的“比论文模型更准”仍有边界：未取得论文的评测实现、原始逐结构预测和逐样本 split；相同材料、样本数、6:2:2 比例不等于相同测试样本。论文 CrI3 同一原子构型有多种磁构型且随机划分，故本次同分布测试结果也不能外推为全新原子构型的泛化提升。fp64 推理不意味着模型是 fp64 训练，更不恢复原始 DFT 数据或存储图已经舍入掉的精度。\n\n'
text+='## 作业、存储与保护校验\n\n单个试点作业依次跑 CrI3-G160-short-seed42 和 NiBr2-G160-short 的完整 test；不丢弃有效试点预测。其余六个正式模型的 CPU=8×1.5=12，内存按单个试点作业运行中 sstat 观测 MaxRSS 与进程采样峰值中的较大值×1.5，时间、scratch 预约按同材料试点实测耗时/峰值×1.5向上取整；无并发上限。集群只有 gpu 名称的分区，但未请求 GPU/GRES，且 CUDA_VISIBLE_DEVICES 为空、JAX_PLATFORMS=cpu；所有计算任务排除 qdd10nb24a01g1。\n\n'
text+='| 模型 | 作业号 | 节点 | 耗时秒 | 峰值 RSS GiB | 峰值 scratch GiB |\n|---|---|---|---:|---:|---:|\n'
for r in receipts:text+=f"| {r['model']} | {r['job_id']} | {r['node']} | {r['elapsed_seconds']:.2f} | {r['peak_rss_bytes']/2**30:.3f} | {r['peak_scratch_bytes']/2**30:.3f} |\n"
text+='\n正式资源预约：\n\n| 模型 | CPU 核数 | 内存 MiB | 时间上限分钟 | scratch 字节 |\n|---|---:|---:|---:|---:|\n'
for model,r in completion['formal_resources'].items():text+=f"| {model} | {r['cpus']} | {r['memory_MiB']} | {r['time_minutes']} | {r['scratch_reserve_bytes']} |\n"
text+='\nRSS 为0.5秒采样的父/子进程RSS总和，可能包含共享页；scratch 为0.5秒采样的本任务目录文件大小峰值。Slurm sacct 记账数据库在试点结束时不可连接，提交脚本曾因此失败（23520），已改用保存的运行中 sstat 观测峰值 15,106,168 KiB，取其与进程 RSS 较大者再乘 1.5。control/pilot-slurm-live-memory.json 保存原始观测，control/pilot-memory.json 保存资源依据；记账命令返回及各任务 scontrol 状态保存在 control/。sstat 观测不是最终记账峰值，采样可能遗漏瞬时峰值。空间预约复用 smoothness-hopping-bands 所用共享锁协议，扣除其他作业尚未兑现的预约，空间不足等待，不清理他人缓存。\n\n'
text+=f"/share 事前新增上限512 MiB，低于20 GiB，因此未使用 --confirm-over-20gib。所有原始推理 H 在节点本地 scratch 计算完即删除，仅保留 {len(completion['raw_audit_files'])} 个结构的审计 H；旧实验文件、checkpoint、图与 split 结束 SHA256 校验 {v['files']} 个全部一致。未更新 HANDOFF，未修改/取消其他作业。作业号、耗时、下载 SHA256 与保护校验摘要见 completion.json。\n"
(E/'report.md').write_text(text)
completion['wall_seconds_since_first_submission']=time.time()-load(C/'pilot-submission.json')['submitted_time']
completion['output_sha256']={name:sha(E/name) for name in ['report.md','mae-variants.csv','per-structure.csv','settings.csv'] if (E/name).exists()}
completion['share_actual_bytes']=tree_bytes(E)
space_result=subprocess.run(['df','-B1','/share'],text=True,capture_output=True);(C/'share-space-after.txt').write_text(space_result.stdout+space_result.stderr)
completion['share_space_after']=space_result.stdout
save(E/'completion.json',completion)
print(completion['status'],'rows',len(variants),'protected',v['files'],flush=True)
if missing:sys.exit(1)
