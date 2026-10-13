from lib import *
import re,statistics,datetime,shutil
os.environ.update(CUDA_VISIBLE_DEVICES='',JAX_PLATFORMS='cpu',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def timing(path):
 return [dict(epoch=int(e),time_s=float(t),train_MAE=float(tr),validation_MAE=float(v)) for e,t,tr,v in re.findall(r'\[train\] Epoch\s+(\d+)\s*\| Time ([\d.]+) s \| Train-Loss ([\deE.+-]+) \| Val-Loss ([\deE.+-]+)',Path(path).read_text())]

def status():
 p=load(E/'control/preflight.json');sp=load(E/'control/space-estimate.json');sub=load(E/'control/submission.json');pilot=load(E/'control/pilot-comparison.json') if (E/'control/pilot-comparison.json').exists() else None
 text='5 层还在训练或评估，Ni d 有没有改善还不能下结论。训练慢了多少也要等稳定 epoch 的记录；现在不提交长训练。\n\n'
 text+=f"原 seed42 short 配置已核对，只改层数、输出位置和保存安排；图、split、G96、seed42、fp32、batch=1、Muon、学习率和 44,000 衰减步数都一致。参数量：{p['parameters_3blocks']:,} → {p['parameters_5blocks']:,}。每 16 epoch 保存，全部保留，另存 best。\n\n"
 text+=f"`/share` 新增占用上界 {sp['share_new_upper_GiB']:.2f} GiB；原图用只读链接，不复制。评估原始输出只留节点本地临时盘，完成后只清理本任务生成的可重算文件。没有数组并发上限。\n\n"
 text+='pilot：'+('已通过，见 control/pilot-comparison.json。' if pilot and pilot['pilot_agrees'] else '等待 CPU 复现检查。')+'\n\n'
 text+='|任务|作业号|依赖|节点要求|\n|---|---|---|---|\n'
 for j in sub['jobs']:text+=f"|{j['role']}|{j['job_id']}|{j.get('dependency') or '无'}|{j.get('node_request','Slurm 选择，CPU')}|\n"
 text+='\n判读先定：5 层 best 的 Ni d 贡献绝对值比三个 3 层种子都小、比三者平均至少小 30%，且 Ni d 能级斜率比三个都高，才建议做 5 层长训练。末周期是补充核对，J 只作参考。Ni d / Br p 贡献用对应 onsite 子块和 v2 的总误差 Huber 共同权重；同时附 v2 整块 onsite gap。5 层只有 seed42，不能据此说多种子稳定成立。\n\n'
 text+='日志路径例外：初次训练和 pilot 提交受继承的 SBATCH_OUTPUT/ERROR 影响，Slurm 日志位于 /share/lws/slurm/；没有移动、删除或改动运行作业。后续提交显式指定本目录日志。其他新持久文件均位于本目录。\n'
 (E/'results.md').write_text(text)

if '--final' not in sys.argv:status();sys.exit(0)
assert load(E/'control/pilot-comparison.json')['pilot_agrees']
models=load(E/'control/baselines.json')+load(E/'control/checkpoints.json');rows=[]
for m in models:
 dest=E/('pilot' if m['seed']==42 and m['num_blocks']==3 else 'metrics')/m['id'];v=load(dest/'completion.json');receipt=load(dest/'receipt.json');assert v['done'] and receipt['status']=='done' and receipt['source_unchanged'] and receipt['scratch_deleted'];rows.append(v)
 csvout(E/(m['id']+'-metrics.csv'),[v])
csvout(E/'model-metrics.csv',rows)
old=timing(R/'checkpoints/NiBr2/capacity-scan-gaussian-n96/deepx.log');new=timing(load(E/'control/train-completion.json')['output']+'/deepx.log');assert len(new)==144;csvout(E/'epoch-times-original3.csv',old);csvout(E/'epoch-times.csv',new)
# Exclude first two epochs from steady-state comparison; retain full data CSVs.
a=np.array([r['time_s'] for r in old if r['epoch']>=3]);b=np.array([r['time_s'] for r in new if r['epoch']>=3]);slow=np.median(b)/np.median(a)-1
save(E/'control/timing-comparison.json',dict(original_3blocks_median_s=float(np.median(a)),depth5_median_s=float(np.median(b)),slowdown_fraction=float(slow),exclude_epochs=[1,2],original_sum_s=sum(r['time_s'] for r in old),depth5_sum_s=sum(r['time_s'] for r in new),note='native epoch Time; startup compilation and checkpoint I/O outside Time may affect wall clock separately'))
base=[r for r in rows if r['num_blocks']==3];best=next(r for r in rows if r['num_blocks']==5 and r['kind']=='best');last=next(r for r in rows if r['num_blocks']==5 and r['kind']=='latest');gaps=np.array([abs(r['Ni_d_first_order_J13']) for r in base]);newgap=abs(best['Ni_d_first_order_J13']);improve=1-newgap/gaps.mean();better_all=newgap<gaps.min();slope_all=best['Ni_slope']>max(r['Ni_slope'] for r in base);useful=better_all and improve>=.3 and slope_all
within=gaps.min()<=newgap<=gaps.max();slopes=[r['Ni_slope'] for r in base]
if useful:verdict='加层有用';advice='值得接着做 5 层长训练，但本轮没有提交。'
elif within or (better_all and 0<=improve<.3):verdict='加层没明显用';advice='目前不建议仅凭这一轮就做 5 层长训练。'
else:verdict='其他情况';advice='指标没有同时达到预先定的条件，先按实际结果看，不能直接说加层有效。'
save(E/'control/decision.json',dict(verdict=verdict,improvement_vs_3seed_mean=float(improve),best_below_each=bool(better_all),slope_above_each=bool(slope_all),useful=bool(useful),only_one_5layer_seed=True,decision_rule=load(E/'control/decision-rule.json')))
fig,axes=plt.subplots(2,3,figsize=(16,8));order=base+[best,last];labels=['3L s42','3L s43','3L s44','5L best','5L final'];colors=['#8fa8bd']*3+['#d87935','#efba79']
for ei,el in enumerate(['Ni','Br']):
 keys=[el+'_d_first_order_J13' if el=='Ni' else 'Br_p_first_order_J13',el+'_slope','Ni_d_diag_MAE' if el=='Ni' else 'Br_p_MAE'];titles=[el+' onsite J13 error contribution',el+' level learned fraction',el+' onsite MAE']
 for ax,key,title in zip(axes[ei],keys,titles):
  vals=np.array([r[key] for r in order]);ax.bar(np.arange(5),vals,color=colors);ax.set_xticks(np.arange(5),labels,rotation=20);ax.set_title(title);ax.axhline(0,color='black',lw=.5)
  if key.endswith('_J13'):prefix=key[:-4];low=prefix+'_CI95_low';high=prefix+'_CI95_high'
  elif key.endswith('_slope'):low=key+'_CI95_low';high=key+'_CI95_high'
  else:continue
  lo=np.array([r[low] for r in order]);hi=np.array([r[high] for r in order]);ax.errorbar(np.arange(5),vals,yerr=[np.maximum(0,vals-lo),np.maximum(0,hi-vals)],fmt='none',ecolor='black',capsize=3)
fig.tight_layout();fig.savefig(E/'Ni-d-Br-p-comparison.png',dpi=180);plt.close(fig)
finish_hashes();save(E/'control/actual-storage.json',dict(share_bytes=sum(p.stat().st_size for p in E.rglob('*') if p.is_file() and not p.is_symlink()),share_free_bytes=shutil.disk_usage('/share').free))
text=f"5 层的 Ni d：{verdict}；相对三个 3 层种子的平均误差，一阶贡献绝对值{'下降' if improve>=0 else '上升'}了 {abs(improve)*100:.1f}%，能级学到比例从平均 {np.mean(slopes):.1%} 变为 {best['Ni_slope']:.1%}。稳定 epoch 耗时从 {np.median(a):.1f} 秒变为 {np.median(b):.1f} 秒，{'慢' if slow>=0 else '快'}了 {abs(slow)*100:.1f}%。{advice}\n\n"
text+='主要看 Ni d，不拿 J 当成胜负依据。5 层只跑了一个种子（42）；三个 3 层种子给出自然差异范围，bootstrap 只覆盖结构采样，不覆盖训练种子不确定性。判读使用 best，final 单独列出。\n\n'
text+='|模型|Ni d 贡献|Br p 贡献|Ni d 斜率|Br p 斜率|Ni d 对角 MAE|Br p MAE|全矩阵 MAE|J 比值及 95% 区间|验证 MAE(日志)|\n|---|---|---|---|---|---|---|---|---|---|\n'
for r,label in zip(order,labels):text+=f"|{label}|{r['Ni_d_first_order_J13']:.6g}|{r['Br_p_first_order_J13']:.6g}|{r['Ni_slope']:.4f}|{r['Br_slope']:.4f}|{r['Ni_d_diag_MAE']:.6g}|{r['Br_p_MAE']:.6g}|{r['all_MAE']:.6g}|{r['J_ratio']:.4f} [{r['J_CI95_low']:.4f}, {r['J_CI95_high']:.4f}]|{r['validation_MAE_log']:.6g}|\n"
text+='\n![Ni d / Br p 对比](Ni-d-Br-p-comparison.png)\n\n评估全部用 CPU、N3 fp64、bs=1、float64 磁矩、complex128、diffusion=2，300 个原 seed42 训练结构、109–288 价带、16 k 点、纯方向 Huber。各模型仍按原 seed42 的 300 结构比较（seed43/44 的训练 split 不同），所以这是固定集合上的种子对照，不是三个模型各自训练集的误差。Ni d 与 Br p 指各自同原子子块全部自旋矩阵元；v2 的整块 Ni valence / Br onsite 贡献也写在 CSV 中，不能把它们混为纯 d / p。贡献使用 v2 修正敏感度、对总一阶误差拟合得到的共同 Huber 权重，bootstrap 每次重拟合。能级用 h0 对同原子 S 子空间的投影、逐位点去均值，结构 bootstrap 内也重新去均值；每个模型 CSV 包括斜率、相关系数及区间。矩阵 MAE 用复数模，保留原单位；验证 MAE 直接读 checkpoint 所在 epoch 的训练日志。\n\n'
text+='原 3 层 short pilot 已复现 v2 的 J 比值和 onsite-magnetic-dependence 的能级斜率；详见 control/pilot-comparison.json。训练配置逐项核对和参数量见 control/preflight.json。每个模型指标及区间见 model-metrics.csv 和各模型 metrics CSV；epoch 原始记录及对比见 epoch-times*.csv 和 control/timing-comparison.json。所有周期 checkpoint 保留，未提交长训练。\n\n'
text+='HANDOFF、原训练图、原 short/long checkpoint 和配置开始/结束 SHA256 校验通过，见 preservation-check.json。onsite 加权训练和评估链没有修改。初次两个作业的 Slurm 日志受继承环境影响位于 /share/lws/slurm/，该例外保留在 control/submission.json；后续日志均显式写到本目录。\n'
(E/'results.md').write_text(text);save(E/'control/summary-completion.json',dict(done=True,verdict=verdict,results=str(E/'results.md'),all_original_files_unchanged=True));print(text[:400],flush=True)
