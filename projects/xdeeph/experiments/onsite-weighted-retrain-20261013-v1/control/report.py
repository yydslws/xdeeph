from lib import *
import time,re
def usage():
 import subprocess
 apparent=int(subprocess.check_output(['du','-sb',str(E)],text=True).split()[0]);allocated=int(subprocess.check_output(['du','-sB1',str(E)],text=True).split()[0]);v=dict(apparent_bytes=apparent,allocated_bytes=allocated,actual_added_GiB=allocated/2**30,measurement='du -sB1, experiment initially absent; node-local scratch excluded',timestamp_utc=__import__('datetime').datetime.now(__import__('datetime').timezone.utc).isoformat());save(E/'control/actual-storage.json',v);return v
def status():
 weight=load(E/'control/weight.json');valid=load(E/'control/graph-validation.json') if (E/'control/graph-validation.json').exists() else None;pilot=load(E/'control/pilot-comparison.json') if (E/'control/pilot-comparison.json').exists() else None;submission=load(E/'control/submission.json') if (E/'control/submission.json').exists() else {};disk=usage()
 lines=['加权模型还没完成，J 能到多少现在不知道。Ni d、Br p onsite 误差降了多少，以及整体 MAE 有没有变差，都要等训练后用原单位测完再说。', '',f'w={weight["w"]}。原 long best 的 Ni d 完整10×10绝对误差和为 {weight["Ni_d_abs_error_sum"]:.8f}，Br 两套p完整12×12（含交叉块）为 {weight["Br_p_abs_error_sum"]:.8f}，全矩阵为 {weight["total_physical_abs_error_sum"]:.8f}。两块分别占 {weight["Ni_fraction"]:.3%}、{weight["Br_fraction"]:.3%}，合计 {weight["target_fraction"]:.3%}。',f'令 f 为两块占比，解 w f/(1-f+w f)=0.5，得到 w=(1-f)/f={weight["ideal_w"]:.4f}。取简单的16，加权后占 {weight["weighted_fraction"]:.3%}。16能让complex64标签乘法精确，避免换dtype或产生超过1e-12的舍入误差。']
 if pilot:lines += [f'pilot受监督mask口径：两块占 {pilot["supervised_target_fraction"]:.3%}，理想w={pilot["supervised_ideal_w"]:.4f}，w=16后占 {pilot["supervised_weighted_fraction16"]:.3%}。pilot J比值={pilot["J_ratio"]:.10f}，目标0.72411149，一致={pilot["pilot_agrees"]}。']
 else:lines+=['CPU pilot已提交，正在核对0.72411149和实际受监督mask口径。']
 if valid:lines += [f'500个结构全部变换并读回：所选标签乘16最大误差={valid["max_selected_error"]}；其余标签及所有其他数组逐位相同。overlap、磁矩、mask、shape_mask、顺序不变。']
 lines += ['配置除输入、输出、split路径和checkpoint保留设置外与原long逐项一致；split文件逐字节一致。fp32、seed42、batch1、Gaussian96、N3、diffusion_iterations2、优化器/学习率及202000衰减步数不变。每66epoch保存一次latest，10个周期checkpoint全留，另评best。best按加权验证loss选，不能当成物理单位MAE最优。', '训练环境为deeph-xlafix，单GPU，独立JAX缓存上限8GiB。所有评估只用CPU：stats-only入口、fp64、float64磁矩、complex128、300训练结构、价带109–288、16k点、纯方向Huber，2000次配对bootstrap复用v2抽样。验证100结构MAE用不加权原单位；全矩阵MAE和子块MAE先除w。', '归一化检查：原配置standardize_gauge=false；图元数据只有magmom_mean/std，没有H标签均值/方差；模板无H全局或按元素标签归一化选项。原model/variables.json只保存磁矩均值/标准差，未见H统计。内部实现加密，无法保证未公开的内部细节；新图标签统计保存在control/label-statistics.json，训练结束再核对variables.json。', 'CPU任务在节点本地登记空间，按实测峰值加50%（并保守预留8GiB缓存上限），不足每90秒重查；不设数组并发上限或ArrayTaskThrottle，不使用共享缓存。成功且统计验证后仅清除本任务新生节点临时推理；失败临时输出保留。', '判读预先固定：J比值≥0.9且整体MAE≤原long的1.2倍算加权有效；J改善但整体MAE变差很多则报告取舍；Ni onsite误差明显下降但J不准则报告与一阶分析矛盾；Ni onsite误差没明显下降则说明单靠权重无效。',f'实际新增持久占用：{disk["actual_added_GiB"]:.4f} GiB（du -sB1）；不做提交前/share空间估算。', '提交记录：`control/submission.json`；所有作业正常排队，不抢占、不更改19000及任何旧任务。HANDOFF、原图、原long checkpoint/配置开始SHA256已记录，结束会再次核验。站点强制创建/share/lws/slurm空调度日志，脚本应用日志重定向到本实验目录；无法通过脚本阻止站点日志创建。', '', '```json', json.dumps(submission,indent=2,ensure_ascii=False),'```']
 (E/'results.md').write_text('\n\n'.join(lines)+'\n')
def final():
 import matplotlib
 matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 weighted=[dict(load(E/'metrics'/m['id']/'completion.json'),trajectory=m['trajectory']) for m in load(E/'control/checkpoints.json')]
 baselines=[dict(load(E/'metrics'/m['id']/'completion.json'),trajectory=m['trajectory']) for m in load(E/'control/baselines.json')]
 pilot=load(E/'control/pilot-comparison.json');baseline=pilot
 oldrows={r['model']:r for r in csv.DictReader((M.parent/'NiBr2/trajectory-report/checkpoint-metrics.csv').open())};comparison=[]
 for r in baselines:
  key=r['model'].removeprefix('baseline-')
  if key in oldrows:comparison.append(dict(model=key,new_J_ratio=r['J_ratio'],old_trajectory_J_ratio=float(oldrows[key]['valence_exchange_ratio']),difference=r['J_ratio']-float(oldrows[key]['valence_exchange_ratio']),note='onsite gap corrections in v2 do not change exact J13 ratio'))
 if comparison:csvout(E/'control/baseline-trajectory-comparison.csv',comparison)
 # Read the existing double-long chain only. If it has finished by now, measure
 # its best once with the same CPU stats-only evaluator, without touching it.
 double=R/'control/basis-seeds-followup-20261010-v1/extra-training/NiBr2-G96-double-long-seed42'
 doubledone=[p for p in (double/'outputs').glob('*/deepx.log') if 'Use-Best-Epoch' in p.read_text()]
 double_note='两倍长训练尚未完成或本轮汇总时没有最终结果，未画缺失值。'
 if doubledone:
  p=doubledone[0];epoch=int(re.search(r'Use-Best-Epoch\s+(\d+)',p.read_text()).group(1));m=dict(id='double-long-best',source_model=str(p.parent/'model'),epoch=epoch,kind='best',trajectory='double-long-seed42',w=1)
  plan=load(E/'control/baselines.json');plan.append(m);save(E/'control/baselines.json',plan)
  from evaluate import run
  run('baseline',len(plan)-1);baselines.append(dict(load(E/'metrics'/m['id']/'completion.json'),trajectory=m['trajectory']));double_note='两倍长已完成，新增CPU测量best，已画入；原评估链没有修改。'
 rows=weighted+baselines;csvout(E/'checkpoint-metrics.csv',rows)
 fig,axes=plt.subplots(2,2,figsize=(12,8))
 for ax,k,title in zip(axes.ravel(),['J_ratio','Ni_d_diag_MAE','Br_p_MAE','all_MAE'],['J13 model / DFT','Ni d onsite diagonal MAE','Br p onsite full MAE','All physical entries MAE']):
  for trajectory in sorted({r['trajectory'] for r in rows}):
   rr=sorted([r for r in rows if r['trajectory']==trajectory],key=lambda r:r['epoch']);ax.plot([r['epoch'] for r in rr],[r[k] for r in rr],'o-',label=trajectory)
  ax.axhline(pilot[k],ls=':',color='black',label='original seed42 best');ax.set(xlabel='Epoch',ylabel=title);ax.grid(alpha=.3)
  if k=='J_ratio':ax.axhline(.9,ls='--',color='grey');ax.axhline(1.,ls='--',color='green')
  else:ax.set_yscale('log')
 axes[0,0].legend(fontsize=7);fig.tight_layout();fig.savefig(E/'training-curves.png',dpi=170);fig.savefig(E/'training-curves.pdf');plt.close(fig)
 best=next(r for r in weighted if r['kind']=='best');ni=1-best['Ni_d_diag_MAE']/baseline['Ni_d_diag_MAE'];br=1-best['Br_p_MAE']/baseline['Br_p_MAE'];overall=best['all_MAE']/baseline['all_MAE']
 if best['J_ratio']>=.9 and overall<=1.2:judgement='加权有效，支持J偏小主要与这些元素在loss里占比太低有关。标签缩放也改变参数化/梯度尺度，因此不是严格的单变量因果证明。'
 elif abs(1-best['J_ratio'])<abs(1-baseline['J_ratio']) and overall>1.2:judgement='J变准，但整体MAE明显变差，有取舍。'
 elif ni>=.2 and abs(1-best['J_ratio'])>=.9*abs(1-baseline['J_ratio']):judgement='Ni d onsite误差明显下降，但J的偏差基本没改善；与前面一阶解释存在矛盾，不硬下结论。'
 elif ni<.1:judgement='Ni d onsite误差没怎么降，说明单靠权重无效，模型在本设定下仍学不到这部分依赖。'
 else:judgement='结果未达到加权有效的预定标准；改善有限，暂不做更强结论。'
 hashes('end');status();body=(E/'results.md').read_text();disk=usage()
 opening=f'加权best的J比值为 {best["J_ratio"]:.4f}（配对95%区间 {best["J_CI95_low"]:.4f}–{best["J_CI95_high"]:.4f}）。Ni d对角onsite误差下降 {ni:.1%}，Br p完整onsite误差下降 {br:.1%}。整体MAE为原long的 {overall:.3f} 倍。\n\n{judgement}\n\n'
 opening+=f'这里的best按加权验证loss选；所有物理指标均先除16。{double_note}\n\n实际新增持久占用 {disk["actual_added_GiB"]:.4f} GiB；原件结束SHA256全部一致。\n\n曲线：training-curves.png / training-curves.pdf；逐checkpoint：checkpoint-metrics.csv。\n\n'
 (E/'results.md').write_text(opening+body.split('\n\n',1)[1]);save(E/'control/final-completion.json',dict(done=True,weighted_checkpoints=len(weighted),baseline_checkpoints=len(baselines),best=best,Ni_error_reduction=ni,Br_error_reduction=br,overall_MAE_ratio=overall,judgement=judgement,originals_unchanged=True))
if __name__=='__main__':final() if '--final' in sys.argv else status()
