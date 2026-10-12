from onsite_lib import *
import subprocess,shutil
v=load(E/'submission-retry1.json');jobs=[j['job_id'] for j in v['jobs'].values()];snapshot=subprocess.check_output(['squeue','-j',','.join(jobs),'--noheader','-o','%i|%j|%T|%R'],text=True)
save(E/'job-state-snapshot.json',dict(jobs=jobs,squeue=snapshot,scientific_complete=(E/'final-completion.json').exists(),failed_initial_validation='20060: RaisedSignal:53 before Python; no output log',unchanged_initial_dependencies=['20061','20062'],no_existing_running_or_pending_jobs_modified=True,share_free_GiB=shutil.disk_usage('/share').free/2**30))
# Submission-end source verification. Report.py repeats the same end hashes at
# scientific completion; preserve the initial start hashes throughout.
finish_hashes();p=E/'preservation-check.json';d=load(p);d['phase']='submission_end_scientific_completion_pending';save(p,d)
if not (E/'final-completion.json').exists():
 (E/'results.md').write_text('本轮还在 Slurm 排队，暂时不能判断 Ni 3d 的误差是不是整体偏一个常数。常数修正后的 J 能到多少、只修 Ni 3d 整块最多能到多少，都要等实际重算，不能拿 v2 的一阶结果冒充。\n\n'
 '已读 AGENTS.md 和 HANDOFF.md，没有更新 HANDOFF。7 个 checkpoint 的全部选定 params/states 文件与 v2 SHA256 一致；开始和提交结束的 HANDOFF、checkpoint、输入图、v2 敏感度及结果 SHA256 均未变。科学计算结束后还会再校验一次。\n\n'
 '已提交验证 20065、7 模型数组 20066_[0-6]、汇总 20067。每任务只用 CPU 4 核，不设 %N 或 ArrayTaskThrottle；gpu 是项目现有分区名，没有申请 GPU。新文件只写本目录，推理临时 H 和 JAX cache 使用节点本地盘。\n\n'
 '提交前 /share 新增估算 2.895 GiB，小块及辅助数组上界约 0.400 GiB，低于 20 GiB；提交时可用空间约 615.36 GiB。Ni 只有一套 d，保存完整 10×10；Br 有两套 p，保存完整 12×12，包含交叉块。Ni S_dd 与 I 最大差约 4.96e-14；平移按 cS_dd 拟合与修正，等价于本基组的 trace(h0)/5。\n\n'
 '全局平移用每模型统一一个 cS 最小二乘拟合，不扣逐结构不同的全局常数。a/b/c 共用 v2 的总误差 Huber 权重；固定 seed=20261012，结构 bootstrap 2000 次。常数交叉拟合为随机 150/150 两半，另一半拟合本半；五种修正实际重解广义本征值，口径是 N3 fp64、bs=1、float64 磁矩、complex128、diffusion_iterations=2、300训练结构、价带109–288、16 k 点、纯方向 Huber。\n\n'
 '完成后自动输出：onsite 小块 npz、平移和误差拆分 CSV、分布图、Spearman 和结构 bootstrap 区间、一阶贡献、五种精确 J 比值和配对区间、MAE/敏感度比较、推理回执以及最终 preservation-check.json。本文件届时自动替换成科学结论。若键长不变，会明确写相关无法定义。\n\n'
 '首轮验证 20060 在进入 Python 前被 Slurm 信号53终止，没有生成日志；重新提交已避开该节点。首轮依赖作业 20061、20062 保持原样，没有修改或取消任何排队/运行作业。新验证通过后才会启动推理，全部模型完成后才会生成最终结论。\n\n'
 '当前队列快照：\n```\n'+snapshot+'```\n')
print(snapshot);print('submission end hashes unchanged',flush=True)
