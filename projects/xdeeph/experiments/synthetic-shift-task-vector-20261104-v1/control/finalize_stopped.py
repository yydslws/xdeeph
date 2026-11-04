import hashlib,json,os,time,tomllib
from pathlib import Path
R=Path('/share/lws/projects/xdeeph'); E=R/'experiments/synthetic-shift-task-vector-20261104-v1'; C=E/'control'
def save(n,v): (C/n).write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n')
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(8*2**20),b''):h.update(b)
 return h.hexdigest()
before=json.loads((C/'source-sha256-before.json').read_text())
defs=json.loads((R/'experiments/j-error-decomposition-20261012-v2/layer-definitions.json').read_text())
counts={}
for el,target in [('28','Ni_3d'),('35','Br_p')]:
 labels=defs['spatial_index_labels'][el]; ix=[i for i,v in enumerate(labels) if v==target];n=len(labels)
 counts[target]=dict(spatial_indices_zero_based=ix,spatial_orbitals_per_atom=n,spinful_indices_zero_based=ix+[i+n for i in ix],full_spinful_block_shape=[2*len(ix)]*2)
graph=Path('/small_file/home/deeph/xDeepH/NiBr2/graph/NiBr2-mag.train-HSwithM.memory.npz')
cfg=tomllib.loads((R/'experiments/nibr2-double-long-20261011-v1/control/training/outputs/2026-10-12_03-31-36/model/train.toml').read_text());peak=cfg['process']['train']['optimizer']['init_learning_rate'];sp=os.statvfs(E)
save('preflight.json',dict(status='stopped_protocol_definition_conflict',time_unix=time.time(),source_graph=str(graph),source_graph_bytes=graph.stat().st_size,one_copy_GiB=graph.stat().st_size/2**30,stage2_two_copy_GiB=2*graph.stat().st_size/2**30,copy_threshold_GiB=20,share_available_bytes=sp.f_bavail*sp.f_frsize,lr_peak=peak,ordered_stage1_learning_rates=[peak*f for f in [.01,.03,.10]],orbital_evidence=counts,requested_Br_p_spinful_shape=[6,6],requested_Br_p_trace_divisor=6,decoder_order='label: (spin_row, spin_col, spatial_row, spatial_col); decoded matrix: (spin_row, spatial_row, spin_col, spatial_col)',additional_recording_error='Read-only graph metadata load failed: ValueError: Object arrays cannot be loaded when allow_pickle=False. No retry or diagnostic performed.',copy_started=False,training_started=False,slurm_submitted=False,stage1='未执行',stage2='未执行'))
after={p:sha(p) for p in before};save('source-sha256-after.json',after);save('source-protection-check.json',dict(all_unchanged=before==after,file_count=len(before),files={p:dict(before=before[p],after=after[p],unchanged=before[p]==after[p]) for p in before})); assert before==after
report='''第 1 关：未执行（前置技术检查停止）；第 2 关：未执行。

2026-11-05 停止于轨道定义核实，尚未复制图、修改标签、构建模型、训练或推理；未提交 Slurm 作业。没有关卡评估结果，不作正面或负面科学判定。

现有解码代码 `code/evaluation/physical_consistency.py:decode_graph_labels` 明确图标签顺序为 `(spin_row, spin_col, spatial_row, spatial_col)`，解码后为原子内自旋优先矩阵。`experiments/ni3d-onsite-shift-20261012-v1/control/worker.py:init` 按 `layer-definitions.json` 的轨道标签选择空间索引，再合并 `ix` 与 `ix+n`，没有按枚举顺序猜测。

|目标|空间索引（从 0 开始）|含双自旋的完整块|任务要求|
|---|---|---|---|
|Ni d|9–13|10×10，迹 / 10|一致|
|Br p|3–8（两套径向 p 函数）|12×12，迹 / 12|指定 6×6，迹 / 6，冲突|

Br 共 19 个空间轨道，两套 p 各有 3 个空间轨道；旧实现的逐径向 Br p 块才是各自 6×6。任务未指定选哪套径向函数，不能自行选取或把“完整 Br p”改成 12×12。依照任务边界“遇到上述规则未覆盖的情况，停止并报告，不要自行修改协议”，本实验停止。

只读记录脚本读取图中的对象类型轨道元数据时另收到 `ValueError: Object arrays cannot be loaded when allow_pickle=False`；未重试、未追加诊断。上述轨道定义证据来自已读取的现有解码实现及 `experiments/j-error-decomposition-20261012-v2/layer-definitions.json`，未声称已完成原图逐结构标签校验。

原图大小 5,066,867,536 bytes（4.7188875526 GiB），一份复制低于 20 GiB；第二关两份约 9.4377751052 GiB。未执行复制。原 train.toml 的调度峰值 lr_peak=0.00025；对应三档固定学习率为 2.5e-6、7.5e-6、2.5e-5；均未执行。

|第 1 关项目|结果|
|---|---|
|学习率档位、拟合 epoch、τ_N 范数与余弦|未执行|
|λ 缩放、Ni d 平移、目标标签 H MAE|未执行|
|λ vs Ni d 平移附图|无评估数值，未生成|

未开展模型评估，因此未冻结评估判据或生成 predeclared.md；恢复任务时须先明确 Br p 定义，并在任何对应关卡评估前冻结判据及 SHA256。未运行 DFT，未评估冻结 J，未修改 methods/ 或已有实验目录。

原始 checkpoint params/states、配置、split、训练日志、原图以及所用报告/解码依据共 36 个文件，前后 SHA256 全部一致；见 `control/source-sha256-before.json`、`control/source-sha256-after.json`、`control/source-protection-check.json`。空间与核实证据见 `control/preflight.json`。未提交作业，故无 submission-*.json。

人造在位平移不等于真实 DFT+U，本实验只检验方法机制；本次尚无机制检验结果。
'''
# Use the actual byte-derived sizes and protected count in the report.
report=report.replace('4.7188875526',f'{graph.stat().st_size/2**30:.10f}').replace('9.4377751052',f'{2*graph.stat().st_size/2**30:.10f}').replace('共 36 个文件',f'共 {len(before)} 个文件')
(E/'report.md').write_text(report)
h=R/'HANDOFF.md';s=h.read_text();line='- `synthetic-shift-task-vector-20261104-v1`：前置核实停止，两关未执行；现有完整 Br p 含自旋为12×12，与任务指定6×6冲突，未复制或训练。来源：`experiments/synthetic-shift-task-vector-20261104-v1/report.md`。\n'
anchor='### 2026-10-27 训练策略第一轮实验索引\n';assert anchor in s;assert 'synthetic-shift-task-vector-20261104-v1' not in s;h.write_text(s.replace(anchor,anchor+'\n'+line,1))
print(json.dumps(dict(all_unchanged=True,protected_files=len(before),report=str(E/'report.md')),ensure_ascii=False))
