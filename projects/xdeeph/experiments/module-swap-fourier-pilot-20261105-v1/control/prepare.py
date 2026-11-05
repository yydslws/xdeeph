"""Declare pilot protocol and inputs without running inference."""
import json,hashlib,csv
from pathlib import Path
R=Path('/share/lws/projects/xdeeph');E=Path(__file__).resolve().parents[1];C=E/'control'
def load(p):return json.loads(Path(p).read_text())
def save(p,v):Path(p).write_text(json.dumps(v,indent=2,ensure_ascii=False)+'\n')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
old=R/'experiments/smoothness-hopping-bands-20261014-v1'
base=load(R/'experiments/module-swap-dtr-20261105-v1/control/endpoints.json')[0]
ref=next(m for m in load(old/'control/models.json') if m['id']=='NiBr2-G160-short')
ref.update(source_model=ref['source'],split=load(old/'control/scan-definition.json')['NiBr2']['split'],is_reference=True)
models=[ref]+[dict(base,id=f'epoch-{ep}',epoch=ep,is_reference=False,group=None) for ep in [178,534,1246]]
for m in models:
 root=Path(m['source_model'])
 for typ in ['params','states']:assert (root/typ/f"{m['kind']}.pytree"/f"epoch_{m['epoch']}"/'default').is_dir()
save(C/'models.json',models)
save(C/'scan-definition.json',{'NiBr2':load(old/'control/scan-definition.json')['NiBr2']})
save(C/'edge-selection.json',load(old/'control/edge-selection.json')['NiBr2'])
save(C/'scan-config.json',load(old/'pilot/pilot-NiBr2/receipt.json')['configuration'])
gs=load(R/'experiments/module-swap-dtr-20261105-v1/control/groups.json')
merge={'embedding':'embedding_norm','backbone':None,'magnetic_tail':None,'hamiltonian_head':'hamiltonian_heads'}
groups=[]
for name,oldid in merge.items():
 members=[g for g in gs if g['id']==oldid or name=='backbone' and g['id'].startswith('backbone_') or name=='magnetic_tail' and g['id'].startswith('magnetic_')]
 leaves=[v for g in members for v in g['leaves']];groups.append(dict(id=name,parameters=sum(v['size'] for v in leaves),leaves=leaves))
total=sum(g['parameters'] for g in groups)
for g in groups:g['fraction']=g['parameters']/total
save(C/'groups.json',groups)
space=dict(limit_GiB=20,persistent_budget_GiB=6.5,task_scratch_limit_GiB=2,max_concurrent_tasks=6,total_peak_budget_GiB=18.5,scan_chunk_angles=30,mae_chunk_structures=25,reference_models=1,maximum_scientific_models=7,selected_block_bytes_per_angle=load(C/'edge-selection.json')['bytes_per_point'],raw_H_on_share=False,checkpoint_states='original epoch1246 read-only symlink for swaps; only new params serialized')
save(C/'space-estimate.json',space)
text='''# 模块换零件傅里叶试点：执行前记录

本试点只报告趋势，不作正面/负面判定，不训练、不运行DFT。科学模型最多7个（3端点+4替换），另1个历史模型专供技术复现。

方法严格沿用 methods/fourier_smoothness/CURRENT.md 及 smoothness-hopping-bands-20261014-v1 的实际实现：NiBr2结构111、原子0、原始磁矩方向与晶格a的正交分量定义的平面、每度一点0–359°；16个原4×4 k点，广义本征值问题，109–288态窗口和取k平均。E3=RMS(3–180阶)/RMS(1–2阶)。使用原transform/summary/scalar函数，不改变阶数归一化或统计口径。跳跃项逐原有距离壳层保留R9，主表仅压缩显示其范围（min–max）；onsite报告自身块R9；二者绝对单位μeV，不新定义合并指标。

先重新推理历史NiBr2-G160-short的360点并与原energy-summary.csv的未舍入E3对比：rtol=1e-7、atol=1e-10；同时检查逐角能量最大绝对差≤1e-8 eV。该容差只作数值复现检查，不是科学阈值。未通过则排查技术原因，不测端点。

第1步：epoch178、534、1246完整360点E3及原100结构验证H MAE。若不存在早期点满足E3(1246)≥1.5×E3(早期)，停止并报告端点结果；满足者优先534，其次178（两者均满足时依用户明确规则选择较晚534）。无扩大试点。

第2步：1246底座仅一组params改为对照点，所有其他叶子不变，states统一1246。分组互斥穷尽：embedding=nn_so3_embed及nn_node/edge_so3_layernorm；backbone=nn_so3_blocks全部；magnetic_tail=nn_mag_tail除lin_edge/lin_edge_prev的全部参数（含nn_onsite_mag）；hamiltonian_head=nn_mag_tail.lin_edge及lin_edge_prev。实际分组逐叶与参数量在build作业核验后才推理；不按结果重新分组。

|组|参数量|占比|
|---|---:|---:|
'''
for g in groups:text+=f"|{g['id']}|{g['parameters']}|{g['fraction']:.8%}|\n"
text+=f'\n总参数量{total}。端点树兼容性、0组/全组对原始1246/对照params的逐叶字节一致性、每个替换组及不变组逐叶来源、1246 states链接与哈希均检查并留档。\n\n精度：沿用weight-interpolation-radius的bs1/by_structure、完整原dataloader、fp64、磁矩clip、原100验证结构，厄米后处理后有效监督复数矩阵元绝对误差逐结构均值再平均，不引用训练日志Val-Loss代替。扫描亦用moment_clip并保存记录；历史输入磁矩若在范围内逐值不变。所有原始checkpoint、图、split、配置及旧实验只读。\n\n空间预算：持久输出≤6.5GiB（8模型所选95边块约4.72GiB、能谱与新params及日志）；单任务本地scratch≤2GiB，最大并发6，合计≤18.5GiB。扫描30角/任务；MAE25结构/任务。当前任务原始H只在节点本地，提取并读回核验后清理本任务scratch；新params持久保留，states只读链接，原文件不删除、不移动。依赖门控保证阶段不重叠；空间监视器和6.5GiB持久预算检查在每个新任务前执行。\n'
assert not (C/'protocol.md').exists();(C/'protocol.md').write_text(text)
save(C/'protocol-sha256.json',dict(sha256=sha(C/'protocol.md')))
(E/'report.md').write_text('试点执行中：先复现历史NiBr2模型，再按端点1.5倍差距规则决定是否进行最多四组替换；暂无趋势结论。\n\n定义和分组见[执行前记录](control/protocol.md)，当前状态见[status](control/status.json)。\n')
save(C/'status.json',dict(status='prepared',inference_started=False))
print(json.dumps({'models':len(models),'groups':[(g['id'],g['parameters']) for g in groups],'space':space},ensure_ascii=False))
