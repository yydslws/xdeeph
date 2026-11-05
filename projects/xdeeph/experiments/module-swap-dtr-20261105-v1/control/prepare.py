import os,sys,json,hashlib,collections
from pathlib import Path
R=Path('/share/lws/projects/xdeeph');E=Path(__file__).resolve().parents[1];C=E/'control';OLD=R/'experiments/weight-interpolation-radius-20261104-v1/control'
sys.path.insert(0,str(OLD))
from tree_check import inspect,restore,digest
from previous_build import save_tree,sha,save
import jax,numpy as np

def group(path):
 k=[getattr(x,'key',getattr(x,'idx',None)) for x in path];assert k[0]=='nn_main_net'
 if k[1] in ['nn_so3_embed','nn_edge_so3_layernorm','nn_node_so3_layernorm']:return 'embedding_norm'
 if k[1]=='nn_so3_blocks':return 'backbone_'+str(k[2])
 assert k[1]=='nn_mag_tail'
 if k[2] in ['lin_edge','lin_edge_prev']:return 'hamiltonian_heads'
 if k[2]=='nn_onsite_mag':return 'magnetic_onsite'
 assert k[2] in ['nn_joint_blocks','nn_nbr_weight','nn_exchange_tp_frozen']
 return 'magnetic_joint'

def main():
 base=json.loads((OLD/'endpoints.json').read_text())[0];early=dict(base,epoch=89,id='epoch-89');save(C/'endpoints.json',[base,early])
 a,b=restore(early,'params'),restore(base,'params');states=restore(base,'states');assert inspect(a)==inspect(b)
 groups=collections.defaultdict(list)
 for (path,v) in jax.tree_util.tree_flatten_with_path(b)[0]:groups[group(path)].append(dict(path=jax.tree_util.keystr(path),size=np.asarray(v).size))
 total=sum(x['size'] for ls in groups.values() for x in ls);order=['embedding_norm','backbone_0','backbone_1','backbone_2','magnetic_joint','magnetic_onsite','hamiltonian_heads'];assert set(order)==set(groups)
 gs=[dict(id=g,parameters=sum(x['size'] for x in groups[g]),fraction=sum(x['size'] for x in groups[g])/total,leaves=groups[g]) for g in order];save(C/'groups.json',gs)
 text='模块替换 DTR 预声明（评估开始前冻结）\n\n以 epoch1246 params 为底座，每次仅一组改用 epoch89 对应叶子；所有模型 states 均为1246。0组/全部组端点 params 与原1246/89逐叶字节一致；states统一1246，原89 states是优化器状态，不要求等于1246。无训练、无DFT。\n\n分组按实际参数树，互斥且穷尽，非按评估结果选择。nn_main_net下 embedding_norm=nn_so3_embed及node/edge_so3_layernorm；backbone_i=nn_so3_blocks[i]；magnetic_joint=nn_mag_tail的nn_joint_blocks、nn_nbr_weight及nn_exchange_tp_frozen；magnetic_onsite=nn_mag_tail.nn_onsite_mag；hamiltonian_heads=nn_mag_tail的lin_edge及lin_edge_prev。\n\n|组|参数量|占比|\n|---|---:|---:|\n'
 for g in gs:text+=f"|{g['id']}|{g['parameters']}|{g['fraction']:.10%}|\n"
 text+=f'\n总参数量 {total}；逐叶归属见groups.json。\n\n正面：DTR ≤ 0.80 × DTR(1246) 且完整验证 MAE ≤ 1.20 × MAE(1246)。至少一组正面则实验正面，否则负面；负面只记录数值，不分析原因、不追加实验。科学分组与阈值评估后不可修改。\n\nMAE：完全复用weight-interpolation-radius-20261104-v1，bs1、原dataloader、fp64、磁矩clip，原100验证结构，厄米后处理后有效监督复数矩阵元绝对误差逐结构均值再平均。DTR：原double-long wide协议20结构×36方向，共720 residual算术均值，原fp64磁矩和±0.5/1/2倍步长；为精确复现使用原磁矩，按训练范围只读核验并记录clipped-moments.json，范围内不改。先重算两个端点及原始checkpoint端点DTR；与CSV及原方向行比较，技术复现容差1e-12绝对误差；通过后才评估单组模型。\n\n空间：逐任务串行，原wide已测raw4.253GiB，单任务节点本地scratch限12GiB（含cache），持久输出预算6GiB，总峰值≤18GiB；原始推理输出仅在任务scratch产生，统计量核验后清理当前任务可重建输出，不保留大型raw审计副本。持久保存新params/states/config/log；仅清理本任务可重建scratch；旧输入、checkpoint、实验均只读，仅按用户要求追加HANDOFF索引。\n'
 assert not (C/'predeclared.md').exists();(C/'predeclared.md').write_text(text);save(C/'predeclared-sha256.json',dict(sha256=sha(C/'predeclared.md')))
 sources={}
 for m in [base,early]:
  src=Path(m['source_model']);files=[src/'train.toml',src/'variables.json',Path(m['split'])]
  for typ in ['params','states']:files += [f for f in (src/typ/f"{m['kind']}.pytree"/f"epoch_{m['epoch']}").rglob('*') if f.is_file()]
  sources.update({str(f):sha(f) for f in files})
 save(C/'source-sha256.json',sources);models=[];checks={}
 for ident,g in [('endpoint-1246',None),('endpoint-89','all')]+[('swap-'+g,g) for g in order]:
  tree=jax.tree_util.tree_map_with_path(lambda path,x,y:x if g=='all' or group(path)==g else y,a,b)
  model=E/'models'/ident/'model';model.mkdir(parents=True)
  import shutil
  for f in ['train.toml','variables.json']:shutil.copy2(Path(base['source_model'])/f,model/f)
  actual=save_tree(model,'params',1246,tree,early if g=='all' else base);ss=save_tree(model,'states',1246,states,base);assert digest(ss)==digest(states)
  expected=a if g=='all' else b if g is None else tree;assert digest(actual)==digest(expected)
  checks[ident]=dict(passed=True,params=digest(actual),states=digest(ss))
  models.append(dict(base,id=ident,source_model=str(model),kind='best',epoch=1246,group=g,alpha=0.5,capture_native=False))
 save(C/'models.json',models);save(C/'build-checks.json',checks);save(C/'state-inspection.json',inspect(states))
 for p,h in sources.items():assert sha(Path(p))==h
 save(C/'build-complete.json',dict(passed=True,total_parameters=total))
if __name__=='__main__':main()
