from pathlib import Path
import json,csv,sys,subprocess
B=Path(__file__).resolve().parent

def rows(name):
 p=B/name
 return list(csv.DictReader(p.open())) if p.exists() else []
def number(x):return f'{float(x):.6g}'
def table(rr,keys):
 return '\n'.join(['| '+' | '.join(keys)+' |','| '+' | '.join(['---']*len(keys))+' |']+['| '+' | '.join(str(r.get(k,'')) for k in keys)+' |' for r in rr])
if (B/'packages-stable.json').exists():
 import re
 norm=lambda n:re.sub('[-_.]+','-',n).lower()
 old={norm(n):x for n,x in json.loads((B/'packages-old.json').read_text()).items()};new={norm(n):x for n,x in json.loads((B/'packages-stable.json').read_text()).items()};diff=[]
 for n in sorted(old.keys()|new.keys()):
  a=old.get(n,{}).get('version','');b=new.get(n,{}).get('version','');diff.append(dict(package=n,old_version=a,new_version=b,changed=a!=b,cuda_cudnn=n.startswith('nvidia-') or n.startswith('jax-cuda')))
 with (B/'env-diff.csv').open('w',newline='') as f:w=csv.DictWriter(f,list(diff[0]));w.writeheader();w.writerows(diff)
 (B/'cuda-packages.json').write_text(json.dumps([r for r in diff if r['cuda_cudnn']],indent=2)+'\n')
if (B/'checkpoint-stable.json').exists():
 a=json.loads((B/'checkpoint-old.json').read_text());b=json.loads((B/'checkpoint-stable.json').read_text());comparison=[]
 for x,y in zip(a,b):
  assert x['id']==y['id']
  same=x.get('success') and y.get('success') and x.get('leaves')==y.get('leaves')
  comparison.append(dict(model=x['id'],old_success=x['success'],new_success=y['success'],leaf_count=len(y.get('leaves',[])),all_leaf_hashes_identical=bool(same)))
 (B/'checkpoint-comparison.json').write_text(json.dumps(comparison,indent=2)+'\n')
 with (B/'checkpoint-comparison.csv').open('w',newline='') as f:w=csv.DictWriter(f,list(comparison[0]));w.writeheader();w.writerows(comparison)
t1=rows('T1.csv');t2=rows('T2.csv');sc=rows('supercell.csv');bs1=rows('bs1-consistency.csv');dtr=rows('bs1-wide-dtr.csv');test=rows('bs4-retest.csv');smoke=json.loads((B/'smoke.json').read_text()) if (B/'smoke.json').exists() else {};probe=json.loads((B/'xlafix-probe.json').read_text()) if (B/'xlafix-probe.json').exists() else {}
bs='bs 依赖还没测完，暂时不能下结论。'
if t1 and t2:
 maximum=max([float(r['new_relative_difference']) for r in t1]+[float(r['relative_to_single']) for r in t2])
 bs=f'新环境里 bs 依赖仍在，最大相对差异 {maximum:.6g}；这次换版本没有消除问题。' if maximum>1e-3 else f'新环境 T1/T2 最大相对差异 {maximum:.6g}，'+('已降到 ≤1e-10。' if maximum<=1e-10 else '处于中间量级，不能直接判定原因。')
agreement='已有 bs=1 结果换环境会不会变，还没完成验证。'
if bs1 and dtr:
 maxabs=max(float(r['max_absolute_difference']) for r in bs1);maxrel=max(float(r['relative_difference']) for r in bs1)
 agreement=f'已测 bs=1 模型逐元素最大绝对差 {maxabs:.6g}，最大相对差 {maxrel:.6g}；MAE 和 DTR 的变化见下表。'
usage='旧环境训练的 bs=4 模型能否正常用，196 个 test 结构复测还没完成。'
if len(test)==6:
 ratios=[]
 for model in ['batch-4','wide-batch-4','wide-batch-4-long']:
  rr=[r for r in test if r['model']==model];ratio=float(next(r for r in rr if r['inference_bs']=='1')['test_MAE_structure_mean'])/float(next(r for r in rr if r['inference_bs']=='4')['test_MAE_structure_mean']);ratios.append(ratio)
 usage=f'旧环境训练的三个 bs=4 模型在新环境里，bs=1/bs=4 test MAE 比为 '+', '.join(number(x) for x in ratios)+'；'+('bs=1 仍明显异常。' if max(ratios)>10 else '按实际数值判断可用性。')
xla='xlafix 原问题是否回来，还没完成 GPU 验证。'
if probe:xla='新环境不带历史 XLA_FLAGS 的单结构 fp64 推理'+('成功，未重现算法索引越界；本次没有验证训练场景。' if probe['success'] else '失败，详细错误见日志；需区分是不是原来的算法索引越界。')
text='\n'.join([bs,agreement,usage,xla])+'\n\n'
text+='Python 3.12.12；deepx-pack 1.3.2 来自原来的同一只 wheel，SHA256 e04065580c50897500c4a7fe1897641326f2cfdf0ae725e7ba83499f5a53eed1。无依赖冲突，不改旧环境，不训练。\n\n'
if (B/'env-diff.csv').exists():
 changed=[r for r in rows('env-diff.csv') if r['changed']=='True'];text+='两个环境变化的包（完整逐包对照见 env-diff.csv）：\n\n'+table(changed,['package','old_version','new_version'])+'\n\n'
text+='缓存单独限额 8 GiB。额外的 filelock 4.1.0 只装在本实验 cache-helper 目录，为新进程提供缓存锁；三个环境的安装目录都未因此改动。首次冒烟进程启动时没有这个辅助包，因此该进程跳过持久缓存，数值计算照常完成。\n\n'
text+='判读标准在推理前写入 protocol.json：两模型 T1 的 n≥2 和 T2 伴随影响都 ≤1e-10 才支持依赖原因；仍是 1e-2 量级则不支持；中间数值如实报告。推理是否 bs 无关与旧 bs=4 模型能否使用分开判断。\n\n'
if t1:text+='T1，H(n) 相对 H(1) 的差异：\n\n'+table(t1,['model','n','old_relative_difference','new_relative_difference','old_DFT_MAE','new_DFT_MAE'])+'\n\n'
if t2:text+='T2，伴随结构和顺序：\n\n'+table(t2,['model','combination','relative_to_single','relative_to_duplicate','relative_to_pair32'])+'\n\n'
if sc:text+='超胞对应块：\n\n'+table(sc,['cell','old_relative_prediction_difference','relative_prediction_difference','DFT_MAE'])+'\n\n'
if bs1:
 summarized=[]
 for model in dict.fromkeys(x['model'] for x in bs1):
  rr=[r for r in bs1 if r['model']==model];summarized.append(dict(model=model,max_absolute_difference=number(max(float(r['max_absolute_difference']) for r in rr)),max_relative_difference=number(max(float(r['relative_difference']) for r in rr)),old_validation_MAE=number(sum(float(r['old_MAE']) for r in rr)/len(rr)),new_validation_MAE=number(sum(float(r['new_MAE']) for r in rr)/len(rr))))
 text+='bs=1，每个模型同样四个 validation 结构，逐元素对照：\n\n'+table(summarized,list(summarized[0]))+'\n\n'
if dtr:text+='每模型一个结构的 wide DTR，复用 storage-slim 新入口的 4 个方位角 × 全部磁性原子算术均值，stats-only，GPU 推理、CPU 统计：\n\n'+table(dtr,list(dtr[0]))+'\n\n'
if test:
 text+='三个 bs=4 训练模型，196 个 test 结构，保持旧实验 fp32/顺序/尾批/MAE 口径；不能把这些结果写成 fp64：\n\n'+table(test,['model','inference_bs','structures','precision','old_test_MAE','test_MAE_structure_mean','test_MAE_pooled'])+'\n\n'
if (B/'checkpoint-comparison.json').exists():text+='参数树逐叶按 dtype、shape 和字节 SHA256 对照：\n\n'+table(json.loads((B/'checkpoint-comparison.json').read_text()),['model','old_success','new_success','leaf_count','all_leaf_hashes_identical'])+'\n\n'
text+='xlafix 修的是 cuBLASLt plan 缓存中的算法列表被缩短，引发 `Algorithm index is out of range: 2 >= 1`。补丁统一请求完整算法列表并修正缓存失效条件。历史 flags 为 `--xla_gpu_enable_command_buffer= --xla_gpu_enable_cublaslt=false`；T1/T2 等对照保留这些设置，另做不带 flags 的冒烟。无训练测试，不能保证所有训练场景。\n\n'
if smoke:text+=f"带历史 flags 的 GPU fp64 冒烟：{smoke['success']}，设备 {smoke['runtime']['devices']}。\n\n"
if (B/'execution.json').exists():
 execution=json.loads((B/'execution.json').read_text());text+='执行状态：'+json.dumps(execution,ensure_ascii=False)+'\n\n'
if (B/'preservation-check.json').exists():
 pr=json.loads((B/'preservation-check.json').read_text());text+=f"保护清单 {len(pr['before'])} 个文件；结束 hash 核验：{pr.get('unchanged','待完成')}。HANDOFF 未更新；原始 Hamiltonian 不保存在 /share。\n"
(B/'results.md').write_text(text)
if t1:
 import matplotlib;matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 fig,ax=plt.subplots(figsize=(7,4))
 for model in ['A','B']:
  rr=[r for r in t1 if r['model']==model]
  for tag,col,style in [('old','old_relative_difference','--'),('stable','new_relative_difference','-')]:ax.plot([int(r['n']) for r in rr],[float(r[col]) for r in rr],marker='o',linestyle=style,label=model+' '+tag)
 ax.set(xlabel='Copies / batch size n',ylabel='Relative Frobenius difference to H(1)',xticks=[1,2,3,4,5,6,8]);ax.grid(alpha=.25);ax.legend();fig.tight_layout();fig.savefig(B/'T1.png',dpi=180);fig.savefig(B/'T1.pdf');plt.close(fig)
if t2:
 import matplotlib;matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 fig,ax=plt.subplots(figsize=(7,4));names=[r['combination'] for r in t2 if r['model']=='A'];xx=np.arange(len(names)) if False else list(range(len(names)))
 for model,off in [('A',-.18),('B',.18)]:ax.bar([v+off for v in xx],[float(r['relative_to_single']) for r in t2 if r['model']==model],width=.36,label=model)
 ax.set(xticks=xx,xticklabels=names,ylabel='Relative difference to single structure');ax.legend();fig.tight_layout();fig.savefig(B/'T2.png',dpi=180);fig.savefig(B/'T2.pdf');plt.close(fig)
if sc:
 import matplotlib;matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 fig,ax=plt.subplots(figsize=(5,4));r=sc[0];ax.bar(['old','stable'],[float(r['old_relative_prediction_difference']),float(r['relative_prediction_difference'])]);ax.set(ylabel='2x1x1 vs primitive relative difference');fig.tight_layout();fig.savefig(B/'supercell.png',dpi=180);fig.savefig(B/'supercell.pdf');plt.close(fig)
