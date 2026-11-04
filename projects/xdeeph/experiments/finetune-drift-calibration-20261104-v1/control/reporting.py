from pathlib import Path
import json,csv,math,hashlib
import numpy as np
E=Path(__file__).resolve().parents[1];C=E/'control'
def load(p):return json.loads(Path(p).read_text())
def main():
 import matplotlib
 matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 rows=[];dist={r['id']:r for r in load(C/'weight-distance.json')}
 for m in load(C/'models.json'):
  split=load(m['split']);vals=[]
  for chunk in [6,7]:
   root=E/'metrics'/m['id']/'inference'/f'{chunk:03d}'/'structures'
   for sid in (split['train']+split['validate'])[chunk*50:(chunk+1)*50]:vals.append(load(root/f'{sid}.json')['supervised_MAE'])
  assert len(vals)==100 and np.isfinite(vals).all();d=dist[m['id']]
  rows.append(dict(multiplier=m['multiplier'],learning_rate=m['lr'],epoch=m['new_epoch'],checkpoint_epoch=m['epoch'],relative_distance=d['overall']['relative_distance'],cosine=d['overall']['cosine'],validation_MAE_eV=float(np.mean(vals))))
 rows.sort(key=lambda r:(r['multiplier'],r['epoch']))
 assert len(rows)==12
 reset=load(C/'optimizer-reset-verification.json');assert len(reset)==12 and all(r['fresh_optimizer_verified'] for r in reset)
 source=load(C/'source-sha256-before.json');assert all(hashlib.sha256(Path(p).read_bytes()).hexdigest()==h for p,h in source.items())
 (C/'source-sha256-after-all.json').write_text(json.dumps(dict(unchanged=True,files=source),indent=2)+'\n')
 with (E/'metrics.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
 good=[f"{r['multiplier']}× / {r['epoch']} epoch" for r in rows if r['relative_distance']<.0404]
 txt='支持从已有权重微调；实测相对距离 <4.04% 的组合：'+('、'.join(good) if good else '无')+'。\n\n'
 txt+='使用原生 continued 与 new_optimizer=true，从NiBr2 double-long epoch1246加载params，新建Muon优化器状态并使用新固定学习率。原始checkpoint/runs/实验不改；兼容副本只补充旧配置缺少的vr_focus_size=256，未修改加密包或替换其运行时函数。机制、失败首试和兼容副本hash记录见control/init-mechanism.md及control/private-copy-check.json。\n\n'
 txt+='新优化器状态已通过保存点计数核实：5/10/15/20新epoch对应1500/3000/4500/6000次更新；逐状态路径见control/optimizer-reset-verification.json。三组首轮Val-Loss分别为2.893615e-5、2.896627e-5、2.906021e-5，与1246记录同量级；原随机初始化epoch1为0.2047593。\n\n'
 txt+='1× = 2.3603893350809812e-7（原训练最后实记epoch1322的LR）；3× = 7.081168005242943e-7；10× = 2.3603893350809813e-6。训练保持原fp32、bs1、模型、损失、Muon其他超参数、dataloader和split。保存点相对epoch1246计算，整体与逐顶层模块float64累加结果见control/weight-distance.json。\n\n'
 txt+='|学习率倍数|学习率|新epoch|相对距离|余弦|验证H MAE / μeV|\n|---|---:|---:|---:|---:|---:|\n'
 for r in rows:txt+=f"|{r['multiplier']}×|{r['learning_rate']:.12g}|{r['epoch']}|{100*r['relative_distance']:.9g}%|{r['cosine']:.12g}|{1e6*r['validation_MAE_eV']:.9g}|\n"
 txt+='\n![权重漂移随epoch变化](drift-vs-epoch.png)\n\n'
 txt+='验证集H MAE沿用父实验冻结协议：完整100验证结构、fp64、bs1/by_structure和原完整dataloader，磁矩按相同训练范围截断并逐chunk保留clipped-moments.json，厄米后处理后的有效监督复数矩阵元逐结构MAE均值。epoch1246参考H MAE=28.0641544 μeV，来源weight-interpolation-radius-20261104-v1/report.md；其训练日志Val-Loss=2.916450e-5，不与后处理H MAE混用。各组首轮加载验证见control/loading-gates.json。\n\n'
 txt+='本实验在原数据上续训，只标定“学习率与轮数对应的权重移动量”，不证明其它任务微调有效或任务向量可加减。4.04%仅作前实验离散采样半径的筛选参考，存在方向依赖，不是安全保证。没有评估冻结J、运行DFT或重新训练原模型。最终原29个保护文件hash全部不变（control/source-sha256-after-all.json）。\n'
 fig,ax=plt.subplots(figsize=(7,4.5))
 for mult in [1,3,10]:
  rs=[r for r in rows if r['multiplier']==mult];ax.plot([0]+[r['epoch'] for r in rs],[0]+[100*r['relative_distance'] for r in rs],'-o',label=f'{mult}x LR')
 ax.axhline(4.04,color='black',ls='--',label='4.04% reference');ax.set(xlabel='New training epoch',ylabel='Relative parameter distance (%)',xticks=[0,5,10,15,20]);ax.legend();ax.grid(alpha=.2);
 zoom=ax.inset_axes([.10,.36,.48,.48]);
 for mult in [1,3,10]:
  rs=[r for r in rows if r['multiplier']==mult];zoom.plot([0]+[r['epoch'] for r in rs],[0]+[100*r['relative_distance'] for r in rs],'-o',markersize=3)
 zoom.set(title='Detail: 0–0.13%',xlabel='Epoch',ylabel='Distance (%)',xticks=[0,5,10,15,20],ylim=(0,.13));zoom.tick_params(labelsize=7);zoom.grid(alpha=.2);fig.tight_layout();fig.savefig(E/'drift-vs-epoch.png',dpi=180);plt.close(fig)
 (E/'report.md').write_text(txt)
 (C/'status.json').write_text(json.dumps(dict(status='complete',saved_points=len(rows)),indent=2)+'\n')
if __name__=='__main__':
 try:main()
 except Exception as exc:
  (C/'status.json').write_text(json.dumps(dict(status='stopped_measurement_error',error=repr(exc)),indent=2)+'\n')
  (E/'report.md').write_text('支持已有权重微调，三组首轮加载门槛通过；本次测量未完成，不能列出 <4.04% 的组合。\n\n测量/完整性检查停止：'+repr(exc)+'\n\n详见control/status.json、各提交记录与logs/，已有训练checkpoint和测量结果全部保留。\n')
  raise
