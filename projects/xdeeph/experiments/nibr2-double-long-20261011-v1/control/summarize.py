import os,json,csv,re
from pathlib import Path
os.environ['MPLCONFIGDIR']=str(Path(__file__).resolve().parent/'mpl')
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
R=Path('/share/lws/projects/xdeeph');E=R/'experiments/nibr2-double-long-20261011-v1';C=E/'control';O=R/'results/summaries/basis-seeds-followup-20261010-v1/NiBr2/trajectory-report'
load=lambda p:json.loads(Path(p).read_text())
models=load(C/'evaluation-models.json');rows=[]
V2=R/'experiments/j-error-decomposition-20261012-v2'
assert load(V2/'double-long/completion.json')['done']
gaprows=list(csv.DictReader((V2/'double-long/corrected-onsite-gap.csv').open()))
newgap={(x['model'],x['quantity']):float(x['value']) for x in gaprows}

source=Path(models[0]['source_model']);history={int(e):float(v) for e,v in re.findall(r'\[train\] Epoch\s+(\d+).*?Val-Loss\s+([\d.eE+-]+)',(source.parent/'deepx.log').read_text())};final=max(history)
for m in models:
 q=load(E/'new-results/mechanism'/m['id']/'completion.json');assert q['done'];details=[]
 for key in ['Br_onsite_gap','Ni_onsite_gap','Ni_semicore_onsite_gap','Ni_valence_onsite_gap']:q[key]=newgap[(m['id'],key)]
 for d in sorted((E/'metrics/wide'/m['id']).iterdir()):
  assert load(d/'completion.json')['done'];assert load(d/'receipt.json')['scratch_deleted'];details+=list(csv.DictReader((d/'direction-residuals.csv').open()))
 assert len(details)==720;assert q['validation_mae']==history[m['epoch']]
 rows.append(dict(model=m['id'],kind=m['kind'],trajectory=m['trajectory'],epoch=m['epoch'],total_epoch=final,training_progress=m['epoch']/final,validation_mae=history[m['epoch']],DTR=float(np.mean([float(x['residual']) for x in details])),valence_exchange_ratio=q['valence_exchange_ratio'],Br_onsite_gap=q['Br_onsite_gap'],Ni_onsite_gap=q['Ni_onsite_gap'],Ni_semicore_onsite_gap=q['Ni_semicore_onsite_gap'],Ni_valence_onsite_gap=q['Ni_valence_onsite_gap']))
def write(p,rr):
 with p.open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rr[0]));w.writeheader();w.writerows(rr)
write(E/'checkpoint-metrics.csv',rows)
old=list(csv.DictReader((O/'checkpoint-metrics.csv').open()));names=['NiBr2-existing-G96','NiBr2-G96-long-seed43','NiBr2-G96-long-seed44'];old=[x for x in old if x['trajectory'] in names];assert {x['trajectory'] for x in old}==set(names)
reference_gap={}
for x in csv.DictReader((V2/'trajectory-onsite-gap-comparison.csv').open()):reference_gap[(x['trajectory'],int(x['epoch']),x['quantity'])]=float(x['new_value'])
for m in load(V2/'double-long/models.json'):
 if m.get('reference_only'):
  for key in ['Br_onsite_gap','Ni_onsite_gap','Ni_semicore_onsite_gap','Ni_valence_onsite_gap']:reference_gap[(m['trajectory'],m['epoch'],key)]=newgap[(m['id'],key)]
for x in old:
 for key in ['Br_onsite_gap','Ni_onsite_gap','Ni_semicore_onsite_gap','Ni_valence_onsite_gap']:x[key]=reference_gap[(x['trajectory'],int(x['epoch']),key)]
write(E/'reference-checkpoint-metrics-v2.csv',old)

# Actual final epoch in the old logs, not the maximum sampled checkpoint.
plan=load(R/'results/summaries/basis-seeds-followup-20261010-v1/mechanism/models.json');totals={}
for name in names:
 m=next(m for m in plan if m['trajectory']==name);log=Path(m['source_model']).parent/'deepx.log';hh=[int(e) for e in re.findall(r'\[train\] Epoch\s+(\d+)',log.read_text())];totals[name]=max(hh)
(C/'plot-normalization.json').write_text(json.dumps(dict(new_total_epoch=final,reference_total_epochs=totals,definition='epoch divided by actual final logged epoch; slower double-long LR decay makes equal epochs non-equivalent'),indent=2))
for axis in ['epoch','training_progress']:
 fig,axs=plt.subplots(5,1,figsize=(9,15),sharex=True)
 for ax,key in zip(axs,['validation_mae','DTR','valence_exchange_ratio','Br_onsite_gap','Ni_onsite_gap']):
  for name in names:
   rr=sorted([x for x in old if x['trajectory']==name],key=lambda x:int(x['epoch']));ax.plot([int(x['epoch']) if axis=='epoch' else int(x['epoch'])/totals[name] for x in rr],[float(x[key]) for x in rr],'.-',label=name+(' (retained DTR protocol)' if key=='DTR' and name=='NiBr2-existing-G96' else ''))
  rr=sorted([x for x in rows if x['kind']=='latest'],key=lambda x:x['epoch']);xx=lambda x:x['epoch'] if axis=='epoch' else x['training_progress'];ax.plot([xx(x) for x in rr],[x[key] for x in rr],'o-',color='black',label='double-long seed42')
  bb=next(x for x in rows if x['kind']=='best');ax.scatter([xx(bb)],[bb[key]],marker='*',s=120,color='red',label='double-long best');ax.set_ylabel(key);ax.grid(alpha=.3)
  if key=='valence_exchange_ratio':ax.axhline(1,ls='--',color='gray')
 axs[0].legend(fontsize=8);axs[-1].set_xlabel(axis);fig.tight_layout();fig.savefig(E/f'metrics-vs-{axis}.png',dpi=160);plt.close(fig)
periodic=sorted([r for r in rows if r['kind']=='latest'],key=lambda r:r['epoch']);last=periodic[-1];tail=periodic[-3:];slope=float(np.polyfit([x['epoch'] for x in tail],[x['valence_exchange_ratio'] for x in tail],1)[0]);oldlast=[max([x for x in old if x['trajectory']==n],key=lambda x:int(x['epoch'])) for n in names];ratios=[float(x['valence_exchange_ratio']) for x in oldlast];improvement=min(abs(1-x) for x in ratios)-abs(1-last['valence_exchange_ratio']);rising=slope>0 and tail[-1]['valence_exchange_ratio']>tail[-2]['valence_exchange_ratio']
# Predeclared descriptive rule; one seed does not establish a universal limitation.
if improvement>=0.05 and rising:
 answer='加长训练后，J13 又明显靠近了 1，最后几个点还在上升。这支持此前 J 偏小主要是训练还不够。'
elif min(ratios)-0.05<=last['valence_exchange_ratio']<=max(ratios)+0.05 and np.ptp([x['valence_exchange_ratio'] for x in tail])<=0.02:
 answer='加长训练后，J13 仍停在原 long 的水平附近，末段也基本不涨了。这更支持模型或数据存在限制，继续堆训练时间未必能解决。'
else:answer='这一轮还不能明确说 J13 偏小主要是训练不够，还是模型和数据有限制。结果没有同时满足“明显更接近 1 且末段继续上升”或“停在原 long 水平”两个预定情形。'
text=answer+'DTR 单独看，不拿它判断 J。\n\n'+f'最终周期点 epoch {last["epoch"]}：J13 比值 {last["valence_exchange_ratio"]:.6f}，MAE {last["validation_mae"]:.6g}，DTR {last["DTR"]:.6g}；Br/Ni onsite gap 为 {last["Br_onsite_gap"]:.6g} / {last["Ni_onsite_gap"]:.6g}。\n\n'+f'原 long 三条轨迹最后的 J13 比值为 {ratios}；本轮末三点斜率 {slope:.6g}/epoch。描述性“明显”预定为距 1 的误差至少再缩小 0.05，“停住”预定为末三点变化不超过 0.02；这只是一轮 seed42 实验，不是统计显著性结论。\n\n'+f'本轮 DTR 从首个周期点的 {periodic[0]["DTR"]:.6g} 变到 {last["DTR"]:.6g}。原 long 末点 DTR：'+', '.join(f'{n}={float(x["DTR"]):.6g}' for n,x in zip(names,oldlast))+'。\n\n'+ 'seed42 历史轨迹表的 DTR 标为 retained se-taylor-v1，与本轮 wide 不同，只作背景，不直接比数值；seed43/44 是相同 wide 协议。每点指标见 checkpoint-metrics.csv。两张图分别按 epoch 和 epoch ÷ 实际总 epoch 对齐；同 epoch 的学习率不同，不能直接当成同训练阶段。best 用红星单列。\n'
text+='\nBr/Ni onsite gap 的所有新旧轨迹均使用 v2 新敏感度；seed42 的5个参考点仅补测该项，不改旧结果。实际周期 checkpoint 为14，best为1322；下一周期1335晚于实际结束1322。\n'
text+='\n原 long 末点 MAE：'+', '.join(f'{n}={float(x["validation_mae"]):.6g}' for n,x in zip(names,oldlast))+'。本轮最终 MAE 与这些值的差：'+', '.join(f'{n}={last["validation_mae"]-float(x["validation_mae"]):+.6g}' for n,x in zip(names,oldlast))+'。\n'
(E/'results.md').write_text(text)
# Recheck every protected original, including original model states and inputs.
import hashlib
p=load(C/'preservation-check.json');after={}
for filename in p['before']:
 h=hashlib.sha256()
 with open(filename,'rb') as f:
  for b in iter(lambda:f.read(8*2**20),b''):h.update(b)
 after[filename]=h.hexdigest()
p.update(after_completion=after,completion_all_unchanged=after==p['before']);(C/'preservation-check.json').write_text(json.dumps(p,indent=2));assert p['completion_all_unchanged']
(C/'summary-completion.json').write_text(json.dumps(dict(done=True,epochs=final,checkpoints=len(rows),terminal_slope=slope,conclusion=answer),ensure_ascii=False,indent=2))

# This repair also protects the newly completed double-long training artifacts.
repair=load(C/'repair-20261013-protected.json')
verified={name:hashlib.sha256(Path(name).read_bytes()).hexdigest()==digest for name,digest in repair.items()}
(C/'repair-20261013-protected-after-summary.json').write_text(json.dumps(dict(all_unchanged=all(verified.values()),files=verified),indent=2))
assert all(verified.values())
