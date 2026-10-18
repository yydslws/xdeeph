"""Publish only this audit's appended section from completed saved statistics."""
import os
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
from pathlib import Path
import csv,json,hashlib
from datetime import datetime,timezone,timedelta
import numpy as np
E=Path(__file__).resolve().parents[1];S=E/'supplementary';O=S/'exclusion';os.environ['MPLCONFIGDIR']=str(S/'matplotlib-cache')
def load(p):return json.loads(p.read_text())
def save(p,d):p.write_text(json.dumps(d,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
def f(v):return 'NA' if v is None else f'{v:.9g}'
def ci(r,prefix):
 a,b=r[prefix+'_CI95_low'],r[prefix+'_CI95_high'];return '' if a is None else f' [{f(a)}, {f(b)}]'
def main():
 checks=load(O/'sha256-end.json');assert checks['all_unchanged']
 source=E/'control/exclusion_metrics.py';assert hashlib.sha256(source.read_bytes()).hexdigest()==checks['files'][str(source)]
 metrics=load(O/'metrics.json');scans=[];pending=[]
 for sid in ['129','4','171']:
  for model in ['NiBr2-G96-long','NiBr2-B20-long']:
   root=S/'scans'/sid/model
   if not (root/'completion.json').exists() or not load(root/'completion.json')['done']:pending.append(sid+'/'+model);continue
   d=load(root/'statistics.json');assert len(d['rows'])==22 and abs(d['original_control_difference_eV'])<1e-8
   assert load(root/'protection/sha256-after.json')['all_unchanged'] and load(root/'run/receipt.json')['scratch_deleted']
   scans.append(d)
   rs=[{k:v for k,v in r.items() if k!='onsite_scalars_eV'} for r in d['rows']]
   with (root/'scan.csv').open('w') as h:
    w=csv.DictWriter(h,fieldnames=list(rs[0]));w.writeheader();w.writerows(rs)
 if scans:
  import matplotlib
  matplotlib.use('Agg')
  import matplotlib.pyplot as plt
  fig,axes=plt.subplots(2,3,figsize=(16,8),squeeze=False,layout='constrained')
  for col,sid in enumerate(['129','4','171']):
   for d in [d for d in scans if d['structure']==sid]:
    grid=d['rows'][1:];x=[r['magnitude_muB'] for r in grid];label=d['model'];line=axes[0,col].plot(x,[r['target_scalar_eV'] for r in grid],'o-',ms=3,label=label)[0];color=line.get_color();orig=d['rows'][0]
    axes[0,col].scatter([orig['magnitude_muB']],[orig['target_scalar_eV']],color=color,marker='*',s=110)
    axes[1,col].plot(x,[r['energy_minus_original_eV'] for r in grid],'o-',ms=3,label=label,color=color);axes[1,col].scatter([orig['magnitude_muB']],[0],color=color,marker='*',s=110)
    for ax in axes[:,col]:ax.axvline(d['training_lower_muB'],color='k',ls=':',alpha=.5)
   axes[0,col].set_title('Structure '+sid+(' / target Ni d' if sid=='129' else ' / target Br p'))
   axes[0,col].set_ylabel('Onsite spin-independent scalar (eV)');axes[1,col].set_ylabel('Band energy - original (eV)')
   for ax in axes[:,col]:ax.grid(alpha=.2);ax.legend(fontsize=8) if ax.lines else None;ax.set_xlabel('Target magnitude (mu_B)');ax.ticklabel_format(axis='x',style='plain',useOffset=False)
  fig.savefig(S/'moment-scans.png',dpi=170);fig.savefig(S/'moment-scans.pdf');plt.close(fig)
  fig,axes=plt.subplots(1,3,figsize=(16,4),layout='constrained')
  for col,sid in enumerate(['129','4','171']):
   for d in [d for d in scans if d['structure']==sid]:axes[col].plot([r['magnitude_muB'] for r in d['rows'][1:]],[r['band_energy_eV'] for r in d['rows'][1:]],'o-',ms=3,label=d['model'])
   axes[col].set_title('Structure '+sid);axes[col].set_xlabel('Target magnitude (mu_B)');axes[col].set_ylabel('Absolute band energy (eV)');axes[col].grid(alpha=.2);axes[col].legend(fontsize=8);axes[col].ticklabel_format(axis='x',style='plain',useOffset=False)
  fig.savefig(S/'moment-band-energy.png',dpi=170);fig.savefig(S/'moment-band-energy.pdf');plt.close(fig)
 # Complete reviewable table, including unchanged entries and metrics without a prior interval.
 t='# 剔除越界构型后的逐指标对照\n\n变化=剔除后−原值；百分比为abs(变化)/(原95%区间完整宽度)。NA表示原表没有可用区间或区间宽度为0；新CI为2000次原口径结构bootstrap，配对回归采用按构型bootstrap。原表无CI的量不进行10%判读。\n\n'
 for ex in sorted({r['experiment'] for r in metrics}):
  t+='## '+ex+'\n\n|模型|变体/系数|指标|原值 [95%]|剔除后 [95%]|变化|原区间宽度占比|超过10%|样本数|\n|---|---|---|---|---|---:|---:|---|---|\n'
  for r in [r for r in metrics if r['experiment']==ex]:
   pct=r['change_over_original_CI_width'];flag=r['exceeds_10percent_original_CI_width'];t+='| '+' | '.join([r['model'],r['variant']+'/'+r['coefficient'],r['metric'],f(r['original'])+ci(r,'original'),f(r['after_exclusion'])+ci(r,'after'),f(r['change']),'NA' if pct is None else f'{100*pct:.4f}%','NA' if flag is None else '是' if flag else '否',str(r['n_original'])+'→'+str(r['n_retained'])])+' |\n'
 (O/'main-tables.md').write_text(t)
 conclusion='NiBr₂的LKAG、onsite validation及frozen/full主表数值会随剔除越界构型而改变，且多项变化超过原95%区间宽度的10%；MAE/J审计直接使用的300构型训练归因表及CrI₃数值不变，onsite full仍仅1/10模型通过。'
 text='\n\n## 追加：大小扫描与剔除越界构型敏感性\n\n'+conclusion+'\n\n'
 text+='本轮事后诊断记入control/predeclared.md；保留本报告原审计前缀，所有旧实验报告/结果/HANDOFF不变。大小扫描为用户明确授权的新CPU/fp64/bs=1推理和能带计算；以下剔除表只读旧逐结构结果，没有重推理/重算谱，也未重训练校正器。\n\n'
 text+='### 单原子大小扫描\n\n每结构两模型、21点加原值控制；仅改指定单原子的大小，方向、flag及其它输入固定。相邻步长0.0002 μB，中心点为同元素训练下界；给出全扫描范围与最大相邻步差作为“悬崖/跳变”的定量诊断，有限步差不证明不连续。4号原始Br大小略低于21点左端，另有原值控制点覆盖。\n\n'
 text+='|构型/原子|模型|训练下界(μB)|最大相邻能量步差(eV)|全扫描能量范围(eV)|目标标量最大相邻步差(eV)|截断后能量变化(eV)|截断后目标标量变化(eV)|\n|---|---|---:|---:|---:|---:|---:|---:|\n'
 for d in scans:text+='| '+' | '.join([d['structure']+'/'+str(d['atom_index'])+' '+d['category'],d['model'],f(d['training_lower_muB']),f(d['max_adjacent_energy_change_eV']),f(d['scan_energy_range_eV']),f(d['max_adjacent_scalar_change_eV']),f(d['clipped_energy_change_eV']),f(d['clipped_scalar_change_eV'])])+' |\n'
 for name in pending:text+='| '+name+' | 等待完成 | NA | NA | NA | NA | NA | NA |\n'
 if scans:text+='\n![磁矩大小、目标onsite标量及能带变化]('+str(S/'moment-scans.png')+')\n\n[绝对能带能量曲线]('+str(S/'moment-band-energy.png')+')。\n'
 if len(scans)==6:
  ni=[d for d in scans if d['structure']=='129'];br=[d for d in scans if d['structure']!='129']
  text+='\n129的Ni d标量与能量在下界附近有eV级陡变，截断能量变化分别为 '+', '.join(f(d['clipped_energy_change_eV'])+' eV（'+d['model']+'）' for d in ni)+'。Br的4/171在原magnetic_flag=0条件下，全部21点能量与目标Br p标量的步差及截断变化'+('均为数值0，未观察到悬崖' if all(d['max_adjacent_energy_change_eV']==0 and d['max_adjacent_scalar_change_eV']==0 for d in br) else '见上表')+'。这区分了“原始大小超出经验范围”和“实际模型对该大小敏感”；剔除Br构型仍会因改变采样而改变统计量，不能据此认定Br输入有故障。\n'
 text+='\n### 主表剔除对照\n\n统一剔除NiBr2原构型129、4、171、264；LKAG实际删129（4→3），onsite validation删129和4（100→98），frozen/full 500对删除任一端越界的7对（500→493）。区间比较采用**原95%区间的完整宽度**，不是半宽；下面“宽度占比”=abs(变化)/原区间宽度。无原区间的MAE/RMS只给差值，详表标NA。所有可复算原点估计先复现；新统计条件于删除后的样本，不是校正输入后重新推理的结果。\n\n'
 selections=[('LKAG：NiBr2 J13/DFT',lambda r:r['experiment']=='lkag-exchange' and r['metric']=='J_over_DFT' and r['variant']=='model' and r['coefficient']=='J13' and r['model'].startswith('NiBr2')),('Onsite：full J/DFT',lambda r:r['experiment']=='onsite-shift-correction' and r['metric']=='J_over_DFT' and r['variant']=='full'),('Frozen/full：局部K_full/K_frozen',lambda r:r['experiment']=='frozen-vs-full-response/local' and r['metric']=='K_full_over_frozen'),('Frozen/full：500对斜率与R²（按构型CI）',lambda r:r['experiment']=='frozen-vs-full-response/pairs-500')]
 for title,predicate in selections:
  text+='#### '+title+'\n\n|模型/指标|原值 [95%]|剔除后 [95%]|变化|宽度占比|超过10%|\n|---|---|---|---:|---:|---|\n'
  for r in [r for r in metrics if predicate(r)]:
   pct=r['change_over_original_CI_width'];flag=r['exceeds_10percent_original_CI_width'];text+='| '+' | '.join([r['model']+'/'+r['metric'],f(r['original'])+ci(r,'original'),f(r['after_exclusion'])+ci(r,'after'),f(r['change']),'NA' if pct is None else f'{100*pct:.2f}%','NA' if flag is None else '是' if flag else '否'])+' |\n'
 text+='\nOnsite full的Ni六模型中，seed43、G160、B16、B20的比值变化超过原宽度10%；G96 seed42约8.80%、seed44约4.19%，未超过。G96 seed42 full由0.928205变0.909188，仍满足点估计门槛，Cr四模型不变，因此full通过数仍为1/10。without_onsite消融中G96 seed42/G160/B16由原通过转为不通过；这不改变full的原主判读。\n\n'
 text+='LKAG六Ni模型J13/DFT原接近1的判断保持，但六个点变化均约原宽度31–32%，不可写成“数值不受影响”。Frozen/full G96局部K比值变化超过10%，B20约7.77%未超过；配对relax与net的斜率/R²两模型均超过10%。500对原主表的按对区间与事后补充的按构型区间均另列于完整对照，主结论采用按构型区间。\n\n'
 text+='MAE/J直接common-reference主表及Ni/Cr旧分解没有越界成员，故其归因比值、贡献及训练CV结果不变；该审计引用的onsite validation数字随本轮onsite表变化，逐条在mae-j-reference-audit/reused-validation列出。没有用训练外大小扫描的能量替换旧逐结构能量。原frozen/full seed43、seed44、G160、B16局部主表未完成，没有可比的原点估计/95%区间，已列original-incomplete-local.json，不冒充已完整重算。\n\n'
 text+='[完整逐指标主表（含LKAG J1/J2/J3/J13、DFT/model/oracle，onsite全部变体/MAE/RMS，frozen局部/全局/闭合/能量块）]('+str(O/'main-tables.md')+')；[CSV]('+str(O/'metrics.csv')+')。开始/结束来源SHA256见exclusion及各扫描protection目录，逐点输入读回核对及节点scratch清理receipt同时保存。原frozen补充跟随器会定时更新时间戳，本轮净差输入使用本目录不可变快照，并独立检查所用Ni数值payload一致；来源捕获/结束哈希见live-source-snapshot-check.json，未干预原跟随器。\n'
 (S/'report-section.md').write_text(text)
 report=E/'report.md';marker='\n\n## 追加：大小扫描与剔除越界构型敏感性\n\n';current=report.read_text();prefix=current.split(marker)[0];report.write_text(prefix+text)
 cp=load(E/'completion.json');cp['supplementary']=dict(done=not pending,scans_completed=len(scans),scan_tasks_expected=6,exclusion_done=load(O/'completion.json')['done'],metrics=len(metrics),conclusion=conclusion,report=str(report),pending=pending);save(E/'completion.json',cp)
 save(S/'completion.json',cp['supplementary']);save(S/'scan-summary.json',[{k:v for k,v in d.items() if k!='rows'} for d in scans]);assert sum(p.stat().st_size for p in E.rglob('*') if p.is_file())<2*2**30
 print('Published',len(scans),'scans; pending',pending,flush=True)
if __name__=='__main__':main()
