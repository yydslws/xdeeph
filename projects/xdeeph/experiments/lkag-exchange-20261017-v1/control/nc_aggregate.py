"""Paired structure bootstrap of the declared noncollinear response, no refits."""
import os
os.environ['PYTHONDONTWRITEBYTECODE']='1'
import json,csv,hashlib,shutil
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
import numpy as np
from prepare import E,R,C,save,sha
MS=json.loads((C/'models.json').read_text());SEL=json.loads((C/'selection.json').read_text())
def load(p):return json.loads(p.read_text())
def source(m,si):
 mi=MS.index(m);return E/'noncollinear'/('pilot' if mi in [0,8] and si==0 else 'full')/m['id']/SEL[m['material']]['selected'][si]['id']
def ci(x):return np.percentile(x,[2.5,97.5],axis=0)
def fmt(x,interval):return f'{x:.5f} [{interval[0]:.5f}, {interval[1]:.5f}]'
def write_csv(path,rows):
 with path.open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def aggregate():
 rng=np.random.default_rng(20261017);draw=rng.integers(0,4,size=(2000,4));tables=[];ratios=[];oracles=[];diagnostics=[];inputs={};dft={};cache={};modelsummary=[];allr=[]
 for m in MS:
  material=m['material'];r=[]
  for si in range(4):
   root=source(m,si);assert load(root/'completion.json')['done'],root
   data={n:load(root/n/'result.json') for n in ['DFT','model','oracle']};r.append(data);allr.append((m,si,root,data))
   for n,v in data.items():
    assert v['converged'];inputs[str(root/n/'result.json')]=sha(root/n/'result.json');diagnostics.append(dict(material=material,model=m['id'],structure=SEL[material]['selected'][si]['id'],variant=n,k=v['k'],contour=v['contour'],gap_eV=v['gap_eV'],torque_rms_meV=v['torque_rms_meV'],torque_max_meV=v['torque_max_meV'],isotropic_residual_mean=v['residual_mean'],field_transverse_mean=float(np.mean([a['transverse_field_fraction'] for a in v['field_audit']]))))
  df=np.array([a['DFT']['J_meV'] for a in r]);model=np.array([a['model']['J_meV'] for a in r]);oracle=np.array([a['oracle']['J_meV'] for a in r]);df=np.c_[df,df[:,0]+df[:,2]];model=np.c_[model,model[:,0]+model[:,2]];oracle=np.c_[oracle,oracle[:,0]+oracle[:,2]]
  if material in dft:
   # Different adaptive grids may differ within the declared 1% threshold.
   dev=np.max(abs(df-dft[material])/np.maximum(abs(dft[material]),.01));assert dev<.02,(material,dev,'DFT duplicates not consistent')
  else:dft[material]=df
  # Use paired DFT from the identical task; preserve any small discretization
  # differences in the ratios instead of substituting a different model's grid.
  for n,values in [('DFT',df),('model',model),('oracle',oracle)]:
   avg=values.mean(0);bs=values[draw].mean(1);interval=ci(bs)
   for j,name in enumerate(['J1','J2','J3','J13']):
    if name=='J13' and material=='CrI3':continue
    tables.append(dict(material=material,model=m['id'],variant=n,coefficient=name,J_meV=float(avg[j]),ci95_low_meV=float(interval[0,j]),ci95_high_meV=float(interval[1,j]),structures=4,bootstrap=2000))
  bdf=df[draw].mean(1);bm=model[draw].mean(1);bo=oracle[draw].mean(1);main=3 if material=='NiBr2' else 0
  for n,values,bs in [('model',model,bm),('oracle',oracle,bo)]:
   ratio=values.mean(0)/df.mean(0);br=bs/bdf;interval=ci(br)
   for j,name in enumerate(['J1','J2','J3','J13']):
    if name=='J13' and material=='CrI3':continue
    ratios.append(dict(material=material,model=m['id'],variant=n,coefficient=name,ratio=float(ratio[j]),ci95_low=float(interval[0,j]),ci95_high=float(interval[1,j]),DFT_bootstrap_crosses_zero=bool(bdf[:,j].min()<=0<=bdf[:,j].max())))
  for j,name in enumerate(['J1','J2','J3','J13']):
   if name=='J13' and material=='CrI3':continue
   fraction=1-abs(oracle.mean(0)[j]-df.mean(0)[j])/max(abs(model.mean(0)[j]-df.mean(0)[j]),1e-15);fb=1-abs(bo[:,j]-bdf[:,j])/np.maximum(abs(bm[:,j]-bdf[:,j]),1e-15);interval=ci(fb);oracles.append(dict(material=material,model=m['id'],coefficient=name,error_removed=float(fraction),ci95_low=float(interval[0]),ci95_high=float(interval[1]),interpretation='strong' if fraction>=.8 else 'major' if fraction>=.5 else 'not_major'))
  cache[m['id']]=dict(dft=df,model=model,oracle=oracle)
 write_csv(E/'lkag-J.csv',tables);write_csv(E/'lkag-ratios.csv',ratios);write_csv(E/'lkag-oracle.csv',oracles);write_csv(E/'lkag-diagnostics.csv',diagnostics);save(E/'noncollinear/aggregate-inputs-sha256.json',inputs)
 # Old numbers are quoted, never refitted or overwritten.
 vp=R/'experiments/onsite-shift-correction-20261017-v1/corrected-J-ratios.csv';dp=R/'experiments/onsite-shift-diagnosis-20261017-v2/band-window-J1.csv';save(E/'noncollinear/old-comparison-before.json',{str(p):sha(p) for p in [vp,dp]})
 with vp.open() as f:old=list(csv.DictReader(f))
 with dp.open() as f:win=list(csv.DictReader(f))
 # DFT comparison uses unordered-bond coefficients, as in the old CrI3 fit.
 crd=dft['CrI3'][:,0].mean()*2;nearval=abs(crd-5.38)/5.38<.3;nearall=abs(crd-24.6)/24.6<.3;which='价带口径' if nearval and not nearall else '全部占据带口径' if nearall and not nearval else '两者' if nearall and nearval else '两种旧口径均不接近'
 opening=f'DFT 的非共线冻结交换场响应给出 CrI3 无序键 J1={crd:.4f} meV，按预设30%数值门槛，{which}（旧值5.38/24.6 meV）；参考态与定义不同，该比较不证明任一窗口物理正确。'
 vals=[]
 for mat in ['NiBr2','CrI3']:
  name='J13' if mat=='NiBr2' else 'J1';rr=[v['ratio'] for v in ratios if v['material']==mat and v['variant']=='model' and v['coefficient']==name];vals.append(f"{mat} {name}/DFT={min(rr):.3f}–{max(rr):.3f}")
 lines=[opening,'新定义下，模型的'+ '，'.join(vals)+'；它们是现有非共线参考态附近的各向同性投影，完整切向张量和残差同时报告。','','用户授权后改用非共线方案；方法在材料计算前追加至 `control/predeclared.md`。最初共线输入阻塞记录保留，已由本次实际计算替代；没有新DFT或训练。','','主J定义：K为完整spinor Green函数的2×2切向混合响应，M=TiᵀTj，J=−(K:M)/(2M:M)，E=−Σ有序对Jij ei·ej。单个参考态不能唯一恢复完整3×3交换张量，故不输出任意补全的trace/3。SOC保留在完整H/G，扰动仅旋转磁性原子onsite的时间反演奇纵向交换场；其它onsite及hopping固定。这是磁力定理冻结势近似，不是自洽总能量映射。','','主表单位meV，有序对/单位磁矩方向；每材料4个配对validation结构，结构bootstrap2000次，95%百分位区间。n=4仅描述所选小样本。','','| 材料/来源 | J1 [95%] | J2 [95%] | J3 [95%] | Ni J1+J3 [95%] |','|---|---|---|---|---|']
 for mat in ['NiBr2','CrI3']:
  first=next(m for m in MS if m['material']==mat);items=[(mat+' DFT',first['id'],'DFT')]+[(m['id'],m['id'],'model') for m in MS if m['material']==mat]
  for label,model,n in items:
   nums=[]
   for co in ['J1','J2','J3','J13']:
    if co=='J13' and mat=='CrI3':nums.append('—');continue
    row=next(t for t in tables if t['model']==model and t['variant']==n and t['coefficient']==co);nums.append(fmt(row['J_meV'],[row['ci95_low_meV'],row['ci95_high_meV']]))
   lines.append('| '+label+' | '+' | '.join(nums)+' |')
 lines += ['','模型比值及oracle对照：Ni为J13，Cr为J1；旧比值引用原100/196 validation拟合，当前为4个非共线参考态的冻结场响应，不能把方法改变全部归因于能带窗口。','','| 模型 | 新J/DFT [95%] | oracle/DFT [95%] | oracle消除误差比例 | 旧价带J/DFT | 旧全部占据J/DFT |','|---|---|---|---:|---:|---:|']
 for m in MS:
  model=m['id'];co='J13' if m['material']=='NiBr2' else 'J1';rr=next(v for v in ratios if v['model']==model and v['coefficient']==co and v['variant']=='model');oo=next(v for v in ratios if v['model']==model and v['coefficient']==co and v['variant']=='oracle');fr=next(v for v in oracles if v['model']==model and v['coefficient']==co);ov=next(v for v in old if v['model']==model and v['variant']=='uncorrected');av='未报'
  if m['material']=='CrI3':
   ov=next(v for v in win if v['model']==model and v['variant']=='uncorrected' and v['window']=='valence_113_280');av=f"{float(next(v for v in win if v['model']==model and v['variant']=='uncorrected' and v['window']=='all_occupied')['ratio']):.6f}"
  lines.append(f"| {model} | {fmt(rr['ratio'],[rr['ci95_low'],rr['ci95_high']])} | {fmt(oo['ratio'],[oo['ci95_low'],oo['ci95_high']])} | {fr['error_removed']:.1%} | {float(ov['ratio']):.6f} | {av} |")
 lines+=['','Oracle按旧实验相同子空间替换δS（Ni d/Br p；Cr d/I s/I p），未直接改变旋转交换场Bi，效果来自G变化。≥50%/≥80%的误差消除依次称主要/强解释；负值表示变差。逐壳系数及区间在 `lkag-oracle.csv`。不能用旧oracle成功推定新定义下仍由onsite主导。','','转矩与非Heisenberg残差：非零一阶转矩表明参考构型不是该冻结场能量的驻点；残差||K+2JM||/||K||大时，主J仅为各向同性投影，不能描述完整张量。','','| 材料/变体 | 转矩RMS范围(meV) | 各向同性投影残差均值范围 |','|---|---:|---:|']
 for mat in ['NiBr2','CrI3']:
  for n in ['DFT','model','oracle']:
   ds=[d for d in diagnostics if d['material']==mat and d['variant']==n];tt=[v['torque_rms_meV'] for v in ds];re=[v['isotropic_residual_mean'] for v in ds];lines.append(f'| {mat}/{n} | {min(tt):.5f}–{max(tt):.5f} | {min(re):.4f}–{max(re):.4f} |')
 lines += ['','NiBr2 J1/J3保留晶格位移标签分别积分，不再用3×3磁构型回归拆分。它们是当前周期非共线超胞附近的响应，不是已验证的FM原胞交换；因此这回答了局域响应能否分辨J1/J3，尚不能验证旧螺旋最低波矢的物理正确性。','','数值验证：每个结果均有k与围道加密检查，J及各壳K的变化均须<1%；逐步收敛记录在各任务 `convergence.json`。小非共线/SOC/非正交体系的混合有限差分和转矩检查通过；共线极限恢复原LKAG；独立12站点环与原胞Bloch法对R=1/2/3的响应分别核对通过。详见 `noncollinear-method-checks.json`、`periodic-image-check.json`。TB2J项目环境和本地wheel不可用，未交叉核对。','','参考结构：']
 for mat,s in SEL.items():lines.append(f"- {mat}："+', '.join(v['id'] for v in s['selected'])+'。')
 lines+=['','旧CrI3 J是无序键系数，绝对比较用2×新J；旧Ni含μB²归一，绝对值需另换算，表中仅比值并列。新DFT与旧24.6/5.38 meV参考集合不同，不宣称已证明旧两种带能量回归之一等同物理交换。','','onsite旧线只汇总、不重算，见 `closeout.md`。']
 (E/'report.md').write_text('\n'.join(lines)+'\n')
 return dict(tables=tables,ratios=ratios,oracles=oracles,diagnostics=diagnostics,task_count=len(allr))
if __name__=='__main__':aggregate()
