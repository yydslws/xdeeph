import os
os.environ['PYTHONDONTWRITEBYTECODE']='1'
import csv,json,shutil,ast
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
from prepare import E,R,C,save,sha
V=R/'experiments/onsite-shift-correction-20261017-v1';D=R/'experiments/onsite-shift-diagnosis-20261017-v2'
# Additional sources are fingerprinted before final table/closeout aggregation.
extra=[V/'corrected-J-ratios.csv',D/'band-window-J1.csv',R/'experiments/cri3-exchange-j-20261016-v1/fit.csv',R/'experiments/dft-rotation-check-20261014-v1/report.md',R/'experiments/nibr2-spiral-energy-20261016-v1/report.md',V/'control/learn.py',R/'experiments/cri3-exchange-j-20261016-v1/control/step1.py']
late={str(p):sha(p) for p in extra};save(C/'sha256-before-aggregation.json',late)
def rows(p):
 with p.open() as f:return list(csv.DictReader(f))
old=rows(V/'corrected-J-ratios.csv');windows=rows(D/'band-window-J1.csv');ms=json.loads((C/'models.json').read_text());sel=json.loads((C/'selection.json').read_text());method=json.loads((E/'method-checks.json').read_text());assert method['status']=='passed'
lines=['尚无法判断 DFT LKAG J1 更接近价带口径还是全部占据带口径：现有 validation 共同参考集合没有通过预注册 FM/近 FM 门槛的结构。','尚无法判断新定义下模型 J/DFT 或 onsite oracle 的效果：材料 pilot 在输入门槛处停止，未计算材料 Jij。','','实验状态：**incomplete / blocked_missing_FM_reference**；方法实现及小体系核对完成，材料计算未完成。','','已在首个结构排序、材料计算前写入 `control/predeclared.md`。每材料预定4结构、按结构2000次bootstrap；本次通过参考门槛的结构为0，因此没有bootstrap置信区间。','','参考态审计（四列magmom按flag、模长、theta°、phi°解读，再以float64还原单位向量）：','','| 材料 | validation交集 | 最优结构 | 平均单位磁矩模 | 最大偏离角 | 门槛 |','|---|---:|---|---:|---:|---|']
for mat,s in sel.items():
 b=s['best'];lines.append(f"| {mat} | {s['validation_intersection']} | {b['id']} | {b['alignment']:.6f} | {b['max_angle_deg']:.4f}° | ≤15°，失败 |")
lines += ['','这里按平均向量模排序；所有候选的平均模均小于 cos(15°)=0.965926，所以共同validation集合中不存在所有磁矩均在平均轴15°以内的参考态。完整选中四结构及轴在 `control/selection.json`，两材料实际入口返回码均为2，gate记录在 `pilot/<material>/gate.json`。最初开发时曾误把magmom四列当向量，已在任何材料H计算前纠正；最终审计只采用角度还原结果。','','旧螺旋实验明确没有DFT螺旋对照，FM来自模型构造。把validation磁矩改成FM可得到模型预测，却不能得到对应DFT H；对已有非共线DFT H作全局旋转或扔掉自旋非对角块也不能把它变成FM自洽参考。没有运行DFT。','','主表：LKAG按 E=−Σ有序对 Jij ei·ej，单位meV；每项应为均值[95%区间]。NA表示没有数值，不是0。旧比值直接引用两轮onsite实验，结构集合与本次预定4结构不同。','','| 材料/来源 | LKAG J1 [95%] | J2 [95%] | J3 [95%] | J1+J3 [95%] | LKAG/DFT | 旧价带 J/DFT | 旧全部占据 J/DFT |','|---|---|---|---|---|---|---:|---:|']
table=[]
for mat in ['NiBr2','CrI3']:
 lines.append(f'| {mat} DFT | NA | NA | NA | '+('NA' if mat=='NiBr2' else '—')+' | NA | 1 | '+('NA' if mat=='NiBr2' else '1')+' |')
 for m in [m for m in ms if m['material']==mat]:
  model=m['id'];r=next(r for r in old if r['model']==model and r['variant']=='uncorrected');allratio=None;valratio=None
  if mat=='NiBr2':valratio=float(r['ratio'])
  else:
   allratio=float(next(w for w in windows if w['model']==model and w['variant']=='uncorrected' and w['window']=='all_occupied')['ratio']);valratio=float(next(w for w in windows if w['model']==model and w['variant']=='uncorrected' and w['window']=='valence_113_280')['ratio'])
  val=f'{valratio:.6f}';allr='NA（旧实验未报）' if allratio is None else f'{allratio:.6f}'
  lines.append(f"| {model} | NA | NA | NA | {'NA' if mat=='NiBr2' else '—'} | NA | {val} | {allr} |")
  table.append(dict(model=model,material=mat,status='blocked_missing_FM_reference',J1_meV=None,J2_meV=None,J3_meV=None,J13_meV=None,ci95=None,LKAG_ratio=None,old_valence_ratio=valratio,old_all_occupied_ratio=allratio,oracle_J=None))
lines += ['','NiBr2旧值为J13而非独立J1，价带109–288、100个validation结构；CrI3旧值为196个validation结构、几何固定截距J1，价带113–280/全部1–280。CrI3旧价带的比值区间存在DFT分母跨零，点估计不能单独用作稳定物理倍率。旧392个validate+test口径中约24.6/5.38 meV与本轮196个validation旧表22.48167/4.67324 meV也不能混用。','','计数约定：本实现J是有序对系数。CrI3旧J按无序键、单位方向定义；未来与24.6/5.38 meV比较须用2×本实现J，或统一改用无序键。NiBr2旧口径还含磁矩模平方，不可直接比较绝对数值；同一定义内模型/DFT比值不受常数转换影响。未进行任何“接近哪一窗口”的判定。','','方法与验证：`control/lkag.py` 实现非正交G、全局自旋旋转及对角投影、磁性原子全部轨道Δ、带周期位移的实空间Green函数和上半椭圆积分；`control/pilot.py` 实现DFT/模型/oracle共用入口及k/围道自适应检查。材料路径未运行，周期壳层、实际材料收敛与SOC投影误差仍待验证，不声称已达到<1%。SOC仅报告共线投影近似，完整非共线交换张量未实现。','','CPU Slurm作业27615（未申请GPU），正交双站点单磁矩旋转：J=28.8461538462 meV；θ=0.01/0.005/0.0025的能带和有限差分均通过1%。非正交双站点：精确留数J=15.4532967033 meV，128点围道相对误差3.07e−12，混合有限差分最大相对误差1.38e−6；详见 `method-checks.json`。这只是方法符号和数量级核对，不替代材料收敛。','','TB2J：项目Python import检查未安装；本地 `/share/lws/cache`、`/share/lws/environments` 文件名检查未找到TB2J wheel。因此未作TB2J交叉核对，未联网安装或更改环境。','','NiBr2：在有FM H(R)的前提下，保留周期位移标签的k空间LKAG可分开J1/J3；不必从3×3磁构型回归分摊。当前缺少DFT FM输入，尚不能回答螺旋外推的数值问题。非周期磁无序超胞不得当作已有原胞数据折叠。','','恢复所需：每材料至少4个validation几何的FM/≤15°近FM DFT H(R)、同几何S(R)、元素/轨道/晶格/坐标/磁矩元数据及能量单位；对应模型在完全同一磁构型CPU/fp64推理。收到前保持材料表NA；不得用模型FM代替DFT，也不得在当前“不运行DFT”约束下补算。','','onsite旧线收口见 `closeout.md`，只汇总两轮既有结果。']
(E/'report.md').write_text('\n'.join(lines)+'\n');save(E/'model-summary.json',table)
(E/'closeout.md').write_text('''# Onsite 校正线收口（仅汇总，无重算）

引用 [onsite-shift-correction-20261017-v1](../onsite-shift-correction-20261017-v1/report.md) 与 [onsite-shift-diagnosis-20261017-v2](../onsite-shift-diagnosis-20261017-v2/report.md)：在旧能带和J定义下，逐结构DFT onsite标量oracle能修好到第一轮预设标准（10/10模型通过；“修好”不表示所有J严格等于DFT），而可部署的full校正仅1/10通过。两轮手工特征分别加入磁矩点积/局域不变量和SOC方向、各向异性/DM/手性项，仍未可靠学出几何内磁构型相关平移。

Ni d 的full方案嵌套CV R²最高0.244843，约0.245（若包括消融，without_chirality为0.248145）；CrI3 I p/s约0.0065–0.0192，接近0。CrI3几何均值oracle几乎不改善J，而几何内oracle解释几乎全部完整oracle改善；3/4模型通过v2预设的联合判据，B16-short因Cr d R²=0.145未通过该联合判据，不能写成4/4一致成立。

这些结果支持旧能带和定义下的误差定位及当前特征不足，不能证明该平移主导物理交换。新LKAG材料pilot因validation没有FM/近FM DFT参考而阻塞，尚未重算oracle，故本次不延伸“onsite主导”到LKAG J。
''')
# Check syntax without creating pycache and record the exact implementation.
for p in C.glob('*.py'):ast.parse(p.read_text())
save(C/'implementation-sha256.json',{str(p):sha(p) for p in sorted(C.glob('*.py'))})
before=json.loads((C/'sha256-before.json').read_text());before.update(late);after={p:sha(Path(p)) for p in before};mismatch=[p for p in before if before[p]!=after[p]];save(C/'sha256-after.json',dict(all_unchanged=not mismatch,mismatches=mismatch,files=after))
for kind in ['out','err']:
 source=Path(f'/share/lws/slurm/lkag-method-27615.{kind}')
 if source.exists():shutil.copyfile(source,E/'logs'/source.name)
size=sum(p.stat().st_size for p in E.rglob('*') if p.is_file());assert size<20*2**30
save(E/'completion.json',dict(done=False,status='incomplete',reason='blocked_missing_FM_reference',finished_at=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),predeclared=True,method_implemented=True,method_checks_passed=True,method_job_id='27615',material_reference_gate_passed={m:s['passed'] for m,s in sel.items()},material_pilots_completed=0,models_completed=0,expected_models=[m['id'] for m in ms],oracle_completed=False,k_convergence_completed=False,material_contour_convergence_completed=False,TB2J_available=False,bootstrap_executed=False,training=False,DFT_run=False,cpu_only=True,precision='float64/complex128',protection_all_unchanged=not mismatch,protected_files=len(before),hash_mismatches=mismatch,share_new_bytes=size,share_limit_bytes=20*2**30,share_free_bytes=shutil.disk_usage('/share').free,raw_H_generated=0,raw_H_deleted=0,HANDOFF_modified=False,outputs=['report.md','closeout.md','model-summary.json','method-checks.json','control/selection.json','control/predeclared.md']))
assert not mismatch,mismatch
print(json.dumps(dict(status='incomplete',protected_files=len(before),all_unchanged=not mismatch,new_bytes=size),indent=2))
