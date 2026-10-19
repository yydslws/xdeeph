from common import *
import numpy as np,shutil,datetime
from analyze_ab import metrics,paper
plan=json.loads((C/'C-plan.json').read_text());state=json.loads((C/'C-status.json').read_text()) if (C/'C-status.json').exists() else {'complete':False,'status':'not_started','job_id':json.loads((C/'C-submission.json').read_text())['job_id']}
ks=plan['k_indices'];mid=int(2240);idx=np.arange(mid-10,mid+10);baseline=np.full((len(ks),9088),np.nan)
with (O/'bands.csv').open() as f:
 for r in csv.DictReader(f):
  if r['model']==plan['model'] and r['magnetic_structure']=='radial' and int(r['k_index']) in ks:baseline[ks.index(int(r['k_index'])),int(r['band_index'])-1]=float(r['energy_eV'])
basezero=(baseline[:,2239].max()+baseline[:,2240].min())/2;baseline-=basezero
crows=[];cband=[];cbyk=[]
for name in plan['variants']:
 dest=E/'variants'/name/'kpoints'/plan['model']/'radial';files=[dest/f'k-{k:03}.npy' for k in ks]
 if not all(p.exists() for p in files):continue
 eig=np.array([np.load(p) for p in files]);zero=(eig[:,2239].max()+eig[:,2240].min())/2;yy=eig-zero
 for domain in ['edge20','original_DFT_window']:
  mask=np.isin(np.arange(9088),idx)[None,:]*np.ones((len(ks),1),bool) if domain=='edge20' else (((paper()['radial-DFT'][ks]>=.35)&(paper()['radial-DFT'][ks]<=.85))|((paper()['radial-DFT'][ks]>=-.9)&(paper()['radial-DFT'][ks]<=-.35)))
  assert np.isfinite(baseline[mask]).all();met,res=metrics(yy[mask],baseline[mask]);crows.append(dict(variant=name,model=plan['model'],mag='radial',domain=domain,kpoints=len(ks),**met,sampled_gap_eV=float(eig[:,2240].min()-eig[:,2239].max()),baseline_sampled_gap_eV=float(baseline[:,2240].min()-baseline[:,2239].max())))
 met,res=metrics(yy[:,idx],baseline[:,idx])
 for j,b in enumerate(idx):cband.append(dict(variant=name,band_index=int(b+1),shift_MAE_meV=float(np.mean(abs(res[1][:,j]))*1000)))
 for j,k in enumerate(ks):cbyk.append(dict(variant=name,k_index=k,shift_MAE_meV=float(np.mean(abs(res[1][j]))*1000)))
if crows:csvout(E/'C-sensitivity.csv',crows);csvout(E/'C-by-band.csv',cband);csvout(E/'C-by-k.csv',cbyk)
a=list(csv.DictReader((E/'A-summary.csv').open()));b=list(csv.DictReader((E/'B-coverage.csv').open()));complete=state['complete'] and len(crows)==6
primaryC=[r for r in crows if r['domain']=='edge20'];sufficient=any(r['shift_MAE_meV']>=2 for r in primaryC)
changed=json.loads((C/'sha256-check.json').read_text()) if (C/'sha256-check.json').exists() else dict(files=0,changed=['not yet checked'])
complete=complete and not changed['changed']
if sufficient:
 lead='结构细节足以产生与论文差距同量级的能带变化，现有对比不能区分模型与结构，不能认定主要来自模型。决定这一判断的是 C 的结构敏感性；A 支持结构或设置差异，B 只显示部分 I–I 外推，D 因未找到论文坐标而未执行。'
else:
 lead='目前不能确定我们与原文的能带差距主要来自结构还是模型。A 的平滑共同缩放偏向结构或设置差异，但 '+('C 尚未完成，' if not state['complete'] else 'C 未达到预设2 meV判据，')+'D 缺少论文坐标，尚无决定性归因证据。'
lines=[lead,'','|模型|磁结构|平移后MAE (meV)|s|OLS剩余MAE (meV)|对论文xDeepH平移后MAE (meV)|结构变体平移后变化 (meV)|','|---|---|---:|---:|---:|---:|---|']
for r in a:
 if r['domain']!='edge20' or r['reference']!='DFT':continue
 x=next((p for p in a if p['model']==r['model'] and p['mag']==r['mag'] and p['reference']=='xDeepH' and p['domain']=='edge20'),None)
 c='；'.join(f"{z['variant']}: {z['shift_MAE_meV']:.4f}" for z in primaryC) if r['model']==plan['model'] and r['mag']=='radial' else '未测（C仅G160-long径向）'
 if r['model']=='paper-xDeepH':c='—'
 if r['model']==plan['model'] and r['mag']=='radial' and not c:c='待C作业完成（状态见completion.json）'
 lines.append(f"|{r['model']}|{r['mag']}|{float(r['shift_MAE_meV']):.4f}|{float(r['s']):.7f}|{float(r['affine_MAE_meV']):.4f}|{float(x['shift_MAE_meV']):.4f}".replace('|nan','|—')+'|'+c+'|' if x else f"|{r['model']}|{r['mag']}|{float(r['shift_MAE_meV']):.4f}|{float(r['s']):.7f}|{float(r['affine_MAE_meV']):.4f}|—|{c}|")
lines+=['','主表固定 VBM 下10条 / CBM 上10条，共20条带×60点（C为同20带×10点）。先各自带隙中点对齐，再用 median(model−reference) 求全局最佳L1平移；s,c为OLS E_model=s E_reference+c。完整 c、原始MAE、原论文能窗辅助口径在 A-summary.csv。原背景4.2–7.3 meV属于旧论文图示能窗，不能与这里edge20口径混同。按带/按k的原始、平移与OLS残差分别见 A-by-band.csv、A-by-k.csv。','', 'A：模型对论文 xDeepH 的差与对DFT的差仍在相近的数meV量级；共同缩放的全局拟合后残差显著降低、随k平滑，因此按预定规则记为“更可能是结构或设置不同”。这不能排除所有模型共有的系统误差；s跨越带隙，不应直接解释为每条带内带宽同倍率变化。 定量形状诊断 A-shape-diagnostics.csv 显示：对DFT的OLS残差仅为平移后MAE的16%–32%；单条带贡献最多5.4%–6.7%的绝对误差（均分基准5%），单个k点最多1.8%–2.2%（均分基准1.67%），没有个别带或k点主导；OLS残差相邻k变化约0.13–0.19 meV。','', '0：正文明确(16,16)、256原子和轴向DFT k网格1×1×13，但没有可使用的坐标、数值半径或明确弛豫状态。SI、源xlsx和已下载单层数据清单也没有纳米管坐标。本次Zenodo7669862访问成功并下载xDeepH.zip，MD5符合API；只有代码和ini。详见 paper-structure-inventory.md。D条件不满足，未用理想卷曲代替论文结构冒充决定性检验。','', '|几何量|内/外层|训练范围|管范围|越界比例|最大超出|','|---|---|---|---|---:|---:|']
for r in b[:8]:
 q,layer=r['quantity'].split('/');lines.append(f"|{q}|{layer}|{float(r['training_min']):.6f}–{float(r['training_max']):.6f}|{float(r['tube_min']):.6f}–{float(r['tube_max']):.6f}|{float(r['outside_fraction']):.4%}|{float(r['maximum_excess']):.6f} {r['unit']}|")
lines+=['','B：四模型训练split一致；588个磁结构记录包含100套独特几何。逐边使用与旧流程一致的Cr6/I7轨道支持半径之和（bohr→Å），排除自身零边，7936条有向非自边；不是把basis_rmax当成邻边截断。Cr–I–Cr仅使用第一壳层，平面第一/第二壳层间隙中点3.8815 Å为阈值。内外层对应平面下/上I；跨层I–I单列。Cr–I、Cr–Cr及角度未越界；I–I越界集中于长距离边，不能据此推断所有局域环境完全属于训练流形。全部模型逐项结果和原管分布见 B-coverage.csv、B-tube-values.csv。 将平面上下I合并作为训练包络的补充比较见 B-pooled-training-coverage.csv：越界比例和结论不变，内侧I–I最大超出为0.108710 Å（相同层比较为0.121420 Å）。','', 'C 使用同一 G160-long、径向磁结构，k序号 '+str(ks)+'，包含Γ、Z、原模型/DFT带边。高度变体仅优化内/外I的径向统一位移，使各层第一壳层Cr–I平均键长与平面一致（不是弛豫计算；不声称每一根键逐一相等）。']
for f in plan['I_height_fits']:lines.append(f"{f['layer']} I径向移动 {f['radial_delta_A']:.9f} Å，平均Cr–I {f['original_tube_mean_CrI_A']:.9f}→{f['final_tube_mean_CrI_A']:.9f} Å，平面目标 {f['target_planar_mean_CrI_A']:.9f} Å。")
lines+=['半径±1%保持I相对Cr径向高度、角坐标、轴向周期不变。','', '|变体|同20带平移后MAE meV|中点对齐原始MAE meV|s|缩放后MAE meV|','|---|---:|---:|---:|---:|']
for r in primaryC:lines.append(f"|{r['variant']}|{r['shift_MAE_meV']:.6f}|{r['raw_MAE_meV']:.6f}|{r['s']:.8f}|{r['affine_MAE_meV']:.6f}|")
lines+=['','C的零点由相同采样点的VBM/CBM定义，平移后MAE不受这个零点选择影响；新变体全路径未采样部分的极值不作推断。C-by-band.csv和C-by-k.csv给出分布，C-sensitivity.csv另列旧论文DFT能窗。达到2 meV说明这种结构变化的幅度足够，并不证明论文结构恰有这种变化，也不证明主要差异已经被实际结构解释。未用C结果为其他模型或铁磁补填变化量。','', 'CPU、fp64、bs=1，无训练，无DFT。直接导入原 bands_workflow.py 的 controller/solve，并使用其 gate.Task.infer、超胞校正、S生成和本征求解；未重写该算法。只改输入结构、重定向本次输出，并在每次geometry.record后调用原 moment_clip.prepare_moments，逐变体记录实际clipping（应为[]）及split/range来源。OpenMX为已核实的overlap-only版本，进入DFT前退出。','', '先 I高度/ΓZ pilot，pilot.json确认Hermiticity、S正定、输出与占用后才扩展；predeclared.md运行期间保持不变，执行说明另记 control/execution-notes.md。H/S只在节点本地临时目录使用，完成后只删除本任务生成的内容；每变体 cleanup-manifest.json/cleanup.json记录删除。仅 I-height-match/audit 保留一个结构完整原始H与S作为审计，其他变体无原始H/S常驻。各变体实际推理输入图另存input-graphs/并保存SHA256；旧模型/图/split/配置和日志均保持原位。','',f"任务状态：{'完成' if complete else '未完成（以completion.json为准）'}。保护文件SHA256检查 {changed['files']} 项，变化：{changed['changed']}。新增目录字节（不计只读gate符号引用）：{sum(p.stat().st_size for p in E.rglob('*') if p.is_file() and not p.is_symlink() and 'gates' not in p.relative_to(E).parts)}；上限10GiB。/share可用：{shutil.disk_usage('/share').free} bytes。旧实验、模型、split、训练配置/日志和HANDOFF未写入。"]
(E/'report.md').write_text('\n'.join(lines)+'\n')
clips={name:json.loads((E/'variants'/name/'moment-clip/clipped-moments.json').read_text()) if (E/'variants'/name/'moment-clip/clipped-moments.json').exists() else None for name in plan['variants']}
save(E/'completion.json',dict(status='complete' if complete else 'incomplete',complete=complete,stages={'0':json.loads((C/'stage0-status.json').read_text()),'A':json.loads((C/'A-status.json').read_text()),'B':json.loads((C/'B-status.json').read_text()),'C':state,'D':dict(status='conditional_skip',reason='paper nanotube coordinates not found in inspected sources')},structural_sensitivity_at_least_2meV=sufficient,C_metrics=primaryC,clipped_moments=clips,finalizer_job=json.loads((C/'finalize-submission.json').read_text()) if (C/'finalize-submission.json').exists() else None,sha256=changed,predeclared_sha256=sha(C/'predeclared.md'),job=json.loads((C/'C-submission.json').read_text()),resource_settings=dict(device='cpu',float_type='fp64',batch_size=1,cpus=32,memory_GiB=64,share_cap_bytes=10*2**30),retained_experiment_bytes=sum(p.stat().st_size for p in E.rglob('*') if p.is_file() and not p.is_symlink() and 'gates' not in p.relative_to(E).parts),share_available_bytes=shutil.disk_usage('/share').free,audit_sha256={str(p.relative_to(E)):sha(p) for p in (E/'variants/I-height-match/audit').glob('*') if p.is_file()},limitations=['D unavailable: no paper coordinates','C changes are surrogate geometric perturbations, not actual relaxation','Global s includes gap and is not proof of intraband bandwidth scaling','Only selected k points for C; no claim on unsampled extrema']))
print(json.dumps(dict(complete=complete,C=primaryC,changed=changed),ensure_ascii=False),flush=True)
