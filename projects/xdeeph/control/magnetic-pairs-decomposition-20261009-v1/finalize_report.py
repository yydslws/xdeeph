import csv, json, hashlib, subprocess
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
from collections import defaultdict, Counter
import numpy as np

ROOT=Path('/share/lws/projects/xdeeph')
C=ROOT/'control/magnetic-pairs-decomposition-20261009-v1'
OUT=ROOT/'results/summaries/magnetic-pairs-decomposition-20261009-v1'
UNIT='原始单位（推断为 eV）'
def read(p):return json.loads(Path(p).read_text())
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()
def save(name,v):
    with (OUT/name).open('x') as f:json.dump(v,f,ensure_ascii=False,indent=2,allow_nan=False);f.write('\n')
def csvread(name):
    with (OUT/name).open() as f:return list(csv.DictReader(f))
def write(name,rows):
    with (OUT/name).open('x',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def table(headers,rows):
    def fmt(x):return f'{x:.7g}' if isinstance(x,(float,np.floating)) else str(x)
    return ['| '+' | '.join(headers)+' |','| '+' | '.join(['---']*len(headers))+' |']+['| '+' | '.join(map(fmt,row))+' |' for row in rows]

# Also give each valence band's mean across the four validation structures.
bands=defaultdict(list)
for r in csvread('validation-valence-per-band-errors.csv'):
    bands[(r['run_id'],r['sampling'],r['band_1based'])].append(r)
bandsummary=[]
for (run,sampling,band),rr in bands.items():
    assert len(rr)==4
    row=dict(label=rr[0]['label'],run_id=run,sampling=sampling,band_1based=int(band),validation_structure_count=4,validation_mae=float(rr[0]['validation_mae']))
    for key in ['raw_mean_signed_error','aligned_mean_signed_error','raw_mean_absolute_error','aligned_mean_absolute_error']:
        row[key+'_over_four_structures']=float(np.mean([float(r[key]) for r in rr]))
    for key in ['raw_RMS_error','aligned_RMS_error']:
        row[key+'_over_four_structures']=float(np.sqrt(np.mean([float(r[key])**2 for r in rr])))
    row['energy_unit']=UNIT;bandsummary.append(row)
write('validation-valence-per-band-model-summary.csv',bandsummary)

now=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat()
queue=subprocess.check_output(['squeue','-h','-j','16649,16650,16651,16652','-o','%i|%T|%M|%N'],text=True)
q={r.split('|')[0]:r.split('|') for r in queue.splitlines()}
receipt=read(ROOT/'control/energy-validation-20261009-v1/second-batch-cachefixed-submission.json')
seedrows=[]
for job in receipt['jobs']:
    if not job['name'].startswith('NiBr2-G96'):continue
    jid=job['job_id'];folder=Path(job['script']).parent
    logs=list((folder/'outputs').glob('*/deepx.log'));assert len(logs)==1
    log=logs[0];tail=log.read_text().splitlines()[-8:]
    epochs=[l for l in log.read_text().splitlines() if '[epoch]' in l.lower()]
    state=q[jid][1] if jid in q else 'not_in_queue'
    # This snapshot explicitly requires all four unfinished; never infer completion from an absent queue entry.
    assert state=='RUNNING'
    model=log.parent/'model'
    checkpoints=list(model.glob('params/best.pytree/epoch_*'))
    seedrows.append(dict(name=job['name'],job_id=jid,state=state,elapsed=q[jid][2],node=q[jid][3],checked_at=now,log_path=str(log),last_epoch_record=epochs[-1] if epochs else None,log_tail=tail,best_checkpoint_count=len(checkpoints),curve_status='deferred_unfinished_training',required_settings='CPU; N3 fp64; batch_size=1; float64 magmom; structure256 first great circle 72+closure; filling288 Gamma and 4x4'))
baseline=[];hashes=read(C/'reused-source-hashes.json')
for run in ['capacity-scan-gaussian-n96','capacity-scan-gaussian-n96-long']:
    source=ROOT/'results/NiBr2/energy-validation-x64in-20261009-v1/circle'/run/'summary.json'
    hashes[str(source)]=sha(source)
    for r in read(source)['results']:
        baseline.append(dict(label=r['label'],seed=42,sampling=r['sampling'],k1_amplitude=r['k1_amplitude'],k2_amplitude=r['k2_amplitude'],energy_unit=UNIT))
write('seed42-G96-curve-baseline.csv',baseline)
save('seed-training-status.json',dict(checked_at=now,jobs=seedrows,seed42_baseline=baseline))
lines=['# NiBr2 G96 多 seed 磁能曲线状态','','检查时间：'+now+'。四个 seed43/44 short/long 作业均仍 RUNNING，尚未有已完成训练模型；按用户指示本轮跳过，未运行新预测。旧 seed42 曲线只读复用。','','后续待补设置：只用 CPU，N3 fp64、batch_size=1、JAX_ENABLE_X64=1、float64 磁矩输入；复用既有结构256第一条大圆输入（72个独立角度+闭合点），固定填充288，Γ与等权4×4网格，振幅为2|FFT(E−均值)/72|。使用完整训练后 best validation checkpoint，并另写新目录；不使用未完成 checkpoint 作为最终 seed 结果。','','单位：**'+UNIT+'**。','']
lines+=table(['模型','job','状态','运行时间','曲线'],[[r['name'],r['job_id'],r['state'],r['elapsed'],'待训练完成后补'] for r in seedrows])
lines+=['','## seed42 已有基准','']+table(['模型','seed','采样','k=1','k=2'],[[r['label'],42,r['sampling'],r['k1_amplitude'],r['k2_amplitude']] for r in baseline])
(OUT/'seed-comparison-status.md').write_text('\n'.join(lines)+'\n')

pair=csvread('pair-model-summary.csv');block=csvread('decomposition-model-summary.csv')
models=read(ROOT/'control/energy-validation-20261009-v1/energy-plan.json')['models']
overview=[]
for m in models:
    r=dict(label=m['label'],validation_mae=float(m['formal_row']['validation_mae']))
    for sampling in ['Gamma','grid4x4']:
        p=next(x for x in pair if x['run_id']==m['run_id'] and x['sampling']==sampling)
        b=next(x for x in block if x['run_id']==m['run_id'] and x['sampling']==sampling)
        r[sampling+'_pair_MAE']=float(p['mean_absolute_error']);r[sampling+'_pair_max_abs']=float(p['maximum_absolute_error'])
        for key in ['raw_total_MAE','aligned_total_MAE','raw_Ni_1_72_MAE','raw_Br_73_108_MAE','raw_valence_109_288_MAE','raw_valence_mean_error_per_band_mean','aligned_valence_mean_error_per_band_mean']:
            r[sampling+'_'+key]=float(b[key])
    r['energy_unit']=UNIT;overview.append(r)
write('twelve-model-overview.csv',overview)

# Check source files actually consumed, original saved splits and HANDOFF.
failures=[]
for p,digest in hashes.items():
    if sha(p)!=digest:failures.append(p)
stats=read(C/'source-cache-stats.json')
for p,st in stats.items():
    current=Path(p).stat()
    if current.st_size!=st['size'] or current.st_mtime_ns!=st['mtime_ns'] or str(Path(p).resolve())!=st['resolved']:failures.append(p)
assert not failures,failures
save('source-integrity-check.json',dict(checked_at=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),hashed_file_count=len(hashes),hashes_all_unchanged=True,source_graph_cache_stats_all_unchanged=True,HANDOFF_unchanged=True,old_results_written=False,new_predictions=0,failures=failures))
with (C/'final-reused-source-hashes.json').open('x') as f:json.dump(hashes,f,indent=2)

geometry=read(OUT/'geometry-groups.json')
print('source integrity checked',len(hashes),'files')
print('Ni geometry maximum differences',geometry['NiBr2']['groups'][0]['maximum_lattice_pair_abs_difference'],geometry['NiBr2']['groups'][0]['maximum_pos_pair_abs_difference'])
lines=['# 同几何磁构型与 validation 能量误差诊断','','单位：**'+UNIT+'**。全程只用 CPU；全部 12 模型的预测/能谱直接复用既有 N3 fp64、batch_size=1、float64 磁矩输入结果，没有新推理。仅在本独立目录新增文件；旧结果、保存 split 与 HANDOFF 的 SHA256 均未变，源图缓存路径/大小/mtime 未变。','','| 项目 | 结果 | 明细 |','|---|---|---|','| 1 同几何组 | NiBr2：1组500个；CrI3：100组（86×10、9×9、4×8、1×7）；全部train/validation/test覆盖，方向及模长差分别记录 | [逐组报告](geometry-results.md)、[每个结构划分](group-members.csv)、[逐原子方向](atom-directions-vs-group-reference.csv) |','| 2 成对能量 | 4个validation结构全部6对×12模型×2采样；全为泛化误差；拟合误差未计算 | [完整12模型逐对误差](pair-results.md)、[预测/DFT/误差CSV](pair-generalization-errors.csv) |','| 3 能量分解 | 96个结构/采样记录：Ni半芯态、Br4s、价带；原始与中点对齐均完成；17280个逐价带记录 | [完整分解](decomposition-results.md)、[逐带数据](validation-valence-per-band-errors.csv)、[逐带四结构均值](validation-valence-per-band-model-summary.csv) |','| 4 seed43/44 | 四作业16649–16652均RUNNING，按要求暂跳过；seed42基准已列出 | [状态及基准](seed-comparison-status.md) |','','## 12 模型并列摘要','','成对 MAE 为六对 validation 的平均绝对泛化误差；原始/对齐总误差 MAE 为四个 validation 结构的平均绝对能量误差。']
lines+=['']+table(['模型','validation MAE','Γ pair MAE','4×4 pair MAE','4×4 原始总MAE','4×4 对齐总MAE','4×4 Ni MAE','4×4 Br MAE','4×4 价带MAE'],[[r['label'],r['validation_mae']]+[r[k] for k in ['Gamma_pair_MAE','grid4x4_pair_MAE','grid4x4_raw_total_MAE','grid4x4_aligned_total_MAE','grid4x4_raw_Ni_1_72_MAE','grid4x4_raw_Br_73_108_MAE','grid4x4_raw_valence_109_288_MAE']] for r in overview])
lines+=['','矩阵元 validation MAE 最低的 B20-long 并不是成对能量最佳模型：4×4 成对 MAE 为0.3396901，G160-long 为0.08823059（约低3.85倍）；G128-long 的矩阵元 MAE 较 short 改善，但成对 MAE 从0.9228486增大至1.664095。这些是四个 validation 磁构型、六个相关结构对上的描述性结果，不能据此推广到所有磁构型。','','4×4 中点对齐使7/12模型的总能量MAE降低、5/12增大；Γ为4/12降低、8/12增大。原始不同能带分量可能互相抵消（分量MAE之和通常大于总MAE），不能只看跨结构有符号均值判断哪个区间主导。对齐不能统一消除能量误差。','','当前 validation 结构与训练结构共享几何，以上衡量的是新磁构型上的泛化；组内模长也变化，不能将该 ΔE_pair 直接解释成此前 fixed-|m| 大圆上的各向异性能。','','误差符号、占据数、对齐方法、数值求和一致性与保护文件检查均有留档：[数值核验](reused-analysis.json)、[源文件保护核验](source-integrity-check.json)。']
(OUT/'results.md').write_text('\n'.join(lines)+'\n')
print('final report written',OUT/'results.md')
