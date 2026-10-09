import os
os.environ['CUDA_VISIBLE_DEVICES']='';os.environ['JAX_PLATFORMS']='cpu';os.environ['OPENBLAS_NUM_THREADS']='1'
import json,csv,hashlib,zipfile,tomllib
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
import numpy as np
import h5py
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path('/share/lws/projects/xdeeph');C=ROOT/'control/energy-population-20261009-v1';PLAN=json.loads((C/'plan.json').read_text());OUT=Path(PLAN['root']);S=OUT/'summary';UNIT=PLAN['energy_unit']
def readcsv(p):
    with p.open() as f:return list(csv.DictReader(f))
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()
def table(headers,rows):
    def fmt(x):return f'{x:.7g}' if isinstance(x,float) else str(x)
    return ['| '+' | '.join(headers)+' |','| '+' | '.join(['---']*len(headers))+' |']+['| '+' | '.join(map(fmt,r))+' |' for r in rows]
rows=readcsv(S/'per-structure-energy-errors.csv');dist=readcsv(S/'energy-error-distributions.csv');pair=readcsv(S/'pair-error-summary.csv');corr=readcsv(S/'Spearman-correlations.csv');freq=readcsv(S/'worst-five-frequency.csv');tops=readcsv(S/'worst-five-structures.csv')
# Plot empirical |delta E| CDFs, using a common color per model in both sets.
colors=plt.cm.tab20(np.linspace(0,1,12));fig,axes=plt.subplots(1,2,figsize=(13,5),sharey=True)
for ax,part,title in zip(axes,['validate','train'],['Validation (100 structures)','Training (20 structures)']):
    for color,m in zip(colors,PLAN['models']):
        values=np.sort([float(r['absolute_delta_E']) for r in rows if r['run_id']==m['run_id'] and r['partition']==part]);ax.step(values,np.arange(1,len(values)+1)/len(values),where='post',label=m['label'],color=color)
    ax.set_xscale('log');ax.set_xlabel('Absolute occupied band-energy error [original units; inferred eV]');ax.set_title(title);ax.grid(alpha=.25);ax.set_ylim(0,1.02)
axes[0].set_ylabel('Empirical cumulative fraction');axes[1].legend(fontsize=8,loc='lower right');fig.tight_layout();fig.savefig(S/'energy-error-CDF.png',dpi=180);plt.close(fig)
worstids=sorted({r['structure_id'] for r in tops if r['partition']=='validate'},key=int)
matrix=np.zeros((12,len(worstids)));labels=[]
for i,m in enumerate(PLAN['models']):
    ss={r['structure_id']:int(r['rank']) for r in tops if r['run_id']==m['run_id'] and r['partition']=='validate'};labels.append(m['label'])
    for j,s in enumerate(worstids):matrix[i,j]=6-ss[s] if s in ss else 0
fig,ax=plt.subplots(figsize=(max(10,.4*len(worstids)),5.5));im=ax.imshow(matrix,aspect='auto',vmin=0,vmax=5,cmap='Blues');ax.set_xticks(range(len(worstids)),worstids,rotation=90);ax.set_yticks(range(12),labels);ax.set_xlabel('Validation structure ID');ax.set_title('Worst-five overlap (darkest = rank 1; white = outside top 5)');fig.colorbar(im,ax=ax,ticks=[0,1,2,3,4,5],label='6 - error rank');fig.tight_layout();fig.savefig(S/'worst-five-overlap.png',dpi=180);plt.close(fig)

protected=json.loads((C/'protected-sources.json').read_text())
protected.update(json.loads((ROOT/'control/magnetic-pairs-decomposition-20261009-v1/final-reused-source-hashes.json').read_text()))
failures=[p for p,h in protected.items() if sha(p)!=h];assert not failures,failures
precision=[]
for m in PLAN['models']:
    d=Path(m['directory']);cfg=tomllib.loads((d/'config.toml').read_text());runtime=json.loads((d/'runtime.json').read_text())
    assert cfg['system']['device']=='cpu' and cfg['system']['float_type']=='fp64' and cfg['data']['dataloader']['batch_size']==1
    assert runtime['jax_enable_x64'] and all('cpu' in v.lower() for v in runtime['devices']) and runtime['config_sha256']==sha(d/'config.toml')
    count=0
    for r in readcsv(d/'prediction-provenance.csv'):
        with h5py.File(r['path']) as h:assert h['entries'].dtype==np.complex128
        count+=1
    assert count==120
    precision.append(dict(label=m['label'],CPU_devices=runtime['devices'],float_type='fp64',batch_size=1,predictions=count,all_H_dtype='complex128'))
with zipfile.ZipFile(PLAN['graph']) as z:
    for i in range(120):assert np.load(__import__('io').BytesIO(z.read(f'{i}:magmom.npy')),allow_pickle=False).dtype==np.float64
integrity=dict(checked_at=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),protected_file_count=len(protected),all_hashes_unchanged=True,HANDOFF_unchanged=True,old_results_unchanged=True,persistent_models_and_split_unchanged=True,new_predictions=1440,source_graph_magmom_new_input_dtype='float64',precision_checks=precision)
(S/'source-integrity-and-precision.json').write_text(json.dumps(integrity,ensure_ascii=False,indent=2)+'\n')
with (C/'final-protected-hashes.json').open('x') as f:json.dump(protected,f,indent=2)

vc=[r for r in corr if r['partition']=='validate' and r['y']=='mean_absolute_pair_error'];rho={r['stage']:float(r['Spearman_rho']) for r in vc}
vf=[r for r in freq if r['partition']=='validate'];freq181=next((r['models_in_top5'] for r in vf if r['structure_id']=='181'),'0')
best=min((r for r in pair if r['partition']=='validate'),key=lambda r:float(r['mean_absolute_pair_error']))
lines=['# NiBr2 全 validation 与训练集能量诊断','','单位：**'+UNIT+'**。所有新推理与分析只用CPU；每个模型一次N3 fp64、batch_size=1推理，120结构全部使用float64磁矩输入。复用原保存split、模型和标签overlap，4×4网格等权、占据数288，不乘额外自旋简并因子。旧结果与HANDOFF未修改，hash核验通过。','','| 项目 | 完成结果 | 明细 |','|---|---|---|',f'| 1 扩大validation | 100结构×12模型；逐结构三部分分解、误差分布/最差5名、同一500对泛化误差；Spearman short={rho["short"]:.6g}、long={rho["long"]:.6g}、全部={rho["all"]:.6g}；181进入最差5名的模型数为{freq181}/12 | [完整validation报告](summary/validation-results.md) |','| 2 181/265诊断 | 全300训练构型磁矩比较；G160-short/G128-long最大矩阵元集中于181的Ni2/6半芯态onsite；恢复最大0.1%元素使181绝对能量误差减少97.16%/99.953%，比例定义及抵消情况已说明 | [完整诊断](diagnostic/results.md) |','| 3 训练对照 | 随机20训练结构×12模型；拟合与泛化误差分开并列；500对有放回，同时给190个不同对 | [并列报告](summary/training-comparison.md) |','','## 每模型分布与成对误差并列','','所有分布列都是绝对误差；pair均值为平均绝对成对误差。训练样本仅20个，尾部分位数估计比100个validation更不稳定。','']
overview=[]
for m in PLAN['models']:
    rr=[m['label'],float(m['formal_row']['validation_mae'])]
    for part in ['validate','train']:
        dd=next(r for r in dist if r['run_id']==m['run_id'] and r['partition']==part)
        pp=next(r for r in pair if r['run_id']==m['run_id'] and r['partition']==part and r['pair_draw_count']=='500')
        rr += [float(dd[k]) for k in ['absolute_error_median','absolute_error_p90','absolute_error_max']]+[float(pp[k]) for k in ['mean_absolute_pair_error','absolute_pair_error_p90']]
    overview.append(rr)
lines+=table(['模型','validation MAE','val中位','valP90','val最大','val pair均值','val pairP90','train中位','trainP90','train最大','train pair均值','train pairP90'],overview)
lines+=['','## 分布与最差结构重合','','![误差CDF](summary/energy-error-CDF.png)','','![最差5名重合](summary/worst-five-overlap.png)','',f'500个validation结构对中，成对平均绝对误差最低为{best["label"]}，值为{float(best["mean_absolute_pair_error"]):.7g}。上述Spearman以模型为样本，short/long各6个、全部12个，500个结构对不构成500个独立模型样本。','','能带三部分按排序区间求和；误差正负可能抵消。181/265矩阵元素恢复实验的比例是干预影响，不能当作可加的严格归因；半芯态AO标签由l/径向通道及深onsite能量推断。完整原始分解、对齐诊断和各结构排名均已保存。','','[数值复用一致性](summary/numerical-checks.json)、[源文件与精度核验](summary/source-integrity-and-precision.json)。']
(OUT/'results.md').write_text('\n'.join(lines)+'\n')
print('CORRELATIONS',rho,'181 top5',freq181,'BESTPAIR',best['label'],best['mean_absolute_pair_error'],flush=True)
print('INTEGRITY',len(protected),'files unchanged',flush=True)
