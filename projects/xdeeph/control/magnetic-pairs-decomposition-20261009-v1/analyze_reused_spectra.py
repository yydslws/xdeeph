"""CPU arithmetic on immutable, previously computed fp64 spectra."""
import os
os.environ['CUDA_VISIBLE_DEVICES'] = ''
os.environ['JAX_PLATFORMS'] = 'cpu'
os.environ['OPENBLAS_NUM_THREADS'] = '1'
import csv, gzip, hashlib, json, itertools, zipfile, io
from pathlib import Path
import numpy as np

ROOT = Path('/share/lws/projects/xdeeph')
C = ROOT/'control/magnetic-pairs-decomposition-20261009-v1'
OUT = ROOT/'results/summaries/magnetic-pairs-decomposition-20261009-v1'
UNIT = '原始单位（推断为 eV）'
PLAN = ROOT/'control/energy-validation-20261009-v1/energy-plan.json'
protected = json.loads((C/'protected-sources.json').read_text())

def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(8*1024*1024), b''): h.update(b)
    return h.hexdigest()

def read(path):
    protected[str(path)] = sha(path)
    return json.loads(Path(path).read_text())

def write(name, rows, fields=None):
    with (OUT/name).open('x', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields or list(rows[0]))
        w.writeheader(); w.writerows(rows)

def save(name, obj):
    with (OUT/name).open('x') as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, allow_nan=False); f.write('\n')

def table(headers, rows):
    def fmt(x): return f'{x:.7g}' if isinstance(x, (float,np.floating)) else str(x)
    return ['| '+' | '.join(headers)+' |', '| '+' | '.join(['---']*len(headers))+' |'] + ['| '+' | '.join(map(fmt,r))+' |' for r in rows]

plan = read(PLAN)
groups = json.loads((OUT/'geometry-groups.json').read_text())['NiBr2']['groups']
assert len(groups)==1
ids = plan['structures']; assert ids == ['181','256','265','294']
membership = {r['sid']:r['partition'] for r in groups[0]['structure_ids']}
assert all(membership[s]=='validate' for s in ids)
pairs = list(itertools.combinations(range(4),2))
selected = {frozenset((ids[a],ids[b])) for a,b in pairs}
magpairs = []
with gzip.open(OUT/'NiBr2-all-pair-magnetic-differences.csv.gz','rt') as f:
    for r in csv.DictReader(f):
        if frozenset((r['A'],r['B'])) in selected: magpairs.append(r)
assert len(magpairs)==6
write('selected-validation-pair-magnetic-differences.csv', magpairs)
# Confirm the reused graph input has float64 magnetic moments.
with zipfile.ZipFile(plan['validation_graph']) as z:
    for i in range(4):
        assert np.load(io.BytesIO(z.read(f'{i}:magmom.npy')),allow_pickle=False).dtype == np.float64

pairrows=[]; blockrows=[]; bandrows=[]; pairsummary=[]; blocksummary=[]
reference=None; numerical={'maximum_raw_total_vs_previous_difference':0., 'maximum_block_sum_residual':0., 'maximum_alignment_identity_residual':0.}
for m in plan['models']:
    label=m['label']; run=m['run_id']; mae=float(m['formal_row']['validation_mae'])
    folder=Path(m['jobs']['validation']['directory']).parent
    source=folder/'eigenvalues.npz'; protected[str(source)]=sha(source)
    summary=read(folder/'summary.json'); runtime=summary['runtime']
    assert runtime['jax_enable_x64'] and all('cpu' in d.lower() for d in runtime['devices'])
    config=Path(runtime['config']); protected[str(config)]=sha(config)
    assert protected[str(config)]==runtime['config_sha256']
    text=config.read_text(); assert 'batch_size = 1' in text and 'float_type = "fp64"' in text and ' N3"' in text
    provenance=folder/'prediction-provenance.csv'; protected[str(provenance)]=sha(provenance)
    with provenance.open() as f:
        for r in csv.DictReader(f):
            protected[r['path']]=sha(r['path']); assert protected[r['path']]==r['sha256']
    with np.load(source,allow_pickle=False) as z:
        p=z['prediction']; d=z['dft']; assert list(z['structures'])==ids
        assert np.array_equal(z['k_fractional'],np.array([[i/4,j/4,0] for i in range(4) for j in range(4)]))
    assert p.dtype==d.dtype==np.float64 and p.shape==d.shape==(4,16,936)
    assert np.isfinite(p).all() and np.isfinite(d).all()
    if reference is None: reference=d.copy()
    else: assert np.array_equal(d,reference)
    for sampling,pp,dd in [('Gamma',p[:,:1],d[:,:1]),('grid4x4',p,d)]:
        pe=pp[:,:,:288].sum(axis=2).mean(axis=1); de=dd[:,:,:288].sum(axis=2).mean(axis=1)
        errors=[]
        for a,b in pairs:
            pred=float(pe[a]-pe[b]); dft=float(de[a]-de[b]); err=pred-dft; errors.append(err)
            pairrows.append(dict(label=label,run_id=run,sampling=sampling,validation_mae=mae,group_id=groups[0]['group_id'],A=ids[a],B=ids[b],partition_A='validate',partition_B='validate',error_type='泛化误差',DFT_delta_E_pair=dft,prediction_delta_E_pair=pred,pair_error=err,energy_unit=UNIT))
        pairsummary.append(dict(label=label,run_id=run,sampling=sampling,validation_mae=mae,error_type='泛化误差',pair_count=6,mean_signed_error=float(np.mean(errors)),mean_absolute_error=float(np.mean(abs(np.array(errors)))),RMS_error=float(np.sqrt(np.mean(np.square(errors)))),maximum_absolute_error=float(max(map(abs,errors))),energy_unit=UNIT))
        delta=pp-dd
        pmid=(pp[:,:,287].max(axis=1)+pp[:,:,288].min(axis=1))/2
        dmid=(dd[:,:,287].max(axis=1)+dd[:,:,288].min(axis=1))/2
        pgap=pp[:,:,288].min(axis=1)-pp[:,:,287].max(axis=1)
        dgap=dd[:,:,288].min(axis=1)-dd[:,:,287].max(axis=1)
        assert np.all(pgap>0) and np.all(dgap>0)
        shift=pmid-dmid; aligned=delta-shift[:,None,None]
        current=[]
        for si,sid in enumerate(ids):
            raw=[float(delta[si,:,lo:hi].sum(axis=1).mean()) for lo,hi in [(0,72),(72,108),(108,288)]]
            ali=[float(aligned[si,:,lo:hi].sum(axis=1).mean()) for lo,hi in [(0,72),(72,108),(108,288)]]
            total=float(delta[si,:,:288].sum(axis=1).mean()); atotal=float(aligned[si,:,:288].sum(axis=1).mean())
            old=next(r for r in summary['results'] if r['structure_id']==sid and r['sampling']==sampling)['delta_E']
            numerical['maximum_raw_total_vs_previous_difference']=max(numerical['maximum_raw_total_vs_previous_difference'],abs(old-total))
            numerical['maximum_block_sum_residual']=max(numerical['maximum_block_sum_residual'],abs(sum(raw)-total),abs(sum(ali)-atotal))
            numerical['maximum_alignment_identity_residual']=max(numerical['maximum_alignment_identity_residual'],abs(atotal-(total-288*shift[si])))
            assert abs(old-total)<1e-9 and abs(sum(raw)-total)<1e-9 and abs(sum(ali)-atotal)<1e-9
            row=dict(label=label,run_id=run,structure_id=sid,sampling=sampling,validation_mae=mae,DFT_gap=float(dgap[si]),prediction_gap=float(pgap[si]),DFT_midpoint=float(dmid[si]),prediction_midpoint=float(pmid[si]),midpoint_prediction_minus_DFT=float(shift[si]),raw_Ni_1_72=raw[0],raw_Br_73_108=raw[1],raw_valence_109_288=raw[2],raw_total=total,aligned_Ni_1_72=ali[0],aligned_Br_73_108=ali[1],aligned_valence_109_288=ali[2],aligned_total=atotal,raw_valence_mean_error_per_band=raw[2]/180,aligned_valence_mean_error_per_band=ali[2]/180,energy_unit=UNIT)
            blockrows.append(row); current.append(row)
            for b in range(108,288):
                v=delta[si,:,b]; av=aligned[si,:,b]
                bandrows.append(dict(label=label,run_id=run,structure_id=sid,sampling=sampling,validation_mae=mae,band_1based=b+1,k_count=pp.shape[1],raw_mean_signed_error=float(v.mean()),aligned_mean_signed_error=float(av.mean()),raw_mean_absolute_error=float(abs(v).mean()),aligned_mean_absolute_error=float(abs(av).mean()),raw_RMS_error=float(np.sqrt(np.mean(v*v))),aligned_RMS_error=float(np.sqrt(np.mean(av*av))),energy_unit=UNIT))
        agg=dict(label=label,run_id=run,sampling=sampling,validation_mae=mae,structures=4)
        for key in ['raw_Ni_1_72','raw_Br_73_108','raw_valence_109_288','raw_total','aligned_Ni_1_72','aligned_Br_73_108','aligned_valence_109_288','aligned_total','raw_valence_mean_error_per_band','aligned_valence_mean_error_per_band']:
            vals=np.array([r[key] for r in current]); agg[key+'_mean']=float(vals.mean()); agg[key+'_MAE']=float(abs(vals).mean()); agg[key+'_RMS']=float(np.sqrt(np.mean(vals**2)))
        blocksummary.append(agg)
    print(label,'reused spectra processed',flush=True)

write('pair-generalization-errors.csv',pairrows)
write('pair-fitting-errors.csv',[],fields=list(pairrows[0]))
write('pair-model-summary.csv',pairsummary)
write('validation-energy-decomposition.csv',blockrows)
write('validation-valence-per-band-errors.csv',bandrows)
write('decomposition-model-summary.csv',blocksummary)
save('reused-analysis.json',dict(energy_unit=UNIT,structures=ids,pairs=[[ids[a],ids[b]] for a,b in pairs],fitting_pair_count=0,generalization_pair_count=6,model_count=12,pair_evaluations=len(pairrows),decomposition_evaluations=len(blockrows),valence_band_evaluations=len(bandrows),checks=numerical,CPU_only=True,new_predictions=0))
with (C/'reused-source-hashes.json').open('x') as f:json.dump(protected,f,indent=2)

lines=['# NiBr2 同几何磁构型成对能量差','','单位：**'+UNIT+'**。复用既有 CPU N3 fp64、batch_size=1、float64 磁矩输入的预测 H 所生成的 float64 全能谱；没有新推理。占据态 E 是最低 288 条 spinor 本征值之和，Γ 用单点，4×4 网格用 16 点等权平均，不乘额外自旋因子。使用同一标签 overlap S 的广义本征值；E 是 band-energy 诊断，不是 DFT 总能量。','','唯一 NiBr2 几何组选择 181、256、265、294，四者在全部 12 模型保存 split 中均为 validation。六对为 181−256、181−265、181−294、256−265、256−294、265−294；全部为**泛化误差**。**拟合误差：未选训练集结构，未计算**（pair-fitting-errors.csv 仅表头，避免混用）。磁矩模长与方向均有变化，逐对原子角度见 selected-validation-pair-magnetic-differences.csv。六对共享四个结构，统计量不视为六个独立样本。','','每对误差 = [E预测(A)−E预测(B)]−[EDFT(A)−EDFT(B)]。以下列出完整 12 模型×6 对×2 采样的有符号误差；MAE 是模型原正式 validation 矩阵元 MAE。']
for sampling in ['Gamma','grid4x4']:
    lines+=['','## '+sampling,'']
    rows=[]
    for m in plan['models']:
        rr=[r for r in pairrows if r['run_id']==m['run_id'] and r['sampling']==sampling]
        rows.append([m['label'],float(m['formal_row']['validation_mae'])]+[r['pair_error'] for r in rr])
    lines+=table(['模型','validation MAE']+[ids[a]+'−'+ids[b] for a,b in pairs],rows)
lines+=['','逐对预测、DFT 的 ΔE_pair 及误差见 [pair-generalization-errors.csv](pair-generalization-errors.csv)，模型摘要见 [pair-model-summary.csv](pair-model-summary.csv)。']
(OUT/'pair-results.md').write_text('\n'.join(lines)+'\n')

lines=['# NiBr2 validation 占据态能量误差分解','','单位：**'+UNIT+'**。共 12 模型×4 个 validation 结构×Γ/4×4 两种采样；全部复用同一份 CPU float64 能谱。Δ 为预测−DFT。用户指定 1–72 为 Ni 3s/3p 半芯态、73–108 为 Br 4s、109–288 为价带；此处按排序能带区间求和，未另作轨道投影确认。','','原始分量：ΔE区间 = ⟨Σ区间(ε预测−εDFT)⟩k。对齐时，各结构及各采样分别取 EF=(max_k ε288+min_k ε289)/2；预测与 DFT 各减自己的 EF。采用一个覆盖该采样全部 k 点的全局平移，不逐 k 对齐。全部预测和 DFT 的 288 处间接能隙均为正。对齐分量 = 原始分量−区间带数×(EF预测−EFDFT)，总和 = 原始总和−288×中点差。此对齐是误差诊断，不改写原 H 或原能谱，也不用于上面的原始 ΔE_pair。','','以下每行是一个模型一个结构；价带/带为价带分量除以180，即价带各带的平均有符号误差。每一条带自身的 k 点平均误差、绝对平均误差及 RMS 另见 [validation-valence-per-band-errors.csv](validation-valence-per-band-errors.csv)。']
for sampling in ['Gamma','grid4x4']:
    lines+=['','## '+sampling,'']
    lines+=table(['模型','结构','validation MAE','Ni 原始','Br 原始','价带原始','总计原始','Ni 对齐','Br 对齐','价带对齐','总计对齐','价带/带原始','价带/带对齐'],[[r['label'],r['structure_id'],r['validation_mae']]+[r[k] for k in ['raw_Ni_1_72','raw_Br_73_108','raw_valence_109_288','raw_total','aligned_Ni_1_72','aligned_Br_73_108','aligned_valence_109_288','aligned_total','raw_valence_mean_error_per_band','aligned_valence_mean_error_per_band']] for r in blockrows if r['sampling']==sampling])
lines+=['','完整结果和中点/能隙见 [validation-energy-decomposition.csv](validation-energy-decomposition.csv)，四结构均值、MAE、RMS 摘要见 [decomposition-model-summary.csv](decomposition-model-summary.csv)。','','分量和、平移公式与旧能量结果均通过数值一致性核验：', '',json.dumps(numerical,ensure_ascii=False)]
(OUT/'decomposition-results.md').write_text('\n'.join(lines)+'\n')
print(json.dumps(numerical),flush=True)
