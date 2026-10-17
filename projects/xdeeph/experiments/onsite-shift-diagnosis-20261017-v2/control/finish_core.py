"""Paired structure bootstrap and report; incomplete evidence never means pass."""
import os
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
import sys,json,csv,importlib.util,traceback
from pathlib import Path
import numpy as np
R=Path('/share/lws/projects/xdeeph');E=Path(__file__).resolve().parents[1];C=E/'control';V=R/'experiments/onsite-shift-correction-20261017-v1'
spec=importlib.util.spec_from_file_location('v1final',V/'control/finalize.py');v1=importlib.util.module_from_spec(spec);spec.loader.exec_module(v1)
from protect import sha

def load(p):return json.loads(Path(p).read_text())
def save(p,v):Path(p).write_text(json.dumps(v,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
def csvout(p,rows):
 if not rows:return
 with Path(p).open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def aggregate(m):
 d=E/'models'/m['id'];ids=sorted(load(m['split'])['validate']);rows=[]
 assert load(d/'learning/completion.json')['done']
 for sid in ids:
  with np.load(d/'validation'/f'{sid}.npz') as a:rows.append({k:a[k].copy() for k in a.files})
 variants=list(map(str,rows[0]['variants']));n=len(rows);mat=m['material']
 assert all(list(map(str,r['variants']))==variants for r in rows)
 x=np.stack([r['x'] for r in rows]).reshape(n,-1);y=np.stack([r['energies'] for r in rows]);geo=np.array([str(r['geometry'].item()) for r in rows]);mae=np.stack([r['mae'] for r in rows]);gap=np.stack([r['onsite_gap'] for r in rows]);nb=len(variants);bnames=[]
 if mat=='CrI3':
  bnames=list(map(str,rows[0]['b_names']));assert all(list(map(str,r['b_names']))==bnames for r in rows)
  linear=np.stack([r['b_linear'] for r in rows]);direct=np.stack([r['b_direct'] for r in rows]);assert np.isfinite(linear).all() and np.isfinite(direct).all()
  assert np.max(np.stack([r['b_orthogonality'] for r in rows]))<1e-8
  # Add perturbative energies to oracle, so their fitted coefficient is a J.
  y=np.c_[y,y[:,2,None]+linear,direct,y[:,2]+linear.sum(axis=1)]
 assert all(np.isfinite(z).all() for z in [x,y,mae,gap])
 beta=v1.coefficients(x,y,geo,mat);rng=np.random.default_rng(20261017);draws=rng.integers(0,n,size=(2000,n));bs=[];fail=[]
 for i,draw in enumerate(draws):
  try:bs.append(v1.coefficients(x[draw],y[draw],geo[draw],mat))
  except (ValueError,AssertionError,np.linalg.LinAlgError) as exc:fail.append(dict(replicate=i,error=str(exc)))
 assert len(bs)>=1900,(m['id'],len(bs));bs=np.array(bs);ratios=beta/beta[0];br=bs/bs[:,0,None];ci=np.quantile(br,[.025,.975],axis=0);cross=bool(bs[:,0].min()<=0<=bs[:,0].max())
 np.savez_compressed(d/'bootstrap.npz',coefficients=bs,ratios=br,draws=draws,structures=np.array(ids),valid_replicates=np.array(len(bs)))
 save(d/'bootstrap-failures.json',fail)
 result=[]
 for j,name in enumerate(variants):result.append(dict(model=m['id'],material=mat,variant=name,J=float(beta[j]),J_unit='eV' if mat=='NiBr2' else 'meV',ratio=float(ratios[j]),ci95_low=float(ci[0,j]),ci95_high=float(ci[1,j]),MAE_eV=float(mae[:,j].mean()),onsite_gap_RMS_eV=float(np.sqrt(np.mean(gap[:,j]**2))),bootstrap_valid=len(bs),denominator_crosses_zero=cross))
 decomposition=[]
 for j,name in enumerate(bnames):
  a=nb+j;b=nb+len(bnames)+j
  decomposition.append(dict(model=m['id'],category=name,oracle_ratio=float(ratios[2]),linear_delta_J=float(beta[a]-beta[2]),linear_ratio=float(ratios[a]),linear_ci95_low=float(ci[0,a]),linear_ci95_high=float(ci[1,a]),direct_delta_J=float(beta[b]-beta[2]),direct_ratio=float(ratios[b]),direct_ci95_low=float(ci[0,b]),direct_ci95_high=float(ci[1,b]),absolute_excess_reduction=float(abs(ratios[2]-1)-abs(ratios[b]-1))))
 if bnames:save(d/'b-closure.json',dict(oracle_J=float(beta[2]),DFT_J=float(beta[0]),first_order_total_delta_J=float(beta[-1]-beta[2]),exact_delta_J=float(beta[0]-beta[2]),linear_over_exact=float((beta[-1]-beta[2])/(beta[0]-beta[2]))))
 return result,decomposition,load(d/'learning/learning.json')

def main():
 assert os.environ.get('SLURM_JOB_ID'),'bootstrap on CPU Slurm'
 models=load(V/'control/models.json');entries=[];decomp=[];learning={};errors=[]
 for m in models:
  try:
   e,b,l=aggregate(m);entries+=e;decomp+=b;learning[m['id']]=l;print('AGGREGATED',m['id'],flush=True)
  except Exception as exc:errors.append(dict(model=m['id'],error=repr(exc),traceback=traceback.format_exc()));traceback.print_exc()
 csvout(E/'J-ratios.csv',entries);csvout(E/'oracle-residual-decomposition.csv',decomp)
 protection=load(C/'sha256-before.json');changed=[]
 for source,h in protection.items():
  if not Path(source).is_file() or sha(source)!=h:changed.append(source)
 save(C/'sha256-after.json',dict(all_unchanged=not changed,protected_files=len(protection),changed=changed))
 taskfail=[]
 for receipt in (E/'models').glob('*/**/run/receipt.json'):
  r=load(receipt)
  if r.get('status')!='done':
   recovery=C/'superseded-pilot-cleanup.json'
   if recovery.exists():
    rr=load(recovery)
    if rr.get('done') and str(receipt)==rr['original_receipt'] and sha(receipt)==rr['original_receipt_sha256'] and load(E/'models/CrI3-G160-short-seed42/pilot-rank-tasks/000/comparison.json')['passed']:
     continue
   taskfail.append(str(receipt))
 size=sum(p.stat().st_size for p in E.rglob('*') if p.is_file());complete=len(learning)==10 and not errors and not changed and not taskfail and size<20*2**30
 by={(r['model'],r['variant']):r for r in entries}
 atests={};ctests={};delta=[];starts=[];ends=[]
 for m in models:
  mid=m['id']
  if mid not in learning:continue
  if m['material']=='CrI3':
   orig=by[mid,'uncorrected']['ratio'];oracle=by[mid,'oracle']['ratio'];within=by[mid,'within_only']['ratio'];denom=orig-oracle;fraction=(orig-within)/denom if abs(denom)>1e-12 else None
   r2={cat:v['nested_CV_R2'] for cat,v in learning[mid]['full'].items()}
   atests[mid]=dict(within_oracle_improvement_fraction=fraction,geometry_grouped_CV_R2=r2,supports_unpredictable_current_invariants=bool(fraction is not None and fraction>=.8 and all(r2[c]<.1 for c in ['I_p','I_s','Cr_d'])))
  else:
   r2=learning[mid]['full']['Ni_d']['nested_CV_R2'];full=by[mid,'full'];ctests[mid]=dict(Ni_d_CV_R2=r2,ratio=full['ratio'],R2_pass=r2>=.4,J_pass=full['ratio']>=.9 and not full['denominator_crosses_zero'])
   a=by[mid,'uncorrected']['J'];b=full['J'];delta.append(b-a);starts.append(a);ends.append(b)
 cp=complete and len(ctests)==6 and all(c['R2_pass'] for c in ctests.values()) and sum(c['J_pass'] for c in ctests.values())>=4
 def dispersion(a):return dict(mean=float(np.mean(a)),sample_std=float(np.std(a,ddof=1)),range=float(np.ptp(a))) if len(a)>1 else None
 dispersions=dict(delta_J=dispersion(delta),uncorrected_J=dispersion(starts),corrected_J=dispersion(ends),unit='eV')
 save(E/'judgements.json',dict(A=atests,C=ctests,C_robust_pass=cp,NiBr2_dispersion=dispersions))
 openingA='A：'+('CrI3 的 within-only oracle 和几何分组学习已完成，逐模型判读见下表。' if complete else '诊断尚未完成，不能判定磁构型相关误差的可学习性。')
 openingB='B：'+('oracle 后的类别一阶分解与直接替换已完成，前两类按实际压低超额排序。' if complete else 'oracle 后误差分解尚未完整，不能判定前两类。')
 openingC='C：'+('SOC 方向特征通过预设有效标准。' if cp else 'SOC 方向特征未通过预设有效标准。' if complete else 'SOC 特征评估尚未完成，不能判断有效。')
 lines=[openingA,openingB,openingC,'','原 validation：NiBr2 100、CrI3 196；train-only 嵌套五折选择 ridge/RBF KRR/64×64 MLP；CrI3 两层 CV 均按几何分组。CI 为 seed=20261017、2000次按结构配对重采样。CrI3 全占据带1–280、6×6×1 k网格、几何固定效应OLS；NiBr2价带109–288、原Huber J13定义。','', '| 模型 | 方案 | J/DFT [95% CI] | MAE (meV) | onsite RMS (meV) |','|---|---|---|---:|---:|']
 for r in entries:
  if r['variant']=='DFT':continue
  lines.append(f"| {r['model']} | {r['variant']} | {r['ratio']:.6f} [{r['ci95_low']:.6f}, {r['ci95_high']:.6f}] | {1000*r['MAE_eV']:.6g} | {1000*r['onsite_gap_RMS_eV']:.6g} |")
 lines+=['','A：几何分解与判读（within-only 的改善占完整 oracle 改善≥80%，且三相关类别 CV R² 均<0.1 才支持预注册结论）。','','| 模型 | within/完整oracle改善 | 类别 CV R² | 支持当前不变量不可预测 |','|---|---:|---|---|']
 for mid,t in atests.items():lines.append(f"| {mid} | {t['within_oracle_improvement_fraction']} | {json.dumps(t['geometry_grouped_CV_R2'])} | {t['supports_unpredictable_current_invariants']} |")
 lines+=['','| 模型 | split | 类别 | 几何方差占比 | 几何内方差占比 |','|---|---|---|---:|---:|']
 for m in models:
  if m['material']!='CrI3':continue
  for kind in ['train','validation']:
   f=E/'models'/m['id']/(kind+'-variance.json')
   if f.exists():
    for cat,t in load(f).items():lines.append(f"| {m['id']} | {kind} | {cat} | {t['between_fraction']:.6f} | {t['within_fraction']:.6f} |")
 lines+=['','B：每模型前两类（全部30类结果及95%区间在 oracle-residual-decomposition.csv；一阶导数在oracle本征态计算）。','','| 模型 | 类别 | oracle比值 | 直接替换后比值 [95% CI] | 一阶 ΔJ1 (meV) |','|---|---|---:|---|---:|']
 for m in models:
  top=sorted([r for r in decomp if r['model']==m['id']],key=lambda r:r['absolute_excess_reduction'],reverse=True)[:2]
  for r in top:lines.append(f"| {r['model']} | {r['category']} | {r['oracle_ratio']:.6f} | {r['direct_ratio']:.6f} [{r['direct_ci95_low']:.6f}, {r['direct_ci95_high']:.6f}] | {r['linear_delta_J']:.6f} |")
 lines+=['','B 的类别沿用旧实验：orbital scalar 指 spin-scalar 矩阵，里面还可含去掉整体δS之后的轨道非标量残差，不能把类别名称中的 scalar 误称仍是整体平移。闭合度在各模型 b-closure.json。','','C：嵌套CV与方向组消融；without_direction 为原v1特征重选模型对照，Br_p 始终复用v1 full校正器。','','| 模型 | 方案 | 类别 | CV R² | 所选算法 |','|---|---|---|---:|---|']
 for mid,variants in learning.items():
  for variant,cats in variants.items():
   for cat,t in cats.items():lines.append(f"| {mid} | {variant} | {cat} | {t['nested_CV_R2']:.6f} | {t['selected']} |")
 lines+=['','NiBr2 ΔJ及起终点离散度（eV；样本标准差）：','','```json',json.dumps(dispersions,indent=2),'```','','保护核验：'+str(len(protection))+'文件；一致='+str(not changed)+'；本实验共享新增='+str(size)+' bytes。首次方法浏览在hash基线之前，不声称覆盖该阶段。未修改旧结果/HANDOFF。']
 if errors or changed or taskfail:lines+=['','缺失/错误：','```json',json.dumps(dict(errors=errors,changed=changed,failed_tasks=taskfail),indent=2,ensure_ascii=False),'```']
 (E/'report.md').write_text('\n'.join(lines)+'\n')
 save(E/'completion.json',dict(done=complete,status='complete' if complete else 'incomplete',models_completed=len(learning),errors=errors,failed_tasks=taskfail,protection_all_unchanged=not changed,protected_files=len(protection),share_bytes=size,bootstrap_seed=20261017,bootstrap_replicates=2000,bootstrap_unit='structure',C_robust_pass=cp))
 if not complete:raise SystemExit(1)
if __name__=='__main__':main()
