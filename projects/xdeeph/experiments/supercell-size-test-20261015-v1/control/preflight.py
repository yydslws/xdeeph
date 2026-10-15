import os
os.environ.update(CUDA_VISIBLE_DEVICES='',JAX_PLATFORMS='cpu',PYTHONDONTWRITEBYTECODE='1',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='8')
import json,tomllib,hashlib,time,zipfile,io,resource,socket,itertools,csv
from pathlib import Path
import numpy as np
R=Path('/share/lws/projects/xdeeph');E=R/'experiments/supercell-size-test-20261015-v1';C=E/'control'
def save(p,x): p.write_text(json.dumps(x,indent=2,ensure_ascii=False)+'\n')
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()
def snapshot(paths):return {str(p):sha(p) for p in sorted(set(paths))}
t0=time.time();models=[m for m in json.loads((R/'experiments/smoothness-hopping-bands-20261014-v1/control/models.json').read_text()) if m['material']=='NiBr2'];graph=Path('/data/home/deeph/work/xDeepH/NiBr2/graph/NiBr2-mag.train-HSwithM.memory.npz');protected=[graph];splits=[]
for m in models:
 p=Path(m['source']);assert p.is_dir(),p
 t=tomllib.loads((p/'train.toml').read_text());s=Path(t['data']['_dataset_split_json']);assert s.is_file(),s
 m['split']=str(s);splits.append(json.loads(s.read_text()));protected.extend([s,p/'train.toml',p/'variables.json'])
 for kind in ['params','states']:
  q=p/kind/'best.pytree'/f'epoch_{m["epoch"]}';assert q.is_dir(),q
  protected.extend(x for x in q.rglob('*') if x.is_file())
cr=R/'checkpoints/CrI3/capacity-scan-gaussian-n160-long/model'
for kind in ['params','states']:
 protected.extend(x for x in (cr/kind/'best.pytree/epoch_338').rglob('*') if x.is_file())
batch=R/'experiments/batch-dependence-20261010';protected.extend(p for p in batch.rglob('*') if p.is_file())
save(C/'models.json',models)
print('HASH_BEGIN',len(protected),flush=True);before=snapshot(protected);save(C/'sha256-before.json',before);print('HASH_DONE',flush=True)
validation=[s.get('validate',s.get('validation')) for s in splits];same=all(v is not None and sorted(v)==sorted(validation[0]) for v in validation)
audit={'validation_sets_equal':same,'validation_count':len(validation[0]) if validation[0] else None,'split_paths':[m['split'] for m in models]};fail=[]
if not same:fail.append('四个模型的验证集不相同或缺少验证集')
if same: audit['first_four_structure_ids']=sorted(validation[0])[:4]
with zipfile.ZipFile(graph) as z:
 def read(k):return np.load(io.BytesIO(z.read(k+'.npy')),allow_pickle=True)
 ids=read('__info__:all_structure_id');ref={k:read('0:'+k) for k in ['lattice','pos','x']};differences=[]
 for i,sid in enumerate(ids):
  for k,v in ref.items():
   a=read(f'{i}:'+k)
   if not np.array_equal(a,v):differences.append({'structure_id':str(sid),'field':k,'max_abs':float(np.max(np.abs(a-v))) if a.shape==v.shape else None})
 audit['structure_count']=len(ids);audit['identical_geometry_and_species']=not differences;audit['geometry_differences']=differences
 if differences:fail.append('NiBr2 所有结构的晶格、位置或元素并非完全相同')
 lat=ref['lattice'].reshape(3,3).astype(float);primitive=lat.copy();primitive[:2]/=3;pos=ref['pos'].astype(float);frac=pos@np.linalg.inv(primitive);species=ref['x'];tile=[]
 # Each species' coset modulo the proposed primitive lattice must be constant.
 for element in np.unique(species):
  ix=np.flatnonzero(species==element);remaining=set(ix.tolist())
  while remaining:
   anchor=min(remaining);delta=frac[list(sorted(remaining))]-frac[anchor];nearest=np.rint(delta);residual=(delta-nearest)@primitive
   norms=np.linalg.norm(residual,axis=1);members=np.array(sorted(remaining))[norms<1e-4]
   residual=(frac[members]-frac[anchor]-np.rint(frac[members]-frac[anchor]))@primitive
   # Least-squares common motif; pairwise diameter >2e-8 rules out any motif with all residuals <1e-8.
   centered=residual-residual.mean(axis=0);diameter=float(np.linalg.norm(residual[:,None]-residual[None,:],axis=-1).max())
   tile.append({'element':int(element),'atom_indices':members.tolist(),'multiplicity':len(members),'anchor_max_residual_A':float(np.linalg.norm(residual,axis=1).max()),'best_fit_max_residual_A':float(np.linalg.norm(centered,axis=1).max()),'pairwise_diameter_A':diameter})
   remaining.difference_update(members.tolist())
 audit['primitive_lattice_A']=primitive.tolist();audit['tiling_groups']=tile
 tiling=len(tile)==3 and all(t['multiplicity']==9 and t['anchor_max_residual_A']<1e-8 for t in tile)
 audit['exact_3x3_tiling_within_1e-8_A']=tiling
 if not tiling:fail.append('27 原子 3×3 胞不满足 3 原子原胞平铺的位置误差 <1e-8 Å')
 attrs=read('0:edge_attr');keys=read('0:edge_key');audit['stored_edge_count']=len(keys);audit['stored_edge_distance_range_A']=[float(attrs[:,0].min()),float(attrs[:,0].max())];audit['edge_rule_status']='若前置几何检查不通过，停止；不推断构图规则'
audit['stop_reasons']=fail;save(C/'preflight.json',audit);print(json.dumps(audit,ensure_ascii=False),flush=True)
print('HASH_END_BEGIN',flush=True);after=snapshot(protected);save(C/'sha256-after.json',after);changed=[p for p in before if before[p]!=after[p]];save(C/'preservation-check.json',{'unchanged':not changed,'changed':changed,'file_count':len(before),'total_protected_bytes':sum(Path(p).stat().st_size for p in before)})
status='stopped_precondition' if fail else 'preflight_passed'
completion={'status':status,'job_ids':[os.environ.get('SLURM_JOB_ID')],'node':socket.gethostname(),'elapsed_seconds':time.time()-t0,'peak_rss_KiB':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,'node_local_scratch_peak_bytes':0,'inference_started':False,'sha256_unchanged':not changed,'stop_reasons':fail,'pilot_inference_resources_measured':False}
save(E/'completion.json',completion)
if fail:
 text='# 结论\n\n1. NiBr2 大超胞误差：未测定，前置条件不成立，按要求停止。\n2. 分母校正能否恢复一致：未测定。\n3. 非重复磁矩共用平均分母的精度损失：未测定。\n\n停止原因：'+ '；'.join(fail)+'。\n\n'
 text+='所有 '+str(len(ids))+' 个结构的晶格、位置、元素完全相同：'+str(not differences)+'。四模型验证集相同：'+str(same)+'。\n\n'
 text+='以存储晶格的 a/3、b/3 为原胞基矢，逐元素检查平移等价原子，结果：\n\n|元素|重数|相对锚点最大残差 Å|最佳共同位置拟合最大残差 Å|残差两点最大距离 Å|\n|---|---:|---:|---:|---:|\n'
 for t in tile:text+=f'|{t["element"]}|{t["multiplicity"]}|{t["anchor_max_residual_A"]:.12g}|{t["best_fit_max_residual_A"]:.12g}|{t["pairwise_diameter_A"]:.12g}|\n'
 text+='\n若残差两点最大距离超过 2e-8 Å，则任何共同原胞位置都无法让全部原子误差低于 1e-8 Å。未修改晶格或位置以绕过前置条件。\n\n|步骤|状态|\n|---|---|\n|A0|未运行|\n|A|未运行|\n|B|未运行|\n|C|未运行|\n|D|未运行|\n\n判读规则：B 有效要求校正后 6×3、6×6 对 DFT 的 H MAE 与 3×3 相差 <1%，且相对差 <1e-6；C 可接受要求 k=8 校正后各误差中位数相对 k=1 增加 <10%。本次没有结果可用于这些判定。\n\n保护文件 SHA256 前后'+('一致' if not changed else '不一致')+'。未生成原始 Hamiltonian。资源统计仅为前置检查，不代表推理试点。\n'
 (E/'report.md').write_text(text)
 for name,fields in [('A-B-supercell.csv',['model','structure_id','supercell','corrected','status']),('C-mixed-batch.csv',['model','structure_id','k','corrected','status']),('C-norm-statistics.csv',['model','layer','time_reversal_group','status']),('D-consistency.csv',['model','configuration','supercell','corrected','status'])]:
  with (E/name).open('w') as f:csv.writer(f).writerow(fields)
else:print('PREFLIGHT_PASS: inference implementation required before pilot submission',flush=True)
