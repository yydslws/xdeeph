"""Read saved magnetic metadata, splits and structure rosters; no model imports."""
import csv, hashlib, io, json
from collections import defaultdict
from datetime import datetime, timezone, timedelta
from pathlib import Path
import numpy as np
R=Path('/share/lws/projects/xdeeph'); E=Path(__file__).resolve().parents[1]
H={}; snapshots=[]; usage=[]
def now():return datetime.now(timezone(timedelta(hours=8))).isoformat()
def sha(b):return hashlib.sha256(b).hexdigest()
def read(p):
 p=Path(p);b=p.read_bytes();h=sha(b)
 if str(p) in H:assert H[str(p)]==h,('source changed',p)
 H[str(p)]=h;return b

def js(p):return json.loads(read(p))
def rows(p):return list(csv.DictReader(io.StringIO(read(p).decode())))
def writejson(n,d):(E/n).write_text(json.dumps(d,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
def writecsv(n,rs):
 assert rs,n
 with (E/n).open('w') as f:
  w=csv.DictWriter(f,fieldnames=list(rs[0]));w.writeheader();w.writerows(rs)
def roster(ex,mat,ids,source,role,model=''):
 for sid in sorted(set(map(str,ids))):
  assert (mat,sid) in structures,(ex,mat,sid)
  usage.append(dict(experiment=ex,material=mat,structure_id=sid,role=role,model=model,source=str(source)))
def npids(p,key='structures'):
 with np.load(io.BytesIO(read(p)),allow_pickle=False) as z:return list(map(str,z[key].tolist()))
def listing(p,pattern):
 fs=sorted(p.glob(pattern));snapshots.append(dict(directory=str(p),pattern=pattern,files=[dict(path=str(q),bytes=q.stat().st_size) for q in fs]));return fs

started=now();read(R/'HANDOFF.md');read(Path(__file__));read(E/'control/verify_graph_moments.py')
table=R/'results/summaries/magnetic-pairs-decomposition-20261009-v1/atom-directions-vs-group-reference.csv'
a=rows(table);structures=defaultdict(list)
for r in a:
 r['value']=float(r['magnitude']);structures[r['material'],r['structure_id']].append(r)
splits={};partitions={};range_rows=[];bounds={};sitebounds={}
for mat in ['NiBr2','CrI3']:
 p=R/'checkpoints'/mat/('capacity-scan-gaussian-n96' if mat=='NiBr2' else 'capacity-scan-gaussian-n160')/'dataset_split.json'
 split=js(p);splits[mat]=split
 allids=[]
 for part,key in [('train','train'),('validation','validate'),('test','test')]:
  for sid in map(str,split[key]):partitions[mat,sid]=part;allids.append(sid)
 assert len(allids)==len(set(allids)) and set(allids)=={s for m,s in structures if m==mat}
 train=[r for sid in map(str,split['train']) for r in structures[mat,sid]]
 for z in sorted({r['atomic_number'] for r in train},key=int):
  vals=[r['value'] for r in train if r['atomic_number']==z];lo,hi=min(vals),max(vals);bounds[mat,z]=lo,hi
  range_rows.append(dict(material=mat,atomic_number=int(z),training_atoms=len(vals),training_min_muB=lo,training_max_muB=hi,split=str(p)))
 for site in {r['atom_index_0based'] for r in train}:
  vals=[r['value'] for r in train if r['atom_index_0based']==site];sitebounds[mat,site]=min(vals),max(vals)
# Verify every explicitly bound split in the relevant modern model rosters.
for name in ['frozen-vs-full-response-20261018-v1','lkag-exchange-20261017-v1','onsite-shift-correction-20261017-v1']:
 for m in js(R/'experiments'/name/'control/models.json'):
  if 'split' in m:assert js(m['split'])==splits[m['material']],('different split',m['id'])
atoms=[];configs=[]
for (mat,sid),rs in sorted(structures.items()):
 vals=[]
 for r in rs:
  z=r['atomic_number'];v=r['value'];lo,hi=bounds[mat,z];below=max(lo-v,0.);above=max(v-hi,0.);sl,sh=sitebounds[mat,r['atom_index_0based']]
  row=dict(material=mat,partition=partitions[mat,sid],structure_id=sid,atom_index_0based=int(r['atom_index_0based']),atomic_number=int(z),magnetic_flag=int(r['magnetic_flag']),magnitude_muB=v,training_min_muB=lo,training_max_muB=hi,below_min_muB=below,above_max_muB=above,excess_muB=max(below,above),outside=bool(below or above),same_site_min_muB=sl,same_site_max_muB=sh,same_site_excess_muB=max(sl-v,v-sh,0.))
  atoms.append(row);vals.append(row)
 bad=[r for r in vals if r['outside']];mag=[r for r in bad if r['magnetic_flag']==1]
 configs.append(dict(material=mat,partition=partitions[mat,sid],structure_id=sid,atoms=len(vals),outside_atoms=len(bad),outside_magnetic_atoms=len(mag),max_excess_muB=max([r['excess_muB'] for r in bad],default=0.),max_magnetic_excess_muB=max([r['excess_muB'] for r in mag],default=0.),outside_atom_indices=';'.join(str(r['atom_index_0based']) for r in bad)))
assert not any(c['outside_atoms'] for c in configs if c['partition']=='train')
byconfig={(c['material'],c['structure_id']):c for c in configs}
# LKAG: actual saved diagnostic rows, with selection as an explicit independent roster check.
n='lkag-exchange-20261017-v1';p=R/'experiments'/n/'lkag-diagnostics.csv'
for r in rows(p):roster(n,r['material'],[r['structure']],p,'saved_lkag',r['model'])
p=R/'experiments'/n/'control/selection.json';selected=js(p)
for mat,d in selected.items():
 assert {u['structure_id'] for u in usage if u['experiment']==n and u['material']==mat}=={str(r['id']) for r in d['selected']}
# Ni error decompositions: exact arrays of analyzed structures (coverage-only Cr lists excluded).
for n in ['j-error-decomposition-20261011-v1','j-error-decomposition-20261012-v2']:
 for p in listing(R/'experiments'/n/'models','*/binned-statistics.npz'):
  roster(n,'NiBr2',npids(p),p,'saved_decomposition',p.parent.name)
# Cr decomposition: actual completed contraction/closure output, not all enumerated geometries.
n='cri3-j-error-decomposition-20261016-v1';p=R/'experiments'/n/'closure.csv'
for r in rows(p):roster(n,'CrI3',[r['structure_id']],p,'saved_decomposition',r['source'])
# Correction: saved per-structure products, independently verify complete split membership.
n='onsite-shift-correction-20261017-v1';onsite_members=[]
for m in js(R/'experiments'/n/'control/models.json'):
 for part,key in [('train','train'),('validation','validate')]:
  d=R/'experiments'/n/'models'/m['id']/part;fs=listing(d,'*.npz');ids=[p.stem for p in fs]
  assert set(ids)==set(map(str,splits[m['material']][key]))
  # File names are the serialization key; verify representative contents without loading Hamiltonians.
  with np.load(io.BytesIO(read(fs[0])),allow_pickle=False) as z:
   assert (str(z['structure'])==fs[0].stem) if 'structure' in z.files else set(map(str,z['groups']))=={fs[0].stem}
  roster(n,m['material'],ids,d,'saved_'+part,m['id']);onsite_members.append((m,part,ids,d))
# MAE/J audit: direct Ni projections, and the reused populations explicitly checked/cited by that audit.
n='mae-j-reference-audit-20261018-v1';p=R/'experiments'/n/'common-reference-by-structure.csv'
for r in rows(p):roster(n,'NiBr2',[r['structure']],p,'direct_common_reference',r['model'])
read(R/'experiments'/n/'control/analyze.py');read(R/'experiments'/n/'control/figures_and_checks.py');read(R/'experiments'/n/'report.md')
for m,part,ids,d in onsite_members:roster(n,m['material'],ids,d,'reused_correction_'+part,m['id'])
p=R/'experiments/cri3-j-error-decomposition-20261016-v1/closure.csv'
for r in rows(p):roster(n,'CrI3',[r['structure_id']],p,'cited_decomposition_population',r['source'])
# Frozen/full: actual saved pair tasks, endpoint caches and completed local/global tables.
n='frozen-vs-full-response-20261018-v1';base=R/'experiments'/n
for filename in ['local-by-structure.csv','global-rotation.csv']:
 p=base/filename
 for r in rows(p):roster(n,'NiBr2' if r['model'].startswith('NiBr2') else 'CrI3',[r.get('structure',r.get('structure_id'))],p,'saved_'+filename,r['model'])
for p in listing(base/'pairs-500','*/*/statistics.json'):
 d=js(p);roster(n,d['material'],[d['id1']]+d['partners'],p,'saved_pair_500',d['model'])
for p in listing(base/'pair-energy-cache','*/*.json'):
 mat='NiBr2' if p.parent.name.startswith('NiBr2') else 'CrI3'
 # Read cache to verify this is a completed scalar result, not an input plan.
 d=js(p)
 if 'full_energy_eV' in d:roster(n,mat,[p.stem],p,'saved_endpoint_energy',p.parent.name)
# Deduplicate repeated bands/variants and keep exact per-source evidence separately.
usage=[dict(zip(u.keys(),v)) for v,u in {tuple(u.values()):u for u in usage}.items()]
summary=[];cross=[]
for n in sorted({u['experiment'] for u in usage}):
 members={(u['material'],u['structure_id']) for u in usage if u['experiment']==n};bad=[byconfig[k] for k in members if byconfig[k]['outside_atoms']];mag=[c for c in bad if c['outside_magnetic_atoms']]
 summary.append(dict(experiment=n,used_configurations=len(members),outside_configurations=len(bad),outside_magnetic_configurations=len(mag),max_excess_muB=max([c['max_excess_muB'] for c in bad],default=0.),max_magnetic_excess_muB=max([c['max_magnetic_excess_muB'] for c in mag],default=0.),NiBr2_outside=sum(c['material']=='NiBr2' for c in bad),CrI3_outside=sum(c['material']=='CrI3' for c in bad),outside_IDs=';'.join(c['material']+':'+c['structure_id'] for c in sorted(bad,key=lambda c:(c['material'],c['structure_id'])))))
 for c in sorted(bad,key=lambda c:(c['material'],c['structure_id'])):
  roles=sorted({u['role'] for u in usage if u['experiment']==n and (u['material'],u['structure_id'])==(c['material'],c['structure_id'])})
  cross.append(dict(experiment=n,**c,roles=';'.join(roles)))
counts=[]
for mat in ['NiBr2','CrI3']:
 for part in ['train','validation','test']:
  cs=[c for c in configs if c['material']==mat and c['partition']==part];bad=[c for c in cs if c['outside_atoms']];mag=[c for c in cs if c['outside_magnetic_atoms']]
  counts.append(dict(material=mat,partition=part,configurations=len(cs),outside_configurations=len(bad),outside_magnetic_configurations=len(mag),outside_atoms=sum(c['outside_atoms'] for c in cs),max_excess_muB=max(c['max_excess_muB'] for c in cs),max_magnetic_excess_muB=max(c['max_magnetic_excess_muB'] for c in cs),outside_IDs=';'.join(c['structure_id'] for c in bad),outside_magnetic_IDs=';'.join(c['structure_id'] for c in mag)))
writecsv('training-ranges.csv',range_rows);writecsv('atoms.csv',atoms);writecsv('configurations.csv',configs);writecsv('outside-atoms.csv',[r for r in atoms if r['outside']]);writecsv('outside-configurations.csv',[c for c in configs if c['outside_atoms']]);writecsv('split-summary.csv',counts);writecsv('experiment-summary.csv',summary);writecsv('experiment-outside-configurations.csv',cross);writecsv('experiment-structure-evidence.csv',usage)
writejson('directory-snapshot.json',snapshots);writejson('sha256-start.json',dict(started_at=started,files=H,note='Hash captured before first read of each source; directory membership snapshotted separately.'))
after={p:sha(Path(p).read_bytes()) for p in H};changed=[p for p in H if H[p]!=after[p]]
writejson('sha256-end.json',dict(finished_at=now(),files=after,all_unchanged=not changed,changed=changed));assert not changed,changed
import subprocess,sys
subprocess.run([sys.executable,'-B',str(E/'control/verify_graph_moments.py')],check=True)
text='# 磁矩大小训练范围只读审计\n\n'
text+='逐原子与同材料、同元素在实际训练split中的全原子[min,max]比较；严格超出才算越界，越界量=max(min−m,m−max,0)，单位μB。计数按(材料,构型ID)去重，不按模型/能带/配对次数累加。训练/validation/test分别为NiBr2 300/100/100、CrI3 588/196/196；已核对相关模型实际split完全一致。磁矩字段来自已有完整逐原子表，无推理、对角化、训练或DFT。\n\n'
text+='另已只读取原图归档的x、magmom及结构ID字段，对44,860个原子的大小、元素、标志逐项精确核对，全部一致；未读取H/S。磁矩归档成员的开始/结束SHA256与文件size/mtime也未变，详见graph-moments-verification.json。\n\n'
text+='全部原子口径包含magnetic_flag=0的Br/I记录；另列magnetic_flag=1的Ni/Cr口径，避免把配体原始大小越界与磁性原子大小越界混为一谈。atoms.csv还提供同原子序号训练范围敏感性列，但主表采用同元素范围，与此前264的训练下界口径一致。\n\n'
text+='|材料/元素Z|训练min (μB)|训练max (μB)|\n|---|---:|---:|\n'
for r in range_rows:text+=f"|{r['material']}/{r['atomic_number']}|{r['training_min_muB']:.12g}|{r['training_max_muB']:.12g}|\n"
text+='\n|材料|split|构型数|越界构型（全部原子）|越界构型（仅Ni/Cr）|最大越界(μB)|Ni/Cr最大越界(μB)|\n|---|---|---:|---:|---:|---:|---:|\n'
for c in counts:text+='|'+ '|'.join(str(c[k]) if not k.startswith('max_') else f'{c[k]:.9g}' for k in ['material','partition','configurations','outside_configurations','outside_magnetic_configurations','max_excess_muB','max_magnetic_excess_muB'])+'|\n'
text+='\n## 实验交叉表\n\n|实验|用过的越界构型数（全部原子）|最大越界量(μB)|其中Ni/Cr越界构型数|Ni/Cr最大越界量(μB)|\n|---|---:|---:|---:|---:|\n'
for r in summary:text+=f"|{r['experiment']}|{r['outside_configurations']}|{r['max_excess_muB']:.9g}|{r['outside_magnetic_configurations']}|{r['max_magnetic_excess_muB']:.9g}|\n"
text+='\n“用过”以已保存结果结构ID为准；LKAG选取表经实际诊断行复核；Ni分解用保存NPZ的structures；Cr分解用closure行（不把覆盖盘点的980构型当作已分析）；onsite用train/validation实际单构型产物并核对split。MAE/J审计包含其直接计算的Ni训练集及其检查/引用的onsite和Cr分解结果总体，roles列明确区分直接、复用和引用；此行不能解读为该实验重新推理过这些构型。\n\n'
text+='frozen/full行是本次快照中已保存的局部/全局结果、500对任务结果及端点能量缓存的并集；未将仅预抽样、排队或待运行的2000对清单算作使用。其正在运行的作业不受影响，后续新完成结果不自动更新本审计。264修改大小扫描按原构型264计一次，本表盘点原数据大小，不将合成扫描点加入dataset split。\n\n## 越界构型ID\n\n'
text+='|材料|构型ID|split|原子序号（0起始）|元素|大小(μB)|低于训练下界(μB)|\n|---|---|---|---:|---|---:|---:|\n'
for r in atoms:
 if r['outside']:
  text+=f"|{r['material']}|{r['structure_id']}|{r['partition']}|{r['atom_index_0based']}|{ {28:'Ni',35:'Br',24:'Cr',53:'I'}[r['atomic_number']]}|{r['magnitude_muB']:.12g}|{r['below_min_muB']:.12g}|\n"
text+='\n本次4个越界原子均低于训练下界，没有高于上界的原子。\n\n'
for c in counts:
 text+=f"- {c['material']} {c['partition']}：全部原子 `{c['outside_IDs'] or '无'}`；仅Ni/Cr `{c['outside_magnetic_IDs'] or '无'}`。\n"
text+='\n逐原子越界量见outside-atoms.csv，全构型状态见configurations.csv，实验×越界ID及最大量见experiment-outside-configurations.csv；完整成员与证据来源见experiment-structure-evidence.csv。开始/结束SHA256全部一致；仅本新目录产生文件，旧实验及HANDOFF均未修改。范围越界只表示经验输入分布之外，本审计不据此判定任何旧科学结论失效。\n'
(E/'report.md').write_text(text)
writejson('completion.json',dict(done=True,started_at=started,finished_at=now(),inference=False,eigensolve=False,training=False,DFT=False,source_files_unchanged=True,structures=len(configs),atoms=len(atoms),experiments=len(summary),report=str(E/'report.md'),bytes_added=sum(p.stat().st_size for p in E.rglob('*') if p.is_file())))
print(json.dumps(dict(split_summary=counts,experiment_summary=summary),ensure_ascii=False,indent=2))
