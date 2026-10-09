"""Read-only full canonical graph audit; no rounding-based geometry grouping."""
import os
os.environ['CUDA_VISIBLE_DEVICES']='';os.environ['JAX_PLATFORMS']='cpu'
import sys,json,io,zipfile,csv,gzip,hashlib
from pathlib import Path
from collections import Counter
from itertools import combinations
import numpy as np
ROOT=Path('/share/lws/projects/xdeeph');C=ROOT/'control/magnetic-pairs-decomposition-20261009-v1';OUT=ROOT/'results/summaries/magnetic-pairs-decomposition-20261009-v1';sys.path.insert(0,str(ROOT/'code'))
from common.paths import file_sha256,checkpoint_binding
from evaluation.directional_benchmark_inputs import to_cartesian
TOL=1e-6

def save(p,v):p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(v,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
def write(path,rows):
 if not rows:return
 with path.open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def digest(b):return hashlib.sha256(b).hexdigest()
def states():
 OUT.mkdir()
 protected={str(ROOT/'HANDOFF.md'):file_sha256(ROOT/'HANDOFF.md')};summary={};source_stats={};allmembers=[];allref=[]
 for mat,gt in [('NiBr2','HSwithM'),('CrI3','HwithM')]:
  graph=ROOT/'datasets'/(mat+'-graph')/(mat+'-mag.train-'+gt+'.memory.npz');stat=graph.stat();source_stats[str(graph)]={'resolved':str(graph.resolve()),'size':stat.st_size,'mtime_ns':stat.st_mtime_ns}
  splitpath=ROOT/'checkpoints'/mat/'capacity-scan-gaussian-n96/dataset_split.json';split=json.loads(splitpath.read_text());protected[str(splitpath)]=file_sha256(splitpath)
  membership={str(s):key for key,ss in split.items() for s in ss};assert len(membership)==sum(len(ss) for ss in split.values())
  split_audits=[]
  with (ROOT/'results/summaries/basis-size-comparison'/f'{mat}.csv').open() as f:
   formal=list(csv.DictReader(f));assert len(formal)==12
  for row in formal:
   sp=Path(checkpoint_binding(mat,row['run_id'])['model_path']).parent/'dataset_split.json';s=json.loads(sp.read_text());assert s==split
   protected[str(sp)]=file_sha256(sp);split_audits.append({'run_id':row['run_id'],'split_path':str(sp),'same_membership_and_order':True})
  records=[];field_provenance=[]
  with zipfile.ZipFile(graph) as z:
   def arr(name):
    payload=z.read(name);field_provenance.append({'member':name,'sha256':digest(payload)})
    return np.load(io.BytesIO(payload),allow_pickle=False)
   ids=arr('__info__:all_structure_id.npy');assert set(map(str,ids))==set(membership)
   for i,s in enumerate(ids):
    records.append({'sid':str(s),'index':i,'partition':membership[str(s)],'lattice':arr(f'{i}:lattice.npy').reshape(3,3),'pos':arr(f'{i}:pos.npy'),'x':arr(f'{i}:x.npy'),'magmom':arr(f'{i}:magmom.npy').astype(np.float64)})
  groups=[]
  # Complete-link boxes: every member pair has coordinate max difference <= tol.
  for r in records:
   joined=False
   for g in groups:
    if not np.array_equal(r['x'],g['x']) or r['pos'].shape!=g['pos_min'].shape:continue
    if max(float(np.max(np.maximum(g['pos_max'],r['pos'])-np.minimum(g['pos_min'],r['pos']))),float(np.max(np.maximum(g['lat_max'],r['lattice'])-np.minimum(g['lat_min'],r['lattice']))))<=TOL:
     g['members'].append(r);g['pos_min']=np.minimum(g['pos_min'],r['pos']);g['pos_max']=np.maximum(g['pos_max'],r['pos']);g['lat_min']=np.minimum(g['lat_min'],r['lattice']);g['lat_max']=np.maximum(g['lat_max'],r['lattice']);joined=True;break
   if not joined:groups.append({'members':[r],'x':r['x'],'pos_min':r['pos'].copy(),'pos_max':r['pos'].copy(),'lat_min':r['lattice'].copy(),'lat_max':r['lattice'].copy()})
  details=[];pair_total=0
  pairsfile=OUT/f'{mat}-all-pair-magnetic-differences.csv.gz'
  with gzip.open(pairsfile,'wt',newline='') as pf:
   writer=csv.DictWriter(pf,fieldnames=['group_id','A','B','partition_A','partition_B','changed_direction_atoms_0based','angles_deg','magnitude_difference_B_minus_A','direction_change_count','maximum_angle_deg','maximum_abs_magnitude_difference','same_magnitudes_at_1e6','undefined_direction_atoms_0based']);writer.writeheader()
   for gi,g in enumerate(groups):
    members=g['members'];gid=f'{mat}-geometry-{gi+1:03d}';base=members[0];vectors=np.array([to_cartesian(r['magmom']) for r in members]);radii=np.array([r['magmom'][:,1] for r in members]);active=radii>1e-12
    unique=len({digest(np.ascontiguousarray(v).tobytes()) for v in vectors});qualifies=len(members)>1 and unique>1
    if not qualifies:
     for r in members:allmembers.append({'material':mat,'group_id':gid,'structure_id':r['sid'],'graph_index':r['index'],'partition':r['partition'],'group_size':len(members),'different_magnetic_configurations':False})
     continue
    unit=np.divide(vectors,radii[:,:,None],out=np.zeros_like(vectors),where=active[:,:,None]);anglo=np.inf;anghi=0.;magmax=0.;changed_union=set();same_mag_pairs=0;paircount=0
    for ai,bi in combinations(range(len(members)),2):
     aa,bb=members[ai],members[bi];valid=active[ai]&active[bi]
     angles=np.zeros(len(g['x']));angles[valid]=np.rad2deg(np.arctan2(np.linalg.norm(np.cross(unit[ai,valid],unit[bi,valid]),axis=1),np.einsum('ij,ij->i',unit[ai,valid],unit[bi,valid])))
     changed=np.flatnonzero(valid&(angles>1e-6));dm=radii[bi]-radii[ai];undefined=np.flatnonzero(active[ai]!=active[bi]);same=bool(np.max(abs(dm))<=TOL);same_mag_pairs+=same
     if len(changed):anglo=min(anglo,float(angles[changed].min()));anghi=max(anghi,float(angles[changed].max()));changed_union.update(map(int,changed))
     magmax=max(magmax,float(abs(dm).max()));paircount+=1
     writer.writerow({'group_id':gid,'A':aa['sid'],'B':bb['sid'],'partition_A':aa['partition'],'partition_B':bb['partition'],'changed_direction_atoms_0based':json.dumps(changed.tolist()),'angles_deg':json.dumps(angles[changed].tolist()),'magnitude_difference_B_minus_A':json.dumps(dm.tolist()),'direction_change_count':len(changed),'maximum_angle_deg':float(angles.max()),'maximum_abs_magnitude_difference':float(abs(dm).max()),'same_magnitudes_at_1e6':same,'undefined_direction_atoms_0based':json.dumps(undefined.tolist())})
    pair_total+=paircount
    for ri,r in enumerate(members):
     allmembers.append({'material':mat,'group_id':gid,'structure_id':r['sid'],'graph_index':r['index'],'partition':r['partition'],'group_size':len(members),'different_magnetic_configurations':True})
     for atom in range(len(g['x'])):
      valid=active[0,atom]&active[ri,atom];angle=float(np.rad2deg(np.arctan2(np.linalg.norm(np.cross(unit[0,atom],unit[ri,atom])),np.dot(unit[0,atom],unit[ri,atom])))) if valid else None
      allref.append({'material':mat,'group_id':gid,'reference_structure':base['sid'],'structure_id':r['sid'],'partition':r['partition'],'atom_index_0based':atom,'atomic_number':int(g['x'][atom]),'magnetic_flag':int(r['magmom'][atom,0]),'reference_magnitude':float(radii[0,atom]),'magnitude':float(radii[ri,atom]),'magnitude_difference':float(radii[ri,atom]-radii[0,atom]),'direction_angle_vs_reference_deg':angle,'theta_deg':float(r['magmom'][atom,2]),'phi_deg':float(r['magmom'][atom,3])})
    details.append({'group_id':gid,'size':len(members),'distinct_cartesian_magmom_count':unique,'partition_counts':dict(Counter(r['partition'] for r in members)),'structure_ids':[{k:r[k] for k in ('sid','index','partition')} for r in members],'maximum_lattice_pair_abs_difference':float((g['lat_max']-g['lat_min']).max()),'maximum_pos_pair_abs_difference':float((g['pos_max']-g['pos_min']).max()),'changed_direction_atoms_0based':sorted(changed_union),'changed_direction_atomic_numbers':[int(g['x'][i]) for i in sorted(changed_union)],'angle_range_changed_deg':[float(anglo) if np.isfinite(anglo) else None,anghi],'maximum_abs_magnitude_difference':magmax,'pair_count':paircount,'same_magnitude_at_1e6_pair_count':same_mag_pairs,'reference':base['sid']})
  summary[mat]={'structure_count':len(records),'partition_counts':{k:len(v) for k,v in split.items()},'geometry_group_count_including_singletons':len(groups),'same_geometry_different_magmom_group_count':len(details),'groups':details,'all_pair_count':pair_total,'all_pair_details':str(pairsfile),'source':str(graph),'split':str(splitpath),'split_audits':split_audits}
  save(OUT/f'{mat}-source-read-provenance.json',field_provenance);print(mat,'structures',len(records),'geometry groups',len(groups),'magnetic groups',len(details),'pairs',pair_total,flush=True)
 write(OUT/'group-members.csv',allmembers);write(OUT/'atom-directions-vs-group-reference.csv',allref);save(OUT/'geometry-groups.json',summary);save(C/'protected-sources.json',protected);save(C/'source-cache-stats.json',source_stats)
 lines=['# 同几何、不同磁构型：全部原始图缓存只读盘点','','按原子原有编号匹配 lattice 与 pos，绝对容差 1e-6、rtol=0；同时要求原子数和原子种类/顺序一致。不使用坐标重排、空间群、周期平移等价或容差链式合并。每组全部成员的 lattice 与 pos 最大差均不超过容差。源缓存虽名为 train，实际包含各材料所有 train/validation/test 结构，已核对 ID 集合完全覆盖保存 split；当前 12 模型 split 均相同。','','“只有 magmom 不同”指几何输入相同而磁矩配置不同，DFT H 标签理应可以不同。磁矩模长变化与方向变化分别报告；不能把模长也变化的样本称为严格 fixed-|m| 旋转。方向变化阈值为 1e-6 度；角度使用 Cartesian 向量的 atan2(cross,dot)，非磁性/零向量方向不定义。','','| 材料 | 全部结构 | train / validation / test | 几何组总数 | 同几何且磁矩不同组数 | 组内结构数 |','|---|---:|---|---:|---:|---|']
 for mat,m in summary.items():lines.append(f"| {mat} | {m['structure_count']} | {m['partition_counts']['train']} / {m['partition_counts']['validate']} / {m['partition_counts']['test']} | {m['geometry_group_count_including_singletons']} | {len(m['groups'])} | {', '.join(str(g['size']) for g in m['groups'])} |")
 lines+=['','每个结构的所属分组与划分见 [group-members.csv](group-members.csv)；组内逐原子相对参考构型的方向变化见 [atom-directions-vs-group-reference.csv](atom-directions-vs-group-reference.csv)。全部结构对的哪些原子改变、各原子的角度与模长变化记录在每材料的 all-pair-magnetic-differences.csv.gz；没有遗漏训练/测试结构。完整分组信息见 [geometry-groups.json](geometry-groups.json)。','','| 组 | 大小 | train / validation / test | 方向变化原子（0 起） | 方向变化角度范围（度） | 最大模长变化 | 同模长对数（1e-6） / 总对数 |','|---|---:|---|---|---|---:|---|']
 for mat,m in summary.items():
  for g in m['groups']:
   counts=g['partition_counts'];lo,hi=g['angle_range_changed_deg'];lines.append(f"| {g['group_id']} | {g['size']} | {counts.get('train',0)} / {counts.get('validate',0)} / {counts.get('test',0)} | {','.join(map(str,g['changed_direction_atoms_0based']))} | {lo:.6g}–{hi:.6g} | {g['maximum_abs_magnitude_difference']:.7g} | {g['same_magnitude_at_1e6_pair_count']} / {g['pair_count']} |")
 (OUT/'geometry-results.md').write_text('\n'.join(lines)+'\n');return summary
if __name__=='__main__':states()
