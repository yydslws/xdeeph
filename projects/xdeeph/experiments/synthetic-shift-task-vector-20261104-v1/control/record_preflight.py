import hashlib, io, json, os, time, zipfile
from pathlib import Path
import numpy as np
R=Path('/share/lws/projects/xdeeph')
E=R/'experiments/synthetic-shift-task-vector-20261104-v1'; C=E/'control'
def save(name,data): (C/name).write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n')
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(8*2**20),b''): h.update(b)
 return h.hexdigest()
graph=Path('/small_file/home/deeph/xDeepH/NiBr2/graph/NiBr2-mag.train-HSwithM.memory.npz')
paths=list(json.loads((R/'experiments/finetune-drift-calibration-20261104-v1/control/source-sha256-before.json').read_text()))
refs=['experiments/finetune-drift-calibration-20261104-v1/report.md','experiments/weight-interpolation-radius-20261104-v1/report.md','experiments/j-error-decomposition-20261012-v2/layer-definitions.json','experiments/ni3d-onsite-shift-20261012-v1/control/worker.py','experiments/ni3d-onsite-shift-20261012-v1/control/retry2_worker.py','code/evaluation/physical_consistency.py']
paths += [str(graph)]+[str(R/p) for p in refs]
before={p:sha(p) for p in paths};save('source-sha256-before.json',before)
print('Initial protection hashes recorded',flush=True)
defs=json.loads((R/refs[2]).read_text())
with zipfile.ZipFile(graph) as z:
 def arr(k): return np.load(io.BytesIO(z.read(k+'.npy')),allow_pickle=False)
 meta={k:arr(k).tolist() for k in [n[:-4] for n in z.namelist() if n.endswith('.npy') and ('orbital' in n.lower())]}
 atoms=arr('0:x'); keys=arr('0:edge_key'); label=arr('0:label'); mask=arr('0:shape_mask')
 record=dict(metadata=meta,first_structure_elements=sorted(set(map(int,atoms))),label_shape=list(label.shape),label_dtype=str(label.dtype),shape_mask_shape=list(mask.shape),onsite_atom_count=int(np.sum((keys[:,:3]==0).all(1)&(keys[:,3]==keys[:,4]))))
counts={}
for element,target in [('28','Ni_3d'),('35','Br_p')]:
 labels=defs['spatial_index_labels'][element];ix=[i for i,v in enumerate(labels) if v==target];n=len(labels)
 counts[target]=dict(spatial_indices_zero_based=ix,spatial_orbitals_per_atom=n,spatial_target_count=len(ix),spinful_indices_zero_based=ix+[i+n for i in ix],full_spinful_block_shape=[2*len(ix)]*2)
source=R/'experiments/nibr2-double-long-20261011-v1/control/training/outputs/2026-10-12_03-31-36/model/train.toml'
import tomllib
cfg=tomllib.loads(source.read_text());peak=cfg['process']['train']['optimizer']['init_learning_rate']
space=os.statvfs(E)
save('preflight.json',dict(status='stopped_protocol_definition_conflict',time_unix=time.time(),source_graph=str(graph),source_graph_bytes=graph.stat().st_size,one_copy_GiB=graph.stat().st_size/2**30,stage2_two_copy_GiB=2*graph.stat().st_size/2**30,copy_threshold_GiB=20,share_available_bytes=space.f_bavail*space.f_frsize,lr_peak=peak,ordered_stage1_learning_rates=[peak*f for f in [.01,.03,.10]],orbital_evidence=counts,graph_evidence=record,requested_Br_p_spinful_shape=[6,6],requested_Br_p_trace_divisor=6,decoder_order='label: (spin_row, spin_col, spatial_row, spatial_col); decoded matrix: (spin_row, spatial_row, spin_col, spatial_col)',evidence_sources=refs[2:],copy_started=False,training_started=False,slurm_submitted=False,stage1='未执行',stage2='未执行'))
after={p:sha(p) for p in paths};save('source-sha256-after.json',after)
save('source-protection-check.json',dict(all_unchanged=before==after,file_count=len(paths),files={p:dict(before=before[p],after=after[p],unchanged=before[p]==after[p]) for p in paths}))
assert before==after
print('Complete: protocol conflict recorded; all',len(paths),'protected source files unchanged',flush=True)
