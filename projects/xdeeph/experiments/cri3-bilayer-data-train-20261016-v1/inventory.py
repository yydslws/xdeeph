from pathlib import Path
import json, hashlib, os, time, resource, socket, zipfile, collections
import numpy as np
O=Path(__file__).resolve().parent
R=O.parent.parent
Z=R/'experiments/zenodo-xdeeph-dataset-check-20261015-v1'
G=Path('/data/home/deeph/work/xDeepH/CrI3/graph/CrI3-mag.train-HwithM.memory.npz')
M=R/'checkpoints/CrI3/capacity-scan-gaussian-n160'
T=R/'runs/CrI3/runs-v3/capacity-scan-gaussian-n160'
t=time.monotonic()
protected=[G,M/'dataset_split.json',T/'config.toml',M/'provenance.json',R/'control/runs/CrI3/capacity-scan-gaussian-n160.json',R/'HANDOFF.md',R/'AGENTS.md']
protected+=list((M/'model').rglob('*'))
protected += [Z/x for x in ['record.json','network.py','cpu.sbatch','network-check.json','analyze.py','graph-inspection.json','report.md','sha256-before.json']]
protected=sorted(set(p for p in protected if p.is_file()))
def hashes():
 out={}
 for p in protected:
  h=hashlib.sha256()
  with p.open('rb') as f:
   for b in iter(lambda:f.read(8*1024*1024),b''): h.update(b)
  out[str(p)]={'sha256':h.hexdigest(),'bytes':p.stat().st_size}
 return out
before=hashes()
(O/'sha256-before.json').write_text(json.dumps(before,indent=2))
r={'node':socket.gethostname(),'job_id':os.environ.get('SLURM_JOB_ID')}
with zipfile.ZipFile(G) as z:
 entries=z.infolist()
 r['graph']={'path':str(G),'disk_bytes':G.stat().st_size,'allocated_bytes':G.stat().st_blocks*512,'npz_member_compressed_bytes':sum(e.compress_size for e in entries),'npz_member_uncompressed_bytes':sum(e.file_size for e in entries),'compression_methods':dict(collections.Counter(e.compress_type for e in entries))}
with np.load(G,allow_pickle=True) as z:
 ids=z['__info__:all_structure_id'].astype(str).tolist()
 idx=ids.index('100_1')
 r['graph'].update({'structures':len(ids),'bytes_per_structure_on_disk':G.stat().st_size/len(ids),'dtype':str(z['__info__:dtype']),'sample_id':'100_1','sample_index':idx,'sample_edges':len(z[f'{idx}:edge_key']),'sample_atoms':len(z[f'{idx}:x']),'sample_label_shape':list(z[f'{idx}:label'].shape),'sample_label_dtype':str(z[f'{idx}:label'].dtype),'total_edges':int(z['__info__:edge_num_list'].sum())})
 split=json.loads((M/'dataset_split.json').read_text())
 r['split']={'counts':{k:len(v) for k,v in split.items()},'representation_examples':{k:v[:3] for k,v in split.items()}}
 # Group IDs by their known geometry prefix (the previous experiment checked actual coordinates).
 sets={k:{str(vv).rsplit('_',1)[0] for vv in v} for k,v in split.items()}
 r['split']['geometry_prefix_overlap']={a+'__'+b:len(sets[a]&sets[b]) for a,b in [('train','validate'),('train','test'),('validate','test')]}
 # Confirm geometry leakage from actual graph positions and lattice, independent of ID names.
 geom={}
 for i,sid in enumerate(ids):
  geom[sid]=hashlib.sha256(z[f'{i}:pos'].tobytes()+z[f'{i}:lattice'].tobytes()).hexdigest()
 gsets={k:{geom[str(sid)] for sid in v} for k,v in split.items()}
 r['split']['exact_geometry_hash_overlap']={a+'__'+b:len(gsets[a]&gsets[b]) for a,b in [('train','validate'),('train','test'),('validate','test')]}
 r['split']['distinct_geometry_counts']={k:len(v) for k,v in gsets.items()}
def sizes(p):
 files=[x for x in p.rglob('*') if x.is_file()]
 return {'path':str(p),'files':len(files),'bytes':sum(x.stat().st_size for x in files),'allocated_bytes':sum(x.stat().st_blocks*512 for x in files)}
r['checkpoints']={k:sizes(M/'model'/k) for k in ['params','states']}
r['model_total']=sizes(M/'model')
r['logs']=[{'path':str(p),'bytes':p.stat().st_size} for p in [M/'deepx.log',T/'outputs/2026-09-29_23-17-24/deepx.log'] if p.is_file()]
st=os.statvfs('/share');r['share']={'free_bytes':st.f_bavail*st.f_frsize,'total_bytes':st.f_blocks*st.f_frsize}
after=hashes()
(O/'sha256-after.json').write_text(json.dumps(after,indent=2))
r['sha256_unchanged']=before==after
r['protected_files']=len(before)
r['seconds']=time.monotonic()-t
r['max_rss_kib']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
r['experiment_bytes']=sum(p.stat().st_size for p in O.rglob('*') if p.is_file())
(O/'inventory.json').write_text(json.dumps(r,indent=2,ensure_ascii=False))
print(json.dumps(r,indent=2,ensure_ascii=False),flush=True)
