from pathlib import Path
import sys,json,itertools,numpy as np
ROOT=Path('/share/lws/projects/xdeeph');O=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'code'))
from evaluation.fp64_noise_validation import merge_graph
from common.paths import input_path,file_sha256

def config(d,inputdir,dataset,n=1):
 d.mkdir(parents=True,exist_ok=True)
 s=(O/'jobs/A-n1/config.toml').read_text().replace(str(O/'jobs/A-n1/outputs'),str(d/'outputs')).replace(str(O/'inputs/n1'),str(inputdir)).replace('CrI3-batch-dependence-n1',dataset).replace('batch_size = 1',f'batch_size = {n}')
 (d/'config.toml').write_text(s)
for n in [2,4,8]:config(O/f'T7/n{n}',O/f'inputs/n{n}',f'CrI3-batch-dependence-n{n}',n)
z=np.load(O/'inputs/n1/graph/CrI3-batch-dependence-n1.infer-HwithM.memory.npz',allow_pickle=True);old={k:z[k] for k in z.files};lat=z['0:lattice'][0];pos=z['0:pos'];N=len(pos);lookup={tuple(k):i for i,k in enumerate(z['0:edge_key'])};audits=[]
for dims in [(2,1,1),(2,2,1)]:
 tag='x'.join(map(str,dims));d=O/f'T8/{tag}';dims=np.array(dims);cells=np.array(list(itertools.product(*(range(int(x)) for x in dims))));newlat=dims[:,None]*lat;newpos=np.concatenate([pos+c@lat for c in cells]);nc=len(cells)
 keys=[];attrs=[];refs=[]
 # Enumerate neighbors in the new periodic geometry; retain DFT-supported bonds.
 for R in itertools.product(range(-2,3),repeat=3):
  v=newpos[None,:,:]-newpos[:,None,:]+np.array(R)@newlat
  for i,j in zip(*np.where(np.linalg.norm(v,axis=2)<=7.2+1e-8)):
   primitive_R=cells[j//N]-cells[i//N]+np.array(R)*dims;pk=(*primitive_R,int(i%N),int(j%N))
   if pk not in lookup:continue
   keys.append((*R,int(i),int(j)));attrs.append(np.r_[np.linalg.norm(v[i,j]),v[i,j]]);refs.append(lookup[pk])
 keys=np.array(keys);attrs=np.array(attrs);refs=np.array(refs);assert len(keys)==nc*len(lookup);assert (np.bincount(refs,minlength=len(lookup))==nc).all();assert np.max(abs(attrs-z['0:edge_attr'][refs]))<1e-12
 data={k:v for k,v in old.items() if not k.startswith('0:')};data.update({'0:structure_id':np.array('84_4__'+tag),'0:lattice':newlat[None,:,:],'0:pos':newpos,'0:x':np.tile(z['0:x'],nc),'0:magmom':np.tile(z['0:magmom'].astype(np.float64),(nc,1)),'0:edge_key':keys,'0:edge_index':keys[:,3:].T,'0:edge_attr':attrs})
 for field in ['label','mask','shape_mask']:data['0:'+field]=z['0:'+field][refs]
 data.update({'__info__:node_num_list':np.array([nc*N]),'__info__:edge_num_list':np.array([len(keys)]),'__info__:all_structure_id':np.array(['84_4__'+tag])})
 dataset='CrI3-supercell-'+tag;inp=d/'inputs';g=inp/'graph'/f'{dataset}.infer-HwithM.memory.npz';g.parent.mkdir(parents=True,exist_ok=True);np.savez(g,**data);np.save(d/'primitive-edge-map.npy',refs);config(d,inp,dataset)
 audits.append({'supercell':tag,'nodes':nc*N,'edges':len(keys),'each_primitive_edge_multiplicity':nc,'edge_attr_max_error':float(np.max(abs(attrs-z['0:edge_attr'][refs]))),'graph':str(g),'sha256':file_sha256(g)})
(O/'T8-construction.json').write_text(json.dumps(audits,indent=2))
formal=ROOT/'control/evaluations/v3-gated-evaluation-20261001/CrI3/v3-capacity-scan-gaussian-n160-long-2026-09-30_11-54-00/formal';m=json.loads((formal/'manifest.json').read_text());segments=[];records=[]
for profile in ['zero','perturbations']:
 p=m['profiles'][profile];selected=[(i,r) for i,r in enumerate(p['records']) if r['source_id']=='20_7' and (r['name']=='zero-a' if profile=='zero' else r['direction']=='tangent_1')]
 g=input_path(p['graph_path']);assert g.exists(),g
 segments.append((g,selected));records.extend([r for i,r in selected])
d=O/'T9/path';dataset='CrI3-T9-path';g=d/'inputs/graph'/f'{dataset}.infer-HwithM.memory.npz';merge_graph(g,segments);assert len(records)==7;config(d,d/'inputs',dataset)
(O/'T9-path.json').write_text(json.dumps({'formal_manifest':str(formal/'manifest.json'),'records':records,'graph':str(g),'graph_sha256':file_sha256(g)},indent=2))
# New immutable verification baseline, including all pre-existing experiment files.
protected=json.loads((O/'manifest.json').read_text())['protected_sha256'];protected.update({str(p):file_sha256(p) for p in O.rglob('*') if p.is_file() and p.stat().st_mtime<__import__('time').time()-1000 and 'jax-cache' not in str(p)})
(O/'T789-protected-before.json').write_text(json.dumps(protected,indent=2))
