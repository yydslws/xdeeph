from pathlib import Path
import sys,json,csv,zipfile,io,hashlib
import numpy as np
import h5py
ROOT=Path('/share/lws/projects/xdeeph');OUT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'code'))
from evaluation.physical_consistency import decode_graph_labels,read_hdf5_blocks
from evaluation.smoothness.score import npy
from evaluation.spectral_s2 import output_index

def save(p,x):
 tmp=p.with_name(p.name+'.analysis-tmp');tmp.write_text(json.dumps(x,indent=2,ensure_ascii=False)+'\n');tmp.replace(p)
def csvwrite(name,rows,fields=None):
 with (OUT/name).open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=fields or list(rows[0]));w.writeheader();w.writerows(rows)
def main():
 m=json.loads((OUT/'manifest.json').read_text());m['jobs']=[j for j in m['jobs'] if j['name']==sys.argv[1]];assert len(m['jobs'])==1;calibration='--calibration' in sys.argv;partial='--partial' in sys.argv;rows=[];aggregates={};failures=[]
 for job in m['jobs']:
  if calibration and not job['calibration']:continue
  model=next(x for x in m['models'] if x['key']==job['model_key']);p=m['profiles'][job['profile']];d=Path(job['directory'])
  if (OUT/'user-scope-update.json').exists() and model['identity'].startswith('historical-'):
   failures.append({'job':job['name'],'error':'skipped_incompatible: missing basis_rmax; user requested no compatibility changes'});continue
  if partial and not (d/'runtime.json').exists():continue
  try:
   rt=json.loads((d/('runtime-confirmed.json' if (d/'runtime-confirmed.json').exists() else 'runtime.json')).read_text());assert rt['success'] and rt['actual_batches_valid'] and not rt['jax_enable_x64']
   batches=json.loads((d/'actual-batches.json').read_text());assert len(batches)==len(job['expected_batches'])
   actual={}
   for b,expected in zip(batches,job['expected_batches']):
    assert b['global_structure_indices']==expected and b['actual_structure_count']==len(expected)
    for i in expected:actual[i]=b
   cache=d/'mae-confirmed.json'
   if cache.exists():
    saved=json.loads(cache.read_text());assert len(saved['rows'])==len(p['records']);rows+=saved['rows'];aggregates[job['name']]=saved['aggregate'];continue
   files=output_index(d,[r['state_id'] for r in p['records']]);jobrows=[]
   with zipfile.ZipFile(p['graph']) as z:
    mapping=np.load(io.BytesIO(z.read('__info__:elements_orbital_map.npy')),allow_pickle=True).item();common=int(npy(z,'__info__:common_orbital_num.npy'))
    for i,r in enumerate(p['records']):
     sm=npy(z,f'{i}:shape_mask.npy');mask=npy(z,f'{i}:mask.npy');keys=npy(z,f'{i}:edge_key.npy');counts=np.array([sum(2*int(l)+1 for l in mapping[int(a)]) for a in npy(z,f'{i}:x.npy')])
     lab=decode_graph_labels(npy(z,f'{i}:label.npy'),sm,keys,counts,common);vm=decode_graph_labels((sm&mask).astype(np.complex128),sm,keys,counts,common)
     label=np.concatenate([v.ravel() for v in lab]);valid=np.concatenate([v.ravel().real.astype(bool) for v in vm])
     with h5py.File(files[r['state_id']]) as h:assert str(h['entries'].dtype)=='complex64'
     pred=np.concatenate([v.ravel() for v in read_hdf5_blocks(files[r['state_id']],keys,counts)]);assert np.all(np.isfinite(pred))
     delta=np.abs((pred-label)[valid]);assert len(delta)>0
     b=actual[i];row={'model':model['name'],'material':model['material'],'train_bs':model['train_bs'],'inference_bs':job['bs'],'structure_id':r['source_id'],'mae':float(np.mean(delta)),'valid_elements':len(delta),'actual_batch_structures':b['actual_structure_count'],'batch_index':b['batch_index'],'last_incomplete_batch':b['last_incomplete_batch']};jobrows.append(row)
   rows+=jobrows
   agg={'pooled':float(sum(r['mae']*r['valid_elements'] for r in jobrows)/sum(r['valid_elements'] for r in jobrows)),'structure_mean':float(np.mean([r['mae'] for r in jobrows])),'structures':len(jobrows)}
   agg['native_forward_structure_mean']=float(np.mean([x['mae'] for b in batches for x in b.get('native_forward_mae',[])]))
   aggregates[job['name']]=agg
   save(d/'mae-confirmed.json',{'rows':jobrows,'aggregate':agg})
   print(json.dumps({'completed_analysis':job['name'],**agg}),flush=True)
  except Exception as e:failures.append({'job':job['name'],'error':repr(e)})

 print(json.dumps({'job':sys.argv[1],'rows':len(rows),'failures':failures}));return bool(failures)
if __name__=='__main__':sys.exit(main())
