from pathlib import Path
import sys,json,csv,zipfile,io,hashlib
import numpy as np
import h5py
ROOT=Path('/share/lws/projects/xdeeph');OUT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'code'))
from evaluation.physical_consistency import decode_graph_labels,read_hdf5_blocks
from evaluation.smoothness.score import npy
from evaluation.spectral_s2 import output_index

def save(p,x):p.write_text(json.dumps(x,indent=2,ensure_ascii=False)+'\n')
def csvwrite(name,rows,fields=None):
 with (OUT/name).open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=fields or list(rows[0]));w.writeheader();w.writerows(rows)
def main():
 m=json.loads((OUT/'manifest.json').read_text());calibration='--calibration' in sys.argv;partial='--partial' in sys.argv;rows=[];aggregates={};failures=[]
 for job in m['jobs']:
  if calibration and not job['calibration']:continue
  model=next(x for x in m['models'] if x['key']==job['model_key']);p=m['profiles'][job['profile']];d=Path(job['directory'])
  if (OUT/'user-scope-update.json').exists() and model['identity'].startswith('historical-'):
   failures.append({'job':job['name'],'error':'skipped_incompatible: missing basis_rmax; user requested no compatibility changes'});continue
  if partial and not (d/'runtime.json').exists():continue
  try:
   rt=json.loads((d/('runtime-confirmed.json' if (d/'runtime-confirmed.json').exists() else 'runtime.json')).read_text());
   if not rt['success']:raise RuntimeError((d/'inference.log').read_text().splitlines()[-1])
   assert rt['actual_batches_valid'] and not rt['jax_enable_x64']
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
 csvwrite('per-structure.csv',rows,['model','material','train_bs','inference_bs','structure_id','mae','valid_elements','actual_batch_structures','batch_index','last_incomplete_batch'])
 cal=[]
 for model in m['models']:
  if not model['calibration']:continue
  j=next(j for j in m['jobs'] if j['model_key']==model['key']);a=aggregates.get(j['name'],{})
  cal.append({'model':model['name'],'log_test_mae':model['log_test_mae'],**a,'pooled_relative_error':abs(a.get('pooled',float('inf'))/model['log_test_mae']-1),'structure_mean_relative_error':abs(a.get('structure_mean',float('inf'))/model['log_test_mae']-1)})
 tolerance=m['calibration_relative_tolerance'];passing=[metric for metric in ['pooled','structure_mean'] if all(c[metric+'_relative_error']<=tolerance for c in cal)]
 # Prefer the closer method if both summaries pass the calibration.
 primary=min(passing,key=lambda metric:sum(c[metric+'_relative_error'] for c in cal)) if passing else None
 calibration_job_names={j['name'] for j in m['jobs'] if j['calibration']}
 gate=primary is not None and not any(f['job'] in calibration_job_names for f in failures)
 save(OUT/'calibration.json',{'passed':gate,'primary_metric':primary,'relative_tolerance':tolerance,'models':cal,'failures':failures})
 save(OUT/'aggregates.json',{'primary_metric':primary,'aggregates':aggregates,'failures':failures})
 summary=[]
 for model in m['models']:
  jobs=[j for j in m['jobs'] if j['model_key']==model['key']];a={j['bs']:aggregates.get(j['name'],{}) for j in jobs}
  v1=a.get(1,{}).get(primary,'') if primary else '';vt=a.get(model['train_bs'],{}).get(primary,'') if primary else ''
  summary.append({'model':model['name'],'material':model['material'],'train_bs':model['train_bs'],'test_structures':len(m['profiles'][model['profile']]['records']),'deepx_test_mae':model['log_test_mae'],'train_bs_inference_mae':vt,'bs1_inference_mae':v1,'bs1_over_train_bs':v1/vt if v1 and vt else '', 'bs1_over_deepx':v1/model['log_test_mae'] if v1 else '', 'bs1_pooled':a.get(1,{}).get('pooled',''),'bs1_structure_mean':a.get(1,{}).get('structure_mean',''),'train_bs_pooled':a.get(model['train_bs'],{}).get('pooled',''),'train_bs_structure_mean':a.get(model['train_bs'],{}).get('structure_mean',''),'status':'skipped_incompatible' if (OUT/'user-scope-update.json').exists() and model['identity'].startswith('historical-') else ('calibration_failed' if not gate else ('done' if v1 and vt else ('failed_incompatible' if any(Path(j['directory'],'runtime.json').exists() and not json.loads(Path(j['directory'],'runtime.json').read_text())['success'] for j in jobs) else 'not_run')))})
 csvwrite('summary.csv',summary)
 text=('校验未通过，已按要求停止；尚不能判断推理 bs 对其他模型的影响。' if not gate else ('两个 bs=1 方法校验通过，其他模型尚未全部完成。' if calibration else '已完成的推理结果已汇总，其余作业状态见下表。'))+'\n\n'
 fields=list(summary[0]);text+='| '+' | '.join(fields)+' |\n| '+' | '.join(['---']*len(fields))+' |\n'
 for r in summary:text+='| '+' | '.join(f'{r[k]:.8g}' if isinstance(r[k],float) else str(r[k]) for k in fields)+' |\n'
 text+='\n历史失败尝试（均未用于 MAE）：'+(OUT/'attempt-failures.json').read_text()+'\n'
 text+='\n方法：原 checkpoint split 的 test 列表，顺序不变；原训练图 DFT 标签；fp32、by_structure、binding 指定 best epoch。MAE 使用所有有效复数 Hamiltonian 元素的误差模长。保留 pooled 和逐结构均值。推理配置、环境复用指定实验，target_symmetrize=true。前向入口排除 global_batch=-1 的 padding，核对每批全局结构索引及节点数。最后不足一批单独标记。校验允许相对误差 1%，主汇总选择两个校验模型均通过且总偏差更小的方式。\n\n校验结果：\n\n```json\n'+json.dumps(cal,indent=2,ensure_ascii=False)+'\n```\n\n失败作业：'+json.dumps(failures,ensure_ascii=False)+'\n\n控制记录：历史模型没有 control/runs 对应 JSON，不能作三方核对，注册表与 train.toml 的核对见 inventory.json；不使用其他同名正式模型的 JSON 冒充历史记录。\n'
 (OUT/'results.md').write_text(text)
 print(json.dumps({'gate_passed':gate,'primary':primary,'calibration':cal,'failures':failures},ensure_ascii=False))
 return 0 if gate else 2
if __name__=='__main__':sys.exit(main())
