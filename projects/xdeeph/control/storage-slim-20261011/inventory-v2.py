"""Read-only GNU find metadata stream; efficient aggregation without repeated stat."""
import subprocess,json,csv,time,os
from pathlib import Path
from collections import defaultdict
R='/share/lws/projects/xdeeph';B=Path(__file__).resolve().parent
roots=[R+'/'+n for n in ['runs','checkpoints','results','control','tmp','code','datasets','experiments']]+['/share/lws/cache'];cut=time.time()-48*3600
agg=defaultdict(lambda:dict(bytes=0,allocated=0,files=0,recent_bytes=0,recent_files=0,categories=defaultdict(int)))
def category(p):
 if '.jax_jit_cache' in p or 'jax-cache' in p or 'shared-training-cache' in p:return 'JAX 编译缓存'
 if '/params/' in p or '/states/' in p:return '推理时复制的模型参数' if '/points/' in p or '/runtime-model/' in p else '训练 checkpoint'
 if p.endswith(('.h5','.hdf5')) and 'hamiltonian' in p:return '原始推理 HDF5'
 if '/tmp/' in p or '/pycache/' in p:return '/share 上的 TMPDIR'
 if 'graph' in p and p.endswith(('.npz','.npy')):return '输入图'
 if p.endswith(('.log','.out','.err')):return '日志'
 if p.endswith(('.csv','.json')):return '汇总结果'
 return '其它'
for root in roots:
 # Only specifically requested project roots and the additional large experiments root.
 proc=subprocess.Popen(['find',root,'-xdev','-type','f','-printf','%s %b %T@ %p\n'],stdout=subprocess.PIPE,text=True)
 count=0
 for line in proc.stdout:
  try:bs,blocks,modified,p=line.rstrip('\n').split(' ',3);bs=int(bs);blocks=int(blocks)*512;modified=float(modified)
  except ValueError:continue
  par=os.path.dirname(p);cat=category(p);count+=1
  while par.startswith(root):
   a=agg[par];a['bytes']+=bs;a['allocated']+=blocks;a['files']+=1;a['categories'][cat]+=blocks
   if modified>=cut:a['recent_bytes']+=bs;a['recent_files']+=1
   if par==root:break
   par=os.path.dirname(par)
 code=proc.wait();assert code==0,(root,code)
 print('SCANNED',root,count,flush=True)
(B/'inventory-all-v2.json').write_text(json.dumps(agg,ensure_ascii=False));(B/'inventory-totals.json').write_text(json.dumps({r:agg[r] for r in roots},indent=2,ensure_ascii=False))
rows=[]
for p,a in sorted(agg.items(),key=lambda x:-x[1]['allocated']):
 if p in roots:continue
 rel=p[len(R)+1:] if p.startswith(R+'/') else p
 use='活动/排队作业及依赖；保留' if 'basis-seeds-followup' in p or 'energy-validation' in p or 'reference-bootstrap' in p or 'robust-implied-exchange' in p else '未发现直接活动引用；不代表可删除'
 rows.append(dict(path=p,size_bytes=a['allocated'],size_GiB=round(a['allocated']/2**30,3),file_count=a['files'],experiment=rel.split('/')[2] if rel.startswith('results/summaries/') else rel.split('/')[1] if '/' in rel else rel,type=max(a['categories'],key=a['categories'].get),active_job=use,recent48h_bytes=a['recent_bytes']))
 if len(rows)==30:break
with (B/'inventory-top30.csv').open('w') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
print('DONE',flush=True)
