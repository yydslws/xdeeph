"""Bounded, read-only storage census. Does not follow directory symlinks."""
import os,json,csv,subprocess,time
from pathlib import Path
from collections import defaultdict
R=Path('/share/lws/projects/xdeeph');O=R/'control/storage-slim-20261011'
cut=time.time()-48*3600
roots=[R/n for n in ['runs','checkpoints','results','control','tmp','code','datasets']]+[Path('/share/lws/cache')]
def category(p):
 s=str(p)
 if '.jax_jit_cache' in s or 'jax-cache' in s:return 'JAX 编译缓存'
 if '/params/' in s or '/states/' in s:
  return '推理时复制的模型参数' if '/points/' in s or '/runtime-model/' in s else '训练 checkpoint'
 if p.suffix in ['.h5','.hdf5'] and 'hamiltonian' in p.name:return '原始推理 HDF5'
 if '/tmp/' in s or '/pycache/' in s:return '/share 上的 TMPDIR'
 if 'graph' in s and p.suffix in ['.npz','.npy']:return '输入图'
 if p.suffix in ['.log','.out','.err']:return '日志'
 if p.suffix in ['.csv','.json']:return '汇总结果'
 return '其它'
# First two directory levels, then descend only large children. du supplies allocated bytes.
levels=[]
for root in roots:
 if root.exists():
  cmd=['du','-x','-B1','--max-depth=2',str(root)]
  t=subprocess.run(cmd,capture_output=True,text=True)
  (O/('du-'+root.name+'.txt')).write_text(t.stdout)
  for l in t.stdout.splitlines():
   b,p=l.split('\t',1);levels.append((int(b),Path(p)))
print('DU_DONE',flush=True)
# Full metadata only for requested roots: size/category/recent totals and directory file counts.
agg=defaultdict(lambda:dict(bytes=0,allocated=0,files=0,recent_bytes=0,recent_files=0,categories=defaultdict(int)))
for root in roots:
 if not root.exists():continue
 subprocess.run(['find',str(root),'-xdev','-type','f','-newermt','48 hours ago','-printf','%s %p\n'],stdout=(O/('recent-'+root.name+'.txt')).open('w'),check=True)
 for directory,ds,fs in os.walk(root,followlinks=False):
  ds[:]=[d for d in ds if not Path(directory,d).is_symlink()]
  for name in fs:
   p=Path(directory,name)
   try:
    st=p.lstat()
    if p.is_symlink():continue
   except FileNotFoundError:continue
   cat=category(p);par=p.parent
   while par.is_relative_to(root):
    a=agg[str(par)];a['bytes']+=st.st_size;a['allocated']+=st.st_blocks*512;a['files']+=1;a['categories'][cat]+=st.st_blocks*512
    if st.st_mtime>=cut:a['recent_bytes']+=st.st_size;a['recent_files']+=1
    if par==root:break
    par=par.parent
 print('SCANNED',root,flush=True)
(O/'inventory-all.json').write_text(json.dumps(agg,ensure_ascii=False))
rows=[]
# Top 30 informative directories, exclude requested root totals; nested totals explicitly not additive.
for p,a in sorted(agg.items(),key=lambda x:x[1]['allocated'],reverse=True):
 if Path(p) in roots:continue
 cats=a['categories'];typ=max(cats,key=cats.get) if cats else '其它'
 rel=str(Path(p).relative_to(R)) if Path(p).is_relative_to(R) else p
 active='可能被活动/排队作业使用；保留' if 'basis-seeds-followup' in rel or p==str(R/'code/CrI3/.jax_jit_cache') else '未发现直接活动作业；依赖需逐个复核'
 rows.append(dict(path=p,size_bytes=a['allocated'],size_GiB=round(a['allocated']/2**30,3),file_count=a['files'],experiment=rel.split('/')[2] if rel.startswith('results/summaries/') else rel.split('/')[1] if '/' in rel else rel,type=typ,active_job=active,recent48h_bytes=a['recent_bytes']))
 if len(rows)==30:break
with (O/'inventory-top30.csv').open('w') as f:
 w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
(O/'inventory-totals.json').write_text(json.dumps({str(r):agg[str(r)] for r in roots},indent=2,ensure_ascii=False))
print('DONE',flush=True)
