import os,stat,json,csv,gzip,time,re
from pathlib import Path
from collections import defaultdict
R=Path('/share/lws/projects/xdeeph'); W=Path('/share/lws'); B=Path(__file__).parent.resolve()
C=['a 原始推理输出','b 输入图','c 模型副本','d 缓存','e 运行环境','f checkpoint原件和训练状态','g 分析结果','h 其它']
def classify(p):
 q=p.lower();n=os.path.basename(q);rel=p.removeprefix(str(R)+'/')
 model=re.search(r'/(params|states)/',p)
 if model:
  orig=rel.startswith(('checkpoints/','runs/')) or any(t in q for t in ['/training/','/seed-fresh-','/seed-resumption-','/extra-training/']) and '/outputs/' in q
  return (C[5] if orig else C[2]),p[:model.start()]
 if any(t in q for t in ['/__pycache__/','/pycache/','jax-cache','jax_cache','jax_jit_cache','jax-compilation','shared-training-cache']) or p.startswith('/share/lws/cache/') or p.startswith('/share/lws/.cache/'):
  if n.endswith(('.csv','.json','.md','.log','.out','.err','.yaml','.yml','.toml','.ini')) or 'split' in n:return C[7],''
  return C[3],''
 if p.startswith('/share/lws/environments/') or any(t in q for t in ['/site-packages/','/runtime-deps/','/deps-cuda','/venv/','/.venv/']) or '/tmp/' in q and any(t in q for t in ['/runtime/','/runtime-env/','/python-env/']):return C[4],''
 if n.endswith(('.h5','.hdf5')) and any(t in n for t in ['hamiltonian_pred','hamiltonian_predict','overlap_pred','prediction']):return C[0],''
 if n.endswith(('.npy','.npz')) and any(t in n for t in ['raw-batch','raw-predict','prewrite','output-']):return C[0],''
 if n.endswith(('.npz','.npy','.bin','.pkl','.pickle','.pt')) and any(t in q for t in ['/graph/','/graphs/','hwithm','hswithm']):return C[1],''
 if n.endswith(('.csv','.json','.md','.png','.pdf','.svg','.jpg','.jpeg','.html','.npy','.npz')):return C[6],''
 return C[7],''
def owner(p,m):
 if m:return m
 if p.startswith(str(R)+'/'):
  a=Path(p).relative_to(R).parts;depth=3 if a[0]=='results' else 2
  for special in ['experiments/bs1-test-remeasure-20261010/run-20261011','results/CrI3/dtr-seed-variance-20261010-v1/wide-pilot']:
   if p.startswith(str(R/special)+'/'):return str(R/special)
  return str(R.joinpath(*a[:min(depth,len(a)-1)]))
 a=Path(p).relative_to(W).parts;depth=2 if a[0] in ['environments','cache','.cache','projects','.codex'] else 1
 return str(W.joinpath(*a[:min(depth,len(a)-1)]))
start=time.time();dirs={};groups=defaultdict(lambda:[0,0,0]);models=defaultdict(list);metadata=[];errors=[];seen=set();tot=[0,0,0,0];links=[]
with gzip.open(B/'files.tsv.gz','wt',compresslevel=1) as out:
 w=csv.writer(out,delimiter='\t');w.writerow(['path','category','group','bytes','allocated_bytes','inode','nlink','mtime_ns','physical_bytes'])
 stack=[(str(W),False)]
 while stack:
  p,done=stack.pop()
  if done:
   v=dirs[p];parent=os.path.dirname(p)
   if parent in dirs:
    for i in range(3):dirs[parent][i]+=v[i]
   continue
  dirs[p]=[0,0,0];stack.append((p,True))
  try:
   with os.scandir(p) as it:
    for e in it:
     f=e.path
     if f==str(B):continue
     try:
      st=e.stat(follow_symlinks=False)
      if stat.S_ISDIR(st.st_mode):stack.append((f,False));continue
      if not stat.S_ISREG(st.st_mode):
       if stat.S_ISLNK(st.st_mode):links.append([f,os.readlink(f)])
       continue
      cat,m=classify(f);g=owner(f,m);al=st.st_blocks*512;key=(st.st_dev,st.st_ino);phys=al if key not in seen else 0
      if st.st_nlink>1:seen.add(key)
      w.writerow([f,cat,g,st.st_size,al,st.st_ino,st.st_nlink,st.st_mtime_ns,phys])
      for arr in [dirs[p],groups[(g,cat)]]:arr[0]+=al;arr[1]+=1;arr[2]+=st.st_size
      tot[0]+=al;tot[1]+=1;tot[2]+=st.st_size;tot[3]+=phys
      if m:models[m].append([f,st.st_size,st.st_ino,st.st_nlink,st.st_mtime_ns])
      if f.startswith(str(R)+'/') and st.st_size<30*2**20 and Path(f).suffix in ['.md','.json','.csv','.py','.sh','.sbatch','.toml','.log','.out','.err','.yaml','.yml','.ini'] and not any(t in f for t in ['/site-packages/','/__pycache__/','/.git/','/params/','/states/']):metadata.append([f,st.st_size,cat,g])
      if tot[1]%100000==0:print('files',tot[1],'GiB',round(tot[0]/2**30,2),'seconds',round(time.time()-start),flush=True)
     except OSError as ex:errors.append([f,str(ex)])
  except OSError as ex:errors.append([p,str(ex)])
for name,obj in [('directories.json',dirs),('groups.json',[[g,c,*v] for (g,c),v in groups.items()]),('model-files.json',models),('metadata.json',metadata),('scan-errors.json',errors),('symlinks.json',links),('totals.json',dict(allocated_bytes=tot[0],files=tot[1],logical_bytes=tot[2],unique_allocated_bytes=tot[3],seconds=time.time()-start))]:
 (B/name).write_text(json.dumps(obj,ensure_ascii=False))
rows=[]
for p,v in dirs.items():
 rel=Path(p).relative_to(W).parts
 if len(rel)==1 or p.startswith(str(R)+'/') and len(Path(p).relative_to(R).parts)<=2:rows.append([p,*v])
for name,key in [('overview-by-size.csv',1),('overview-by-files.csv',2)]:
 with (B/name).open('w') as f:
  w=csv.writer(f);w.writerow(['path','allocated_bytes','files','logical_bytes']);w.writerows(sorted(rows,key=lambda x:-x[key]))
with (B/'large-directories.csv').open('w') as f:
 w=csv.writer(f);w.writerow(['path','allocated_bytes','files','logical_bytes']);w.writerows(sorted(([p,*v] for p,v in dirs.items() if v[0]>=2**30 or v[1]>=20000),key=lambda x:-x[1]))
print('DONE',tot,'seconds',round(time.time()-start),flush=True)
