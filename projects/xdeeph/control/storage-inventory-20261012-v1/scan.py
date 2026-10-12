import os,subprocess,json,csv,gzip,time,re
from pathlib import Path
from collections import defaultdict
R=Path('/share/lws/projects/xdeeph');B=Path(__file__).resolve().parent
cats=['a 原始推理输出','b 输入图','c 模型与训练状态','d 缓存和运行环境','e 分析结果','f 其它']
def owner(p):
 a=Path(p).relative_to(R).parts
 n=3 if a[0]=='results' and len(a)>2 else 2
 return str(R.joinpath(*a[:n])) if len(a)>n else str(R/a[0])
def category(p):
 q=p.lower();name=os.path.basename(q)
 if '/params/' in q or '/states/' in q or '.pytree/' in q:return cats[2]
 if any(x in q for x in ['.jax_jit_cache/','/jax-cache/','/jax_cache/','/shared-training-cache/','/shared-jax-cache/','/__pycache__/','/pycache/','/runtime-deps/','/site-packages/','/deps-cuda']):return cats[3]
 if name.endswith(('.h5','.hdf5')) and any(x in name for x in ['hamiltonian','overlap','prediction']):return cats[0]
 if name.endswith(('.npz','.npy','.bin','.pkl','.pickle','.pt')) and ('/graph/' in q or 'hwithm' in q or 'hswithm' in q or '/graphs/' in q):return cats[1]
 if name.endswith(('.csv','.json','.md','.png','.pdf','.svg','.jpg','.jpeg','.html')):return cats[4]
 return cats[5]
agg=defaultdict(lambda:defaultdict(lambda:{'bytes':0,'allocated':0,'files':0,'examples':[]})); dirs=defaultdict(int);models={};metadata=[]
start=time.time();errors=[]
with gzip.open(B/'files.tsv.gz','wt') as out:
 out.write('bytes\tblocks512\tmtime\tinode\tnlink\tcategory\texperiment\tpath\n')
 for root in ['results','experiments','control','tmp','checkpoints','runs']:
  args=['find',str(R/root),'-xdev','-path',str(B),'-prune','-o','-type','f','-printf','%s\\t%b\\t%T@\\t%i\\t%n\\t%p\\0']
  proc=subprocess.Popen(args,stdout=subprocess.PIPE,stderr=subprocess.PIPE);buf=b'';n=0
  while True:
   chunk=proc.stdout.read(1024*1024)
   if not chunk:break
   buf+=chunk;records=buf.split(b'\0');buf=records.pop()
   for raw in records:
    fields=raw.decode(errors='surrogateescape').split('\t',5)
    if len(fields)!=6:continue
    bs,blocks,mt,ino,nlink,p=fields;bs=int(bs);allocated=int(blocks)*512;cat=category(p);own=owner(p);n+=1
    out.write('\t'.join([str(bs),blocks,mt,ino,nlink,cat,own,p])+'\n')
    if root in ['results','experiments','control','tmp']:
     a=agg[own][cat];a['bytes']+=bs;a['allocated']+=allocated;a['files']+=1
     if len(a['examples'])<5:a['examples'].append(p)
     par=os.path.dirname(p)
     while par.startswith(own):dirs[par]+=allocated;par=os.path.dirname(par)
    if cat==cats[2]:
     match=re.search(r'/(params|states)/',p)
     if match:
      model=p[:match.start()];models.setdefault(model,[]).append([p,bs,int(ino),int(nlink),float(mt)])
    name=os.path.basename(p)
    if bs<30*2**20 and name.endswith(('.md','.json','.csv','.py','.sh','.sbatch','.yaml','.yml','.toml','.ini','.log','.out','.err')) and not any(x in p for x in ['/site-packages/','/.git/','/__pycache__/','/pycache/']):metadata.append([p,bs,cat,own])
  err=proc.stderr.read().decode();code=proc.wait()
  if err:errors.append([root,code,err])
  print('SCANNED',root,n,'seconds',round(time.time()-start),flush=True)
(B/'categories.json').write_text(json.dumps(agg,ensure_ascii=False,indent=2));(B/'directories.json').write_text(json.dumps(dirs,ensure_ascii=False));(B/'model-files.json').write_text(json.dumps(models,ensure_ascii=False));(B/'metadata.json').write_text(json.dumps(metadata,ensure_ascii=False));(B/'scan-errors.json').write_text(json.dumps(errors,ensure_ascii=False,indent=2))
with (B/'directory-sizes.csv').open('w') as f:
 w=csv.writer(f);w.writerow(['path','allocated_bytes','GiB','files'])
 for p,cs in sorted(agg.items(),key=lambda x:-sum(c['allocated'] for c in x[1].values())):w.writerow([p,sum(c['allocated'] for c in cs.values()),round(sum(c['allocated'] for c in cs.values())/2**30,6),sum(c['files'] for c in cs.values())])
print('DONE',round(time.time()-start),flush=True)
