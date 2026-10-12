from pathlib import Path
import csv,gzip,json,re
from collections import defaultdict
R=Path('/share/lws/projects/xdeeph');B=Path(__file__).resolve().parent
rows=list(csv.DictReader((B/'candidates.csv').open()));free={(r['路径'],r['类别'][0]):r for r in rows if int(r['可腾空间_字节'])>0};audit=json.loads((B/'audit-samples.json').read_text());kept={p for r in audit for p in r['paths']};counts=defaultdict(int);sizes=defaultdict(int);protected_violations=[];bs=str(R/'experiments/bs1-test-remeasure-20261010/run-20261011');wide=str(R/'results/CrI3/dtr-seed-variance-20261010-v1/wide-pilot')
with gzip.open(B/'files.tsv.gz','rt') as f,gzip.open(B/'candidate-files.tsv.gz','wt') as out:
 next(f);out.write('path\tcategory\texperiment_or_model\tallocated_bytes\tlogical_bytes\trecommendation\n')
 for line in f:
  size,blocks,mtime,ino,nlink,cat,own,p=line.rstrip('\n').split('\t',7);c=cat[0];name=Path(p).name;low=p.lower()
  if own not in {x[0] for x in free} and c!='c' and not p.startswith(bs+'/'):continue
  for root in [bs,wide]:
   if p.startswith(root+'/'):own=root
  if c=='f' and name.endswith(('.npy','.npz')):c='a' if any(x in name for x in ['raw-batch','raw-predict','prewrite','output-']) else 'e'
  if c=='f' and any(x in low for x in ['/pip-cache/','/runtime/','/venv/','/env/']):c='d'
  if c=='c':
   m=re.search(r'/(params|states)/',p);own=p[:m.start()] if m else str(Path(p).parent)
  k=(own,c);r=free.get(k)
  if not r:continue
  if p in kept or (c=='c' and int(nlink)>1):continue
  if name.endswith(('.csv','.md','.json','.toml','.yaml','.yml','.log','.out','.err')) and c!='c':protected_violations.append(p)
  n=int(blocks)*512;sizes[k]+=n;counts[k]+=1
  out.write('\t'.join([p,c,own,str(n),size,r['建议']])+'\n')
mismatch=[dict(path=k[0],category=k[1],expected=int(r['可腾空间_字节']),actual=sizes[k]) for k,r in free.items() if int(r['可腾空间_字节'])!=sizes[k]]
v=dict(candidate_file_count=sum(counts.values()),candidate_allocated_bytes=sum(sizes.values()),row_mismatches=mismatch,protected_file_violations=protected_violations,full_file_plan_matches=not mismatch and not protected_violations)
(B/'file-plan-validation.json').write_text(json.dumps(v,ensure_ascii=False,indent=2));print(v,flush=True);assert v['full_file_plan_matches']
