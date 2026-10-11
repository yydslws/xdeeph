"""Use du hardlink-aware blocks for directory totals; find for file count and type."""
import json,csv,subprocess
from pathlib import Path
B=Path(__file__).resolve().parent;R=B.parents[1];agg=json.loads((B/'inventory-all-v2.json').read_text());du={}
for name in ['du-large-directories.txt','du-other-project.txt','du-cache.txt']:
 p=B/name
 if not p.exists():continue
 for l in p.read_text().splitlines():
  b,s=l.split('\t');p=Path(s);p=p if p.is_absolute() else R/p;du[str(p)]=int(b)
# ancestors filtered out so top30 describes experiment/job directories, not totals.
rootnames={'runs','checkpoints','results','control','tmp','code','datasets','experiments'}
rows=[]
for p,size in sorted(du.items(),key=lambda x:-x[1]):
 pp=Path(p);rel=str(pp.relative_to(R)) if pp.is_relative_to(R) else p;parts=Path(rel).parts
 if len(parts)==1 and parts[0] in rootnames or rel in ['results/CrI3','results/NiBr2','results/summaries','/share/lws/cache']:continue
 a=agg.get(p)
 if not a:continue
 # Keep at most depth 3 experimental units; avoid nested duplicates in top30.
 if any(pp.is_relative_to(Path(r['path'])) for r in rows):continue
 active='活动/排队任务依赖；保留' if any(s in rel for s in ['basis-seeds-followup','reference-bootstrap','energy-validation','robust-implied-exchange','energy-population','heisenberg-reference','dft-label-audit','smoke-g128-xlafix']) else '未发现直接活动引用；不构成删除许可'
 rows.append(dict(path=p,size_bytes=size,size_GiB=round(size/2**30,3),file_count=a['files'],experiment=rel,type=max(a['categories'],key=a['categories'].get),active_job=active,recent48h_bytes=a['recent_bytes'],size_note='du; hardlinks charged once in traversal order; timestamp sum not net growth'))
 if len(rows)==30:break
with (B/'inventory-top30.csv').open('w') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
(B/'inventory-du-totals.json').write_text(json.dumps({p:s for p,s in du.items() if p in [str(R/n) for n in rootnames]},indent=2))
print('TOP30_READY',len(rows))
