from pathlib import Path
import csv,json,hashlib,os,sys
csv.field_size_limit(sys.maxsize)
R=Path('/share/lws/projects/xdeeph');C=R/'control/cleanup';E=Path(__file__).parent;M=C/'storage-deletion-20261016.csv'
assert not (C/'storage-deletion-20261016-log.csv').exists()
info=json.loads((E/'manifest-complete.json').read_text());analysis=json.loads((E/'analysis-paths.json').read_text())
reports={}
for exp,paths in analysis.items():
 choices=[p for p in paths if Path(p).name in ['results.md','report.md']]
 reports[exp]='; '.join(choices[:3] or paths[:1])+'; 完整分析文件清单: '+str(E/'analysis-paths.json')+' (experiment='+exp+')'
h=hashlib.sha256()
with M.open('rb') as f:
 for b in iter(lambda:f.read(8*2**20),b''):h.update(b)
assert h.hexdigest()==info['manifest_sha256']
tmp=C/'storage-deletion-20261016.compacting.csv';n=total=0
with M.open() as f,tmp.open('x') as out:
 r=csv.DictReader(f);w=csv.DictWriter(out,fieldnames=r.fieldnames);w.writeheader()
 for row in r:
  row['analysis_results']=reports[row['experiment']];w.writerow(row);n+=1;total+=int(row['allocated_bytes'])
 out.flush();os.fsync(out.fileno())
assert n==info['files'] and total==info['allocated_bytes']
h=hashlib.sha256()
with tmp.open('rb') as f:
 for b in iter(lambda:f.read(8*2**20),b''):h.update(b)
record=dict(old_manifest_sha256=info['manifest_sha256'],new_manifest_sha256=h.hexdigest(),files=n,allocated_bytes=total,reason='仅压缩重复的分析结果说明，完整分析文件清单保留于analysis-paths.json；候选路径/元数据/原件不变',old_bytes=M.stat().st_size,new_bytes=tmp.stat().st_size)
os.replace(tmp,M);info['manifest_sha256']=h.hexdigest();(E/'manifest-compaction.json').write_text(json.dumps(record,ensure_ascii=False,indent=2));(E/'manifest-complete.json').write_text(json.dumps(info,ensure_ascii=False,indent=2));print(json.dumps(record,ensure_ascii=False))
