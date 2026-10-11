import json
from pathlib import Path
B=Path(__file__).resolve().parent
r={};errors=(B/'space/share-du-errors.txt').read_text()
for line in (B/'space/share-du.txt').read_text().splitlines():
 parts=line.split('\t',1)
 if len(parts)==2:r[parts[1]]=int(parts[0])
result={'directories_bytes':r,'permission_errors':errors,'snapshot_not_historical_delta':True}
if '/share' in r:
 df=(B/'space/df-end-bytes.txt').read_text().splitlines()[1].split();used=int(df[2]);result.update(df_used_bytes=used,du_total_bytes=r['/share'],df_minus_du_bytes=used-r['/share'],df_minus_du_GiB=(used-r['/share'])/2**30,outside_lws_bytes=r['/share']-r.get('/share/lws',0))
for name in ['open-deleted.json','open-deleted-pilot-node.json']:
 result[name]=json.loads((B/'space'/name).read_text())
result['trash_retention']=json.loads((B/'space/trash-retention.json').read_text())
result['historical_123_GiB_definitively_attributed']=0
(B/'space/summary.json').write_text(json.dumps(result,indent=2,ensure_ascii=False)+'\n')
print(json.dumps({k:v for k,v in result.items() if k not in ['directories_bytes','trash_retention']},indent=2,ensure_ascii=False))
