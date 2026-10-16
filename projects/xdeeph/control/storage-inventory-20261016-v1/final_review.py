from pathlib import Path
import csv,gzip,json,os,hashlib
R=Path('/share/lws/projects/xdeeph');B=Path(__file__).parent.resolve();J=lambda n:json.loads((B/n).read_text())
rows=list(csv.DictReader((B/'candidates.csv').open()));fields=list(rows[0]);regen=J('regeneration-checks.json');notes=[]
for r in rows:
 for k in ['大小字节','文件数','可腾字节','可腾文件数','审计保留字节','审计保留文件数','路径占用字节','文件路径数']:r[k]=int(r[k])
 if r['类别']=='a 原始推理输出' and r['路径']==str(R/'results/CrI3/se-taylor-v1-fp64-x64in'):
  notes.append(dict(path=r['路径'],action='补保留CPU pilot结构84_4的全部21个扰动输出；其它252个正式审计输出继续保留',excluded_bytes=r['可腾字节'],excluded_files=r['可腾文件数']))
  r.update(建议='不能删',理由='252个正式模型审计文件及CPU pilot结构84_4的全部21个扰动输出均保留；当前只剩各组单一完整结构，不再有确认可腾的原始输出',可腾字节=0,可腾GiB=0,可腾文件数=0,审计保留字节=r['路径占用字节'],审计保留文件数=r['文件路径数'])
 if r['类别']=='d 缓存' and r['建议']=='可删':
  own=r['所属实验'];g=r['路径'];rr=regen.get(g,regen.get(own,{}))
  if not rr.get('ok') and 'checkpoint-learning-20261010-v1' not in g:
   notes.append(dict(path=g,action='生成脚本虽存在，但精确模型/源图链未完整对上，保守改为不确定',excluded_bytes=r['可腾字节'],excluded_files=r['可腾文件数']))
   r.update(建议='不确定',理由='缓存类型及部分生成脚本已确认，但逐缓存的checkpoint/源图链尚未完整核实；本轮不计可腾',能否重新生成='不确定：生成依赖尚未完整对上',可腾字节=0,可腾GiB=0,可腾文件数=0)
# Explicitly recheck the checkpoint-learning cache rebuild's source dependencies.
p=R/'control/checkpoint-learning-20261010-v1/plan.json';plan=J(str(p)) if False else json.loads(p.read_text());proof=[]
for model in plan['models']:
 for key in ['source','split','template','manifest','graph']:
  val=model.get(key)
  if isinstance(val,str) and val.startswith('/'):
   a=Path(val);proof.append(dict(model=model.get('label'),key=key,path=val,exists=a.exists(),nonempty=not a.is_file() or a.stat().st_size>0))
assert proof and all(x['exists'] and x['nonempty'] for x in proof)
(B/'checkpoint-learning-cache-sources.json').write_text(json.dumps(proof,ensure_ascii=False,indent=2))
idx={(r['路径'],r['类别']):r for r in rows};retained=[];excluded=[];audit_extra=[];bytes_=count=0
with gzip.open(B/'candidate-files.tsv.gz','rt') as f:
 header=f.readline()
 for l in f:
  a=l.rstrip('\n').split('\t');p,c,g,allocated,suggestion=a;r=idx[(g,c)]
  if not r['可腾字节']:
   excluded.append(dict(path=p,category=c,group=g,bytes=int(allocated)))
   if c=='a 原始推理输出':audit_extra.append([p,int(allocated),'CrI3-G96 CPU pilot','84_4'])
   continue
  retained.append(l);bytes_+=int(allocated);count+=1
with gzip.open(B/'candidate-files.tsv.gz','wt',compresslevel=1) as f:f.write(header);f.writelines(retained)
with (B/'audit-additional-pilot.csv').open('w') as f:
 w=csv.writer(f);w.writerow(['path','allocated_bytes','model','structure']);w.writerows(audit_extra)
if audit_extra:
 with (B/'audit-existing.csv').open('a') as f:csv.writer(f).writerows(audit_extra)
with (B/'candidates.csv').open('w') as f:
 w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
s=J('summary.json')
for tag in ['可删','保留一个审计样本后可删','不确定','不能删']:
 rr=[r for r in rows if r['建议']==tag];s[tag]=dict(bytes=sum(r['可腾字节'] for r in rr),files=sum(r['可腾文件数'] for r in rr),rows=len(rr),occupied_bytes=sum(r['大小字节'] for r in rr),path_bytes=sum(r['路径占用字节'] for r in rr))
cp=J('checkpoint-original-review.json');s.update(checkpoint_unique_bytes=cp['unique_allocated_bytes'],checkpoint_unique_files=cp['unique_files'])
(B/'summary.json').write_text(json.dumps(s,ensure_ascii=False,indent=2))
v=J('validation.json');expected=sum(r['可腾字节'] for r in rows);expectedn=sum(r['可腾文件数'] for r in rows);assert (bytes_,count)==(expected,expectedn)
v.update(file_plan_bytes=bytes_,file_plan_files=count,expected_free_bytes=expected,expected_free_files=expectedn,file_plan_matches=True,final_review_excluded_files=len(excluded),checkpoint_original_unverified=len(cp['unverified']))
(B/'validation.json').write_text(json.dumps(v,ensure_ascii=False,indent=2));(B/'final-review-notes.json').write_text(json.dumps(notes,ensure_ascii=False,indent=2));(B/'final-review-excluded-files.json').write_text(json.dumps(excluded,ensure_ascii=False))
print(json.dumps(s,ensure_ascii=False,indent=2),flush=True)
