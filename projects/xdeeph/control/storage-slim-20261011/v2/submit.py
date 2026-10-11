"""Generate a complete task list, estimate persistent bytes, then optionally sbatch.
Examples: submit.py wide --protocol se --material CrI3 --indices 0 1 --record NAME.json
Add --submit to execute; otherwise writes a reviewable submission record.
Archive options follow all positional arguments. Flags are copied into the record.
"""
import os,sys,json,argparse,importlib.util,shlex,subprocess
from pathlib import Path
B=Path(__file__).resolve().parent;R=Path('/share/lws/projects/xdeeph');sys.path.insert(0,str(B))
from storage_slim import storage_args,POLICY,save

def module(name):
 s=importlib.util.spec_from_file_location('entry_'+name,B/(name+'-slim.py'));m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m

def main():
 ns,rest=storage_args()
 a=argparse.ArgumentParser();a.add_argument('entry',choices=['wide','checkpoint-task','mechanism','formal-infer','basis-size-infer','capacity-infer-runtime','a3-fp64','bs1-remeasure']);a.add_argument('--protocol',choices=['se','basis','seed']);a.add_argument('--material',choices=['CrI3','NiBr2']);a.add_argument('--indices',nargs='+',type=int);a.add_argument('--config');a.add_argument('--manifest');a.add_argument('--model-id');a.add_argument('--job-names',nargs='+');a.add_argument('--record',required=True);a.add_argument('--submit',action='store_true');a.add_argument('--partition',default='gpu');a.add_argument('--node',default='qdd10nb24a10g1');p=a.parse_args(rest)
 record=(B/p.record).resolve();assert record.is_relative_to(B) and not record.exists()
 tasks=[]
 if p.entry=='wide':
  assert p.indices and p.protocol and p.material
  w=module('wide')
  for i in p.indices:
   e,*_=w.resolve(p.protocol,p.material,i);tasks.append(dict(args=[p.protocol,p.material,str(i)],model=e['model'],structures=[e['structure_id']],material=p.material))
 elif p.entry=='checkpoint-task':
  assert p.indices;c=module('checkpoint-task');plan=c.old.read(c.old.C/'plan.json')
  for i in p.indices:
   point=plan['points'][i];m=json.loads(Path(point['manifest']).read_text())
   if point['material']=='CrI3':sids=[s['structure_id'] for s in m['structures']]+plan['Cr_validation']
   else:
    import zipfile,numpy as np
    with zipfile.ZipFile(point['graph']) as z:sids=list(map(str,c.old.read_npy(z,'__info__:all_structure_id.npy')))
   tasks.append(dict(args=[str(i)],model=point['label']+'@epoch'+str(point['epoch']),structures=sorted(set(sids)),material=point['material']))
 elif p.entry=='mechanism':
  assert p.indices;m=module('mechanism');models=m.read(m.M/'models.json');sids=m.read(m.M/'first-order-inputs.json')['train']
  for i in p.indices:tasks.append(dict(args=['task',str(i)],model=models[i]['id'],structures=sids,material='NiBr2'))
 elif p.entry=='bs1-remeasure':
  assert p.manifest and p.job_names;m=json.loads(Path(p.manifest).read_text())
  for name in p.job_names:
   j=next(j for j in m['jobs'] if j['name']==name);model=next(x for x in m['models'] if x['key']==j['model_key']);tasks.append(dict(args=[p.manifest,name],model=j['model_key'],structures=sorted(set(r['source_id'] for r in m['profiles'][j['profile']]['records'])),material=model['material']))
 else:
  assert p.config and p.manifest and p.model_id;m=json.loads(Path(p.manifest).read_text());tasks=[dict(args=[p.config,p.manifest,p.model_id],model=p.model_id,structures=[s['structure_id'] for s in m['structures']],material=m.get('material',p.material))]
 pairs=[(t['model'],str(s)) for t in tasks for s in t['structures']]
 assert len(pairs)==len(set(pairs)),'Duplicate model/structure would duplicate archives'
 if POLICY['mode']!='stats-only':
  assert set(POLICY['models'])<=set(m for m,s in pairs),'Unknown selected model'
  assert set(POLICY['structures'])<=set(s for m,s in pairs),'Unknown selected structure'
  assert any(m in POLICY['models'] and s in POLICY['structures'] for m,s in pairs),'Selection does not match tasks'
 sizes=json.loads((B/'measured-sizes.json').read_text())
 estimated=0;detail=[]
 for t in tasks:
  mat=t['material'];assert mat in sizes
  # A full pilot receipt/config/log/CSV footprint, per structure, conservative for multi-structure tasks.
  base=sizes[mat]['stats_only_bytes']*len(t['structures']);archive=0
  selected=[s for s in t['structures'] if t['model'] in POLICY['models'] and str(s) in POLICY['structures']]
  if POLICY['mode']=='compact':archive=len(selected)*sizes[mat]['compact_bytes']
  elif POLICY['mode']=='audit':archive=len(selected)*sizes[mat]['raw_bytes']
  estimated+=base+archive;detail.append(dict(model=t['model'],structures=len(t['structures']),selected=selected,statistics_bytes=base,archive_bytes=archive))
 result=dict(entry=p.entry,tasks=tasks,storage_policy=POLICY.copy(),estimate_bytes=estimated,estimate_GiB=estimated/2**30,limit_bytes=20*2**30,confirmed=ns.confirm_over_20gib,detail=detail,measurement=str(B/'measured-sizes.json'))
 result['allowed']=estimated<=20*2**30 or ns.confirm_over_20gib;save(record,result)
 print(json.dumps(result,ensure_ascii=False,indent=2))
 if not result['allowed']:raise SystemExit('Refusing submission: persistent estimate exceeds 20 GiB; add --confirm-over-20gib only after review')
 if p.submit:
  shell=record.with_suffix('.sbatch');assert not shell.exists()
  shell.write_text('#!/bin/bash\nset -euo pipefail\nexport PYTHONDONTWRITEBYTECODE=1\nexec /share/lws/environments/deeph/bin/python -B '+shlex.quote(str(B/'run_submission.py'))+' '+shlex.quote(str(record))+' "${SLURM_ARRAY_TASK_ID}"\n')
  cmd=['sbatch','--parsable','--partition='+p.partition,'--nodelist='+p.node,'--cpus-per-task=4','--mem=32G','--time=04:00:00','--array=0-'+str(len(tasks)-1)+'%2','--chdir='+str(R),'--job-name=storage-stats-v2','--output='+str(B/'submission-%A-%a.log'),str(shell)]
  result['sbatch_command']=cmd;result['job_id']=subprocess.check_output(cmd,text=True).strip();save(record,result)
if __name__=='__main__':main()
