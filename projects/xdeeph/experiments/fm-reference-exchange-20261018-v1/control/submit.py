import json,subprocess,sys,math
from pathlib import Path
E=Path(__file__).resolve().parents[1];C=E/'control';MS=json.loads((C/'models.json').read_text());SEL=json.loads((C/'selection.json').read_text())
def load(p):return json.loads(p.read_text())
def save(p,v):p.write_text(json.dumps(v,indent=2)+'\n')
def submit(mi,si,phase):
 name=f'fm-{phase}-{mi}-{si}'
 cmd=['sbatch','--parsable','--job-name='+name,'--cpus-per-task=8','--mem=8G','--time=90','--exclude=qdd10nb24a01g1','--output='+str(E/'logs/%j.out'),'--error='+str(E/'logs/%j.err'),str(C/'task.sbatch'),str(mi),str(si),phase]
 jid=subprocess.check_output(cmd,text=True).strip().split(';')[0];return dict(job_id=jid,mi=mi,si=si,phase=phase)
def main(phase):
 plan=C/(phase+'-submission.json');assert not plan.exists()
 if phase=='pilot':
  assert load(E/'tasks/reproduce'/MS[0]['id']/'129/reproduction.json')['passed'];items=[(0,0),(8,0)]
 elif phase=='full':
  settings={};resources=[]
  for mi in [0,8]:
   m=MS[mi];sid=SEL[m['material']]['selected'][0]['id'];root=E/'tasks/pilot'/m['id']/sid;assert load(root/'completion.json')['done'];rr=[load(root/'A'/name/'result.json') for name in ['DFT','model']];assert all(r['converged'] for r in rr);settings[m['material']]=[max(r['k'] for r in rr),max(r['contour'] for r in rr)];resources.append(load(root/'resources.json'))
  assert max(r['peak_RSS_bytes'] for r in resources)*1.5<8*2**30, 'pilot RSS requires increased production memory'
  save(E/'pilot-settings.json',dict(passed=True,settings=settings,resources=resources,production_cpus=8,production_mem_GiB=8,production_time_minutes=90,resource_margin=1.5));items=[(mi,si) for mi in range(10) for si in range(4)]
 else:raise ValueError(phase)
 jobs=[]
 for mi,si in items:
  jobs.append(submit(mi,si,phase));save(plan,dict(submitted=False,jobs=jobs))
 save(plan,dict(submitted=True,jobs=jobs));print(json.dumps(jobs))
if __name__=='__main__':main(sys.argv[1])
