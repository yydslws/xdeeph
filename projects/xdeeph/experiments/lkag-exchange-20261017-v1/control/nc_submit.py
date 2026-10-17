"""CPU submission and concrete pilot gate; never launch full before pilot passes."""
import json,subprocess,math,time
from pathlib import Path
from prepare import E,C,save
MS=json.loads((C/'models.json').read_text());SEL=json.loads((C/'selection.json').read_text())
def gate():
 assert json.loads((E/'noncollinear-method-checks.json').read_text())['passed']
 assert json.loads((E/'periodic-image-check.json').read_text())['passed']
 settings={};resources=[]
 for mi in [0,8]:
  m=MS[mi];s=SEL[m['material']]['selected'][0];root=E/'noncollinear/pilot'/m['id']/s['id'];assert json.loads((root/'completion.json').read_text())['done'];receipt=json.loads((root/'run/receipt.json').read_text());assert receipt['status']=='done' and receipt['scratch_deleted'];r=[json.loads((root/n/'result.json').read_text()) for n in ['DFT','model','oracle']];assert all(v['converged'] for v in r);settings[m['material']]=[max(v['k'] for v in r),max(v['contour'] for v in r)];resources.append(json.loads((root/'resources.json').read_text()))
 out=dict(passed=True,settings=settings,pilot_models=[MS[i]['id'] for i in [0,8]],pilot_resources=resources,resource_margin=1.5);save(E/'noncollinear/pilot-settings.json',out);return out

def launch():
 g=gate();plan=C/'nc-full-submission.json';assert not plan.exists(),'Full jobs already submitted'
 # Every full task runs three variants, including its own DFT. Use pilot actual
 # runtime/RSS x1.5, allowing a minimum for inference and a higher-grid check.
 mem=max(8000,math.ceil(max(x['peak_RSS_bytes'] for x in g['pilot_resources'])*1.5/2**20));estimates=[]
 for mi in [0,8]:
  m=MS[mi];sid=SEL[m['material']]['selected'][0]['id'];root=E/'noncollinear/pilot'/m['id']/sid;nk,nz=g['settings'][m['material']];nextk=[4,6,8,12,16,24,32][[4,6,8,12,16,24,32].index(nk)+1];estimate=180.
  for name in ['DFT','model','oracle']:
   r=json.loads((root/name/'result.json').read_text());base=(nk/r['k'])**2;fine=(nextk/r['k'])**2;estimate+=r['diagonalize_seconds']*(base+fine)+r['integrate_seconds']*(base*nz/r['contour']+base*2*nz/r['contour']+fine*2*nz/r['contour'])
  estimates.append(dict(material=m['material'],production_extrapolated_seconds=estimate,margin_seconds=estimate*1.5))
 seconds=max(1800,math.ceil(max(v['margin_seconds'] for v in estimates)));save(E/'noncollinear/full-resource-extrapolation.json',dict(memory_MiB=mem,time_seconds=seconds,cpus=8,estimates=estimates,margin=1.5));jobs=[]
 for mi,m in enumerate(MS):
  for si in range(4):
   if mi in [0,8] and si==0:continue
   name=f'lkag-nc-{mi}-{si}';cmd=['sbatch','--parsable','--job-name='+name,'--cpus-per-task=8','--mem='+str(mem)+'M','--time='+str(math.ceil(seconds/60)),'--exclude=qdd10nb24a01g1',str(C/'nc-task.sbatch'),str(mi),str(si),'full'];job=subprocess.check_output(cmd,text=True).strip().split(';')[0];jobs.append(dict(job_id=job,model=m['id'],modelindex=mi,structureindex=si,cpus=8,mem_MiB=mem,time_seconds=seconds));save(plan,dict(submitted=False,jobs=jobs));print(name,job,flush=True)
 save(plan,dict(submitted=True,jobs=jobs,pilot_settings=g['settings'],resource_margin=1.5))
if __name__=='__main__':launch()
