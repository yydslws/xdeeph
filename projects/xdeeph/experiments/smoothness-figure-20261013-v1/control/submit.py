import os,sys,subprocess,json
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent));import workflow as w
C=w.C;E=w.E

def plan():
 models=w.load(C/'models.json');defs=w.load(C/'scan-definition.json');tasks=[]
 for mi,m in enumerate(models):
  d=defs[m['material']];grid=w.np.r_[w.np.linspace(d['scan_min_muB'],d['training_min_muB'],21)[:-1],w.np.linspace(d['training_min_muB'],d['training_max_muB'],81),w.np.linspace(d['training_max_muB'],d['scan_max_muB'],21)[1:]];assert len(grid)==121 and (w.np.diff(grid)>0).all()
  for kind,values in [('direction',w.np.arange(360)),('magnitude',grid)]:
   pp=[(kind,i,float(v)) for i,v in enumerate(values)]
   for start in range(0,len(pp),30):tasks.append(dict(model_index=mi,model=m['id'],points=pp[start:start+30]))
  d['magnitude_grid_muB']=grid.tolist();d['magnitude_grid_definition']='121 nonuniform points: 81 inclusive within training range; 20 each outside; endpoints 0.8 minimum and 1.2 maximum'
 w.save(C/'scan-definition.json',defs);w.save(C/'tasks.json',tasks)
 w.save(C/'analysis-definition.json',dict(direction='periodic Fourier K=4,8,12,16; default8; real and imaginary each separately',magnitude='quartic on scaled x in training range only; same fitted curve extrapolated outside; never mix ranges',summary='median and P90 over all real/imag scalar components; relative median on exactly largest varying half, discard exact zero',heatmap='sqrt(real residual RMS^2 + imaginary residual RMS^2) within one complex element only',selection='accuracy nearest Gaussian/Bessel pair independently short/long seed42; largest two distinct onsite positions pooled across four models',units=w.load(C/'energy-unit.json')))
 print('TASKS',len(tasks),'POINTS',sum(len(t['points']) for t in tasks))

def submit():
 assert w.load(C/'pilot-check.json')['passed'];assert w.load(E/'pilot/completion.json')['done'];assert w.load(E/'pilot/receipt.json')['status']=='done';assert not (C/'submission.json').exists()
 estimate=w.load(C/'space-estimate.json');print('BEFORE SUBMISSION /share upper bytes=',estimate['share_upper_bytes'],'GiB=',estimate['share_upper_bytes']/2**30,flush=True);assert estimate['share_upper_bytes']<=20*2**30
 tasks=w.load(C/'tasks.json');jobs=[];nodes=subprocess.check_output(['scontrol','show','hostnames',subprocess.check_output(['sinfo','-h','-p','gpu','-o','%N'],text=True).strip()],text=True).splitlines();all_nodes=nodes;nodes=[n for n in nodes if n in ['qdd10nb24a02g1','qdd10nb24a03g1','qdd10nb24a04g1','qdd10nb24a09g1','qdd10nb24a10g1']];assert len(nodes)==5
 result=dict(pilot=w.load(C/'pilot-submission.json')['job'],inference=[],array_throttle=None,cores=4,mem='16G',GPU_requested=False,eligible_nodes=nodes,all_cluster_nodes=all_nodes,excluded_nodes_reason={'01':'two startup failures RaisedSignal53 before script execution','05-08':'DOWN Not responding'})
 for i,node in enumerate(nodes):
  indices=list(range(i,len(tasks),len(nodes)));name=f'scan-node{i+1:02d}';p=C/(name+'.sh')
  p.write_text(f'#!/bin/bash\nset -euo pipefail\nexport PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg\n/share/lws/environments/deeph-xlafix/bin/python {C}/workflow.py run "$SLURM_ARRAY_TASK_ID"\n')
  args=['sbatch','--parsable','--partition=gpu','--nodes=1','--ntasks=1','--cpus-per-task=4','--mem=16G','--time=24:00:00','--nodelist='+node,'--job-name=smoothness-'+name,'--array='+','.join(map(str,indices)),f'--output={C}/{name}-%A_%a.out',f'--error={C}/{name}-%A_%a.err',str(p)]
  jid=subprocess.check_output(args,text=True).strip().split(';')[0];jobs.append(jid);result['inference'].append(dict(job=jid,node=node,indices=indices,tasks=len(indices),dependencies=[]));w.save(C/'submission.json',result)
 dependency=':'.join(jobs)
 collect=w.script('analyze',f'/share/lws/environments/deeph-xlafix/bin/python {C}/analyze.py',dependency=dependency);result['analysis']=dict(job=collect,dependency='afterok:'+dependency);w.save(C/'submission.json',result);print(json.dumps(result,ensure_ascii=False))
if __name__=='__main__':plan() if sys.argv[1]=='plan' else submit()
