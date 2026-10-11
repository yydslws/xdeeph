from pathlib import Path
import json,tomllib,sys,hashlib
R=Path('/share/lws/projects/xdeeph');B=Path(__file__).resolve().parent
sys.path.insert(0,str(R/'code'))
from evaluation.fp64_noise_validation import merge_graph
p=R/'results/summaries/se-taylor-wide-v1';models=json.loads((p/'models-plan.json').read_text());tasks=json.loads((p/'tasks.json').read_text())
plan={'bs1':[]}
for mat,run,epoch,mid in [('CrI3','capacity-scan-gaussian-n160-long',338,'CrI3-G160-long-seed42'),('CrI3','capacity-scan-gaussian-n96',74,'CrI3-G96-short-seed42'),('NiBr2','capacity-scan-gaussian-n96-long',None,'NiBr2-G96-long'),('NiBr2','capacity-scan-bessel-n20-long',None,'NiBr2-B20-long')]:
 model=R/'checkpoints'/mat/run/'model';formal=R/'results'/mat/'se-taylor-v1-fp64-x64in'/run/'job/config.toml'
 if mat=='NiBr2':formal=R/'results'/mat/'se-taylor-v1-fp64'/run/'jobs'/run/'combined/config.toml'
 cfg=tomllib.loads(formal.read_text());g=next((Path(cfg['data']['inputs_dir'])/'graph').glob('*.npz'))
 import numpy as np
 with np.load(g,allow_pickle=True) as z:
  ids=z['__info__:all_structure_id'].tolist();print(mat,run,ids[:15],flush=True)
 selected=[];seen=set()
 for i,sid in enumerate(ids):
  sid=str(sid);source=sid.split('__')[0]
  if 'zero' in sid and source not in seen:selected.append((i,{'state_id':sid,'source_id':source}));seen.add(source)
 assert len(selected)==4,(run,selected)
 dest=B/'inputs'/mat/'graph'/f'{mat}-stable-validation.infer-HwithM.memory.npz'
 if not dest.exists():merge_graph(dest,[(g,selected)])
 epoch=epoch or cfg['model']['load_model_epoch']
 if mat=='CrI3':t=next(x for x in tasks if x['model']==mid)
 else:
  nt=json.loads((R/'results/summaries/basis-seeds-followup-20261010-v1/NiBr2/tasks.json').read_text());t=next(x for x in nt if x['model']==mid)
 info=json.loads(Path(t['manifest']).read_text())
 if not Path(info['graph']).exists():
  import importlib.util
  sp=importlib.util.spec_from_file_location('ni',R/'control/basis-seeds-followup-20261010-v1/nibr2_full_inputs.py');gen=importlib.util.module_from_spec(sp);sp.loader.exec_module(gen);gen.OUT=B/'wide-inputs'
  target=gen.OUT/'inputs'/info['structure_id']/'manifest.json'
  info=json.loads(target.read_text()) if target.exists() else gen.build_graph((info['structure_id'],info['source_graph_index'],1.,Path(info['source_graph']),[]))
 plan['bs1'].append(dict(id=mid,material=mat,run=run,model=str(model),epoch=epoch,config=str(formal),graph=str(dest),source_graph=str(g),records=[x[1] for x in selected],wide=t,wide_info=info))
(B/'plan.json').write_text(json.dumps(plan,indent=2)+'\n')
