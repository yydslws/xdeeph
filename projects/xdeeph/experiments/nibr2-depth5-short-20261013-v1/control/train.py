import os,sys,json,tomllib,re,copy,hashlib
from pathlib import Path
from types import SimpleNamespace
E=Path('/share/lws/projects/xdeeph/experiments/nibr2-depth5-short-20261013-v1');C=E/'control';p=json.loads((C/'preflight.json').read_text())
base=tomllib.loads(Path(p['source_config']).read_text());cfg=tomllib.loads((E/'config.toml').read_text());norm=copy.deepcopy(cfg);norm['model']['advanced']['num_blocks']=3;norm['data']['inputs_dir']=base['data']['inputs_dir'];norm['data']['outputs_dir']=base['data']['outputs_dir'];norm['data']['split'].pop('dataset_split_json');norm['process']['train']['checkpoint']=base['process']['train']['checkpoint'];assert norm==base
import jax._src.lru_cache as cache
cache.pathlib=SimpleNamespace(Path=Path,epath_installed=False)
from deepx.XmSSfprlrWqK7XV6l.XCgjFctOaCaTS1PCb import cli
dry='--dry-run' in sys.argv
if not dry:assert not list((E/'outputs').glob('*/dataset_split.json'))
sys.argv=['deeph','train',str(E/'config.toml')]+(['--dry-run'] if dry else [])
try:cli()
except SystemExit as exc:
 if exc.code not in (None,0):raise
if dry:
 p['dry_run']='passed';(C/'preflight.json').write_text(json.dumps(p,indent=2,ensure_ascii=False)+'\n')
else:
 outputs=list((E/'outputs').glob('*/dataset_split.json'));assert len(outputs)==1 and json.loads(outputs[0].read_text())==json.loads((E/'dataset_split.json').read_text());out=outputs[0].parent;log=(out/'deepx.log').read_text();assert 'Use-Best-Epoch' in log
 rows=[dict(epoch=int(e),time_s=float(t),train_MAE=float(tr),validation_MAE=float(v)) for e,t,tr,v in re.findall(r'\[train\] Epoch\s+(\d+)\s*\| Time ([\d.]+) s \| Train-Loss ([\deE.+-]+) \| Val-Loss ([\deE.+-]+)',log)]
 final=rows[-1]['epoch'];assert final==144 and (out/f'model/params/latest.pytree/epoch_{final}').is_dir() and (out/f'model/states/latest.pytree/epoch_{final}').is_dir()
 actual=int(re.search(r'parameters size is `(\d+)`',log)[1]);assert actual==p['parameters_5blocks'];p['parameters_5blocks_native']=actual;p['parameter_count_method']+='; native training log verified';(C/'preflight.json').write_text(json.dumps(p,indent=2,ensure_ascii=False)+'\n')
 import csv
 with (E/'epoch-times.csv').open('w') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
 (C/'train-completion.json').write_text(json.dumps(dict(done=True,output=str(out),last_epoch=final,checkpoint_epochs=[int(q.name[6:]) for q in (out/'model/params/latest.pytree').glob('epoch_*')],best_selection='unweighted validation MAE'),indent=2)+'\n')
