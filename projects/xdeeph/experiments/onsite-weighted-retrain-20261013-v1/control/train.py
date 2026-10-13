from lib import *
import tomllib,copy
base=tomllib.loads(CONFIG.read_text());cfg=tomllib.loads((E/'config.toml').read_text());norm=copy.deepcopy(cfg)
norm['data']['inputs_dir']=base['data']['inputs_dir'];norm['data']['outputs_dir']=base['data']['outputs_dir'];norm['data']['split'].pop('dataset_split_json');norm['process']['train']['checkpoint']=base['process']['train']['checkpoint'];assert norm==base
assert sha(E/'dataset_split.json')==sha(SPLIT)
assert load(E/'control/graph-validation.json')['weighted_sha256']==sha(E/'inputs/graph'/SOURCE.name)
from types import SimpleNamespace
import jax._src.lru_cache as cache
cache.pathlib=SimpleNamespace(Path=Path,epath_installed=False)
from deepx.XmSSfprlrWqK7XV6l.XCgjFctOaCaTS1PCb import cli
dry='--dry-run' in sys.argv
if not dry:assert not list((E/'outputs').glob('*/dataset_split.json')),'Training must start fresh'
sys.argv=['deeph','train',str(E/'config.toml')]+(['--dry-run'] if dry else [])
try:
    cli()
except SystemExit as exc:
    # deeph cli() raises SystemExit(0) after successful training; keep completion bookkeeping reachable.
    if exc.code not in (None, 0):
        raise
if not dry:
 splits=list((E/'outputs').glob('*/dataset_split.json'));assert len(splits)==1 and load(splits[0])==load(SPLIT)
 output=splits[0].parent;log=(output/'deepx.log').read_text();assert 'Use-Best-Epoch' in log
 save(E/'control/train-completion.json',dict(done=True,output=str(output),split_matches=True,best_criterion='weighted validation MAE'))
 variables=load(output/'model/variables.json');old=load(MODEL/'variables.json')
 save(E/'control/normalization-runtime.json',dict(graph_metadata='only magmom_mean/std normalization metadata; no H label mean/std in original or transformed graph',model_statistic_keys=[k for k in variables if any(v in k.lower() for v in ['mean','std','scale','norm'])],model_statistics={k:dict(original=old.get(k),weighted=v) for k,v in variables.items() if any(t in k.lower() for t in ['mean','std','scale','norm'])},H_normalization='No exposed H label normalization option or saved H normalization statistic; encrypted implementation prevents full internal audit. standardize_gauge=false is unchanged.',label_distribution_statistics='control/label-statistics.json'))
