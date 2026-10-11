"""Check the original split and all allowed configuration differences before train."""
import json,sys,tomllib
from pathlib import Path
sys.path.insert(0,'/share/lws/projects/xdeeph/code')
from common.paths import file_sha256
dest=Path(sys.argv[1]);meta=json.loads((dest/'preparation.json').read_text())
assert file_sha256(meta['source_config'])==meta['source_config_sha256']
assert file_sha256(meta['source_split'])==meta['source_split_sha256']
assert file_sha256(dest/'dataset_split.json')==meta['source_split_sha256']
assert not list((dest/'outputs').glob('*/dataset_split.json')), 'Training output must be fresh'
config=tomllib.loads((dest/'config.toml').read_text());base=tomllib.loads(Path(meta['source_config']).read_text())
config['data']['outputs_dir']=base['data']['outputs_dir']
assert Path(config['data']['inputs_dir']).joinpath('graph').resolve()==Path(base['data']['inputs_dir']).joinpath('graph').resolve()
config['data']['inputs_dir']=base['data']['inputs_dir'];config['system']['random_seed']=base['system']['random_seed']
config['data']['split'].pop('dataset_split_json',None)
config['process']['train']['checkpoint']=base['process']['train']['checkpoint']
variant=meta['variant']
if variant=='double-long':
    assert config['process']['train']['scheduler']['wcd_decay_steps']==404000
    config['process']['train']['scheduler']['wcd_decay_steps']=base['process']['train']['scheduler']['wcd_decay_steps']
elif variant=='dropout005':
    assert config['process']['train']['drop']['dropout_rate']==0.05
    config['process']['train']['drop']['dropout_rate']=base['process']['train']['drop']['dropout_rate']
elif variant=='weightdecay3x':
    for key in ['muon_weight','muon_adamw_weight']:
        assert config['process']['train']['optimizer'][key]==3*base['process']['train']['optimizer'][key]
        config['process']['train']['optimizer'][key]=base['process']['train']['optimizer'][key]
else:raise ValueError(variant)
assert config==base
from types import SimpleNamespace
import jax._src.lru_cache as _cache
_cache.pathlib = SimpleNamespace(Path=Path, epath_installed=False)
from deepx.XmSSfprlrWqK7XV6l.XCgjFctOaCaTS1PCb import cli
sys.argv=['deeph','train',str(dest/'config.toml')]
cli()
splits=list((dest/'outputs').glob('*/dataset_split.json'));assert len(splits)==1
assert json.loads(splits[0].read_text())==json.loads((dest/'dataset_split.json').read_text())
