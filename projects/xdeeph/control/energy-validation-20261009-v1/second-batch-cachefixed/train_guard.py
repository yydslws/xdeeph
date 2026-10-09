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
config['data']['outputs_dir']=base['data']['outputs_dir'];config['system']['random_seed']=base['system']['random_seed']
config['data']['split'].pop('dataset_split_json',None)
config['process']['train']['checkpoint']=base['process']['train']['checkpoint']
assert config==base
from types import SimpleNamespace
import jax._src.lru_cache as _cache
_cache.pathlib = SimpleNamespace(Path=Path, epath_installed=False)
from deepx.XmSSfprlrWqK7XV6l.XCgjFctOaCaTS1PCb import cli
sys.argv=['deeph','train',str(dest/'config.toml')]
cli()
splits=list((dest/'outputs').glob('*/dataset_split.json'));assert len(splits)==1
assert json.loads(splits[0].read_text())==json.loads((dest/'dataset_split.json').read_text())
