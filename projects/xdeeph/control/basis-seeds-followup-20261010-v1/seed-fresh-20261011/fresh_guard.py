"""Validate a seed attempt and continue without resetting optimizer or budget."""
import json
import sys
import tomllib
from pathlib import Path
from types import SimpleNamespace

C=Path("/share/lws/projects/xdeeph/control/basis-seeds-followup-20261010-v1")
sys.path.insert(0,str(C))
from resume_seeds import sha, save

dest=Path(sys.argv[1]); meta=json.loads((dest/'preparation.json').read_text())
assert sha(dest/'config.toml')==meta['config_sha256']
assert sha(meta['source_config'])==meta['source_config_sha256']
assert sha(meta['source_split'])==meta['source_split_sha256']
assert all(sha(p)==h for p,h in meta['protected_hashes'].items())
assert not list((dest/'outputs').glob('*/dataset_split.json')), 'Attempt already started'
config=tomllib.loads((dest/'config.toml').read_text())
assert config['system']['random_seed']==meta['seed']
if meta['mode']=='continued':
    continued=config['process']['train']['continued']
    assert continued['enable'] and not continued['new_optimizer'] and not continued['new_training_data']
    assert continued['previous_output_dir']==meta['resume_output']
print('SEED_ATTEMPT',meta['name'],meta['mode'],'saved_epoch',meta['resume_epoch'],flush=True)
import jax._src.lru_cache as cache
cache.pathlib=SimpleNamespace(Path=Path,epath_installed=False)
from deepx.XmSSfprlrWqK7XV6l.XCgjFctOaCaTS1PCb import cli
sys.argv=['deeph','train',str(dest/'config.toml')]
try:
    cli()
except SystemExit as exc:
    if exc.code not in (None, 0):
        raise
outputs=list((dest/'outputs').glob('*/dataset_split.json'));assert len(outputs)==1
assert json.loads(outputs[0].read_text())==json.loads(Path(meta['source_split']).read_text())
assert all(sha(p)==h for p,h in meta['protected_hashes'].items())
save(dest/'completion.json',dict(done=True,output=str(outputs[0].parent),source_data_unchanged=True,seed=meta['seed'],resume_epoch=meta['resume_epoch']))
