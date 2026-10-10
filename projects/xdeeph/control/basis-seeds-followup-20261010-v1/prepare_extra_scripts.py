import json,hashlib,tomllib
from pathlib import Path
R=Path('/share/lws/projects/xdeeph');C=R/'control/basis-seeds-followup-20261010-v1'
source=(C/'train_guard.py').read_text();needle="assert config==base"
insert="""variant=meta['variant']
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
assert config==base"""
(C/'extra_train_guard.py').write_text(source.replace(needle,insert))
reference=C/'training/CrI3-G96-long-seed43/submit.sh'
jobs=json.loads((C/'extra-training-plan.json').read_text())
for j in jobs:
 dest=Path(j['config']).parent;src=Path(j['source_config']);split=Path(j['source_split']);variant=j['name'].split('-G96-')[1].split('-seed')[0]
 meta=dict(j,variant=variant,source_config_sha256=hashlib.sha256(src.read_bytes()).hexdigest(),source_split_sha256=hashlib.sha256(split.read_bytes()).hexdigest());(dest/'preparation.json').write_text(json.dumps(meta,indent=2)+'\n')
 script=reference.read_text().replace('bsfollow-CrI3-G96-long-seed43','bs-extra-'+j['name']).replace(str(reference.parent),str(dest)).replace(str(C/'train_guard.py'),str(C/'extra_train_guard.py'));j['script']=str(dest/'submit.sh');(dest/'submit.sh').write_text(script)
(C/'extra-training-plan.json').write_text(json.dumps(jobs,indent=2)+'\n')
