"""Restore the cancelled seed panel into separate, persistent attempt directories."""
import concurrent.futures
import datetime
import hashlib
import json
import subprocess
import sys
import tomllib
from pathlib import Path

C = Path(__file__).resolve().parent
R = C.parent.parent
A = C / 'seed-resumption-20261010'
PY = '/share/lws/environments/deeph-xlafix/bin/python'

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def save(path, value):
    path.write_text(json.dumps(value, indent=2) + '\n')

def validate(entry):
    dest = Path(entry['directory'])
    result = subprocess.run([PY, '-m', 'deepx', 'train', '--dry-run', str(dest/'config.toml')], capture_output=True, text=True)
    # Use the installed CLI entry point (the package need not expose __main__).
    if result.returncode:
        result = subprocess.run(['/share/lws/environments/deeph-xlafix/bin/deeph', 'train', '--dry-run', str(dest/'config.toml')], capture_output=True, text=True)
    (dest/'preflight.log').write_text(result.stdout + result.stderr)
    assert result.returncode == 0, result.stderr
    result = subprocess.run(['sbatch', '--test-only', str(dest/'submit.sh')], capture_output=True, text=True)
    (dest/'sbatch-test.log').write_text(result.stdout + result.stderr)
    assert result.returncode == 0, result.stderr
    return entry['name']

def prepare():
    A.mkdir(exist_ok=False)
    plan = json.loads((C/'training-plan.json').read_text())
    entries = []
    for item in plan:
        old = Path(item['config']).parent
        dest = A/item['name']; dest.mkdir()
        assert sha(item['source_config']) == item['source_config_sha256']
        assert sha(old/'dataset_split.json') == item['source_split_sha256']
        outputs = list((old/'outputs').glob('*/model'))
        assert len(outputs) <= 1
        text = (old/'config.toml').read_text().replace(str(old/'outputs'), str(dest/'outputs'))
        entry = dict(item, directory=str(dest), old_directory=str(old), protected_hashes={str(old/'config.toml'):sha(old/'config.toml'), str(old/'dataset_split.json'):sha(old/'dataset_split.json')})
        if outputs:
            model = outputs[0]
            choices = []
            for kind in ('best', 'latest'):
                for p in (model/f'params/{kind}.pytree').glob('epoch_*'):
                    state = model/f'states/{kind}.pytree'/p.name
                    if all((x/'_CHECKPOINT_METADATA').is_file() and (x/'default/_METADATA').is_file() for x in (p,state)):
                        choices.append((int(p.name.split('_')[1]),kind,p,state))
            epoch, kind, params, states = max(choices, key=lambda x:x[0])
            # Continued mode restores optimizer/scheduler state to a new output tree.
            text += f'\n[process.train.continued]\nenable = true\nnew_training_data = false\nnew_optimizer = false\nprevious_output_dir = "{model.parent}"\nload_model_type = "{kind}"\nload_model_epoch = {epoch}\n'
            entry.update(mode='continued', resume_epoch=epoch, resume_kind=kind, resume_output=str(model.parent))
            for path in [model/'train.toml',model/'variables.json',model.parent/'dataset_split.json',*params.rglob('*'),*states.rglob('*')]:
                if path.is_file(): entry['protected_hashes'][str(path)] = sha(path)
        else:
            entry.update(mode='fresh',resume_epoch=0)
        config=tomllib.loads(text); base=tomllib.loads(Path(item['source_config']).read_text())
        normalized=json.loads(json.dumps(config))
        normalized['data']['outputs_dir']=base['data']['outputs_dir']
        normalized['data']['split'].pop('dataset_split_json',None)
        normalized['system']['random_seed']=base['system']['random_seed']
        normalized['process']['train']['checkpoint']=base['process']['train']['checkpoint']
        normalized['process']['train'].pop('continued',None)
        assert normalized==base, item['name']
        (dest/'config.toml').write_text(text)
        entry['config']=str(dest/'config.toml'); entry['config_sha256']=sha(dest/'config.toml')
        script=(old/'submit.sh').read_text().replace('bsfollow-'+item['name'],'bsresume-'+item['name'])
        script=script.replace(str(old),str(dest)).replace(str(C/'train_guard.py'),str(C/'resume_seed_guard.py'))
        (dest/'submit.sh').write_text(script)
        entry['script']=str(dest/'submit.sh')
        save(dest/'preparation.json',entry); entries.append(entry)
    save(A/'plan.json',entries)
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        for name in pool.map(validate,entries): print('CHECKED',name,flush=True)
    save(A/'preflight.json',dict(done=True,jobs=len(entries),protected_sources_unchanged=all(sha(p)==h for e in entries for p,h in e['protected_hashes'].items())))

def submit():
    assert json.loads((A/'preflight.json').read_text())['done']
    receipt=A/'submission.json'
    submitted=json.loads(receipt.read_text()) if receipt.exists() else []
    for entry in json.loads((A/'plan.json').read_text()):
        if any(j['name']==entry['name'] for j in submitted): continue
        jid=subprocess.run(['sbatch','--parsable',entry['script']],capture_output=True,text=True,check=True).stdout.strip()
        submitted.append(dict(entry,job_id=jid,submitted_at=datetime.datetime.now(datetime.timezone.utc).isoformat()))
        save(receipt,submitted); print(entry['name'],jid,flush=True)

if __name__=='__main__':
    {'prepare':prepare,'submit':submit}[sys.argv[1]]()
