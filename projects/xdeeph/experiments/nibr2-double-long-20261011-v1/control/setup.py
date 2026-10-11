import json,hashlib,tomllib,subprocess,shutil,copy
from pathlib import Path
R=Path('/share/lws/projects/xdeeph');E=R/'experiments/nibr2-double-long-20261011-v1';C=E/'control';old=R/'control/basis-seeds-followup-20261010-v1';prep=old/'extra-training/NiBr2-G96-double-long-seed42';ref=R/'checkpoints/NiBr2/capacity-scan-gaussian-n96-long';O=R/'results/summaries/basis-seeds-followup-20261010-v1'
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(8*2**20),b''):h.update(b)
 return h.hexdigest()
def save(p,x):p.write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n')
def command(args):
 p=subprocess.run(args,text=True,capture_output=True);return dict(command=args,returncode=p.returncode,stdout=p.stdout,stderr=p.stderr)
meta=json.loads((prep/'preparation.json').read_text());a=tomllib.loads((prep/'config.toml').read_text());b=tomllib.loads(Path(meta['source_config']).read_text());files=[R/'HANDOFF.md',Path(meta['source_config']),Path(meta['source_split']),prep/'config.toml',prep/'dataset_split.json']; files+= [p for p in (ref/'model').rglob('*') if p.is_file()];graphs=sorted((R/'code/NiBr2/graph').glob('*'));files+= [p for p in graphs if p.is_file()];assert graphs
before={str(p):sha(p) for p in files};save(C/'preservation-check.json',dict(before=before,status='start'))
assert before[meta['source_config']]==meta['source_config_sha256'];assert sha(prep/'dataset_split.json')==sha(meta['source_split'])==meta['source_split_sha256'];assert a['data']['inputs_dir']==b['data']['inputs_dir'];assert a['data']['dataloader']['batch_size']==1;assert a['model']==b['model'];assert a['process']['train']['optimizer']==b['process']['train']['optimizer'];assert a['process']['train']['scheduler']['wcd_decay_steps']==2*b['process']['train']['scheduler']['wcd_decay_steps']
x=copy.deepcopy(a);x['data']['outputs_dir']=b['data']['outputs_dir'];x['data']['split'].pop('dataset_split_json');x['process']['train']['checkpoint']=b['process']['train']['checkpoint'];x['process']['train']['scheduler']['wcd_decay_steps']=b['process']['train']['scheduler']['wcd_decay_steps'];assert x==b
D=C/'training';D.mkdir();shutil.copy2(prep/'dataset_split.json',D/'dataset_split.json');text=(prep/'config.toml').read_text().replace(str(prep),str(D));(D/'config.toml').write_text(text);shutil.copy2(prep/'preparation.json',D/'preparation.json')
# The original guard checks the same config/split and retention semantics before invoking the unchanged trainer.
script=(prep/'submit.sh').read_text().replace(str(prep),str(D)).replace('#SBATCH --nodelist=qdd10nb24a10g1','#SBATCH --nodelist=qdd10nb24a[01-04,09-10]g1').replace('/share/lws/projects/xdeeph/tmp',str(C/'training-tmp')).replace('1099511627776','8589934592').replace(str(old/'shared-training-cache/G96'),str(C/'training-jax-cache'))
# Preserve the established XLA runtime path, which is a read-only dependency.
script=script.replace(str(C/'training-tmp')+'/smoke-g128-xlafix-20261005/runtime',str(R/'tmp/smoke-g128-xlafix-20261005/runtime'))
script=script.replace('#SBATCH --output=/share/lws/slurm/%x-%j.out',f'#SBATCH --output={C}/train-%j.out').replace('#SBATCH --error=/share/lws/slurm/%x-%j.err',f'#SBATCH --error={C}/train-%j.err');(C/'train.sh').write_text(script)
pre=dict(passed=True,source=meta,exact_nonbudget_configuration_match=True,batch_size=1,decay_steps=[202000,404000],warmup_steps=4000,estimated_final_epoch=1335,checkpoint_interval=89,latest_num=10000,expected_periodic_count=15,all_periodic_retained=True,dataset_sha256={str(p):before[str(p)] for p in graphs if p.is_file()},split_sha256=sha(D/'dataset_split.json'),dataset_same_paths_and_bytes=True,environment='/share/lws/environments/deeph-xlafix',cache_limit_bytes=8*2**30);save(C/'preflight.json',pre)
save(C/'17521-before.json',dict(squeue=command(['squeue','-j','17521','-o','%.18i %.12T %.30R %.30j %.60E']),scontrol=command(['scontrol','show','job','17521']),would_submit=json.loads((old/'extra-training-plan.json').read_text()),gate_script_sha256=sha(old/'extra_resource_gate.py')))
save(C/'17521-cancel.json',command(['scancel','17521']));save(C/'17521-after.json',command(['squeue','-j','17521','-o','%.18i %.12T %.30R %.30j %.60E']))
# Conservative statistics estimate mirrors v2 per-structure gate; include all params/states and isolated training cache.
sizes=json.loads((R/'control/storage-slim-20261011/v2/measured-sizes.json').read_text());modelbytes=sum(p.stat().st_size for p in (ref/'model').rglob('*') if p.is_file());stats=16*320*sizes['NiBr2']['stats_only_bytes'];total=stats+17*modelbytes+8*2**30+2**30
estimate=dict(stats_only_bytes=stats,checkpoint_estimate_bytes=17*modelbytes,training_cache_limit_bytes=8*2**30,logs_and_margin_bytes=2**30,total_bytes=total,total_GiB=total/2**30,limit_GiB=20,node_local_peak_GiB=14,node_local_extra_reserve_GiB=2,raw_on_share=False);save(C/'space-estimate.json',estimate);print(json.dumps(estimate));assert total<=20*2**30
