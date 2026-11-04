"""Monitor a native subprocess without patching packages or trainer methods."""
from pathlib import Path
import sys,subprocess,time,re,json,os,signal
C=Path(__file__).resolve().parent;d=Path(sys.argv[1]);cfg=d/'config-cached.toml';before=set((d/'outputs-cached').glob('*')) if (d/'outputs-cached').exists() else set()
p=subprocess.Popen(['/share/lws/environments/deeph-xlafix/bin/deeph','train',str(cfg)],start_new_session=True)
gate=None
while p.poll() is None:
 for folder in ((d/'outputs-cached').glob('*') if (d/'outputs-cached').exists() else []):
  if folder in before:continue
  log=folder/'deepx.log'
  if not log.exists():continue
  s=log.read_text();matches=re.findall(r'\[train\] Epoch (\d+) .*?Val-Loss ([\deE.+-]+)',s)
  if matches and gate is None:
   epoch,val=matches[0];v=float(val);ok=2.916450e-6<=v<=2.916450e-4
   gate=dict(passed=ok,first_logged_epoch=int(epoch),first_val_loss=v,source_val_loss=2.916450e-5,source_random_epoch1_val_loss=.2047593,loaded_1246='loading the `latest` model' in s,new_optimizer='applying new optimizer' in s,output=str(folder),job_id=os.environ['SLURM_JOB_ID'])
   gate['passed']=ok and gate['loaded_1246'] and gate['new_optimizer'];(d/'loading-gate.json').write_text(json.dumps(gate,indent=2)+'\n')
   if not gate['passed']:
    os.killpg(p.pid,signal.SIGTERM);p.wait(timeout=30);raise SystemExit('Loading gate failed, native training stopped')
 time.sleep(5)
rc=p.wait();(d/'exit.json').write_text(json.dumps(dict(returncode=rc,loading_gate=gate),indent=2)+'\n');raise SystemExit(rc if rc else (0 if gate and gate['passed'] else 3))
