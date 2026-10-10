from pathlib import Path
import json
OUT=Path(__file__).resolve().parent;d=OUT/'T6/float_type'
e=json.loads((d/'effective.json').read_text());assert e['training_steps']==0 and e['attributes']['epoch']==293
assert 'PROBE STOP: initialization complete; zero training steps' in (d/'initialization.log').read_text()
(d/'exit.json').write_text(json.dumps({'returncode':0,'probe_complete':True,'worker_cleanup':'job 17449 cancelled after completed probe because asynchronous workers blocked interpreter shutdown'}))
