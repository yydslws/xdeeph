import sys,json,runpy
from pathlib import Path
B=Path(__file__).resolve().parent
p=json.loads(Path(sys.argv[1]).read_text());assert p['allowed'];t=p['tasks'][int(sys.argv[2])];policy=p['storage_policy']
flags=['--storage-mode',policy['mode']]
if policy['models']:flags+=['--storage-models']+policy['models']+['--storage-structures']+policy['structures']
sys.argv=[str(B/(p['entry']+'-slim.py'))]+t['args']+flags
runpy.run_path(sys.argv[0],run_name='__main__')
