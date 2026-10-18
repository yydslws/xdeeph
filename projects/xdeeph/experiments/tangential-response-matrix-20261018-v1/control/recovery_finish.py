import runpy,json,hashlib
from pathlib import Path
C=Path(__file__).resolve().parent
for p,h in json.loads((C/'recovery-code-before.json').read_text()).items():assert hashlib.sha256(Path(p).read_bytes()).hexdigest()==h
runpy.run_path(str(C/'parallel_dispatch.py'),run_name='__main__')
