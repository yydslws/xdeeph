import sys,json
from pathlib import Path
C=Path(__file__).resolve().parent
v=json.loads((C/'reduced-scope.json').read_text())
sys.exit(0 if list(map(int,sys.argv[1:3])) in v['included'] else 3)
