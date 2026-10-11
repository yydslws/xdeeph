from pathlib import Path
import importlib.metadata as md,json,sys
B=Path(__file__).resolve().parent
p={d.metadata['Name']:{'version':d.version,'source':d.read_text('direct_url.json'),'requires':d.requires} for d in md.distributions()}
(B/f'packages-{sys.argv[1]}.json').write_text(json.dumps(p,indent=2)+'\n')
