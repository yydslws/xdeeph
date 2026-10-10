from pathlib import Path
import tomllib,tomli_w
OUT=Path(__file__).resolve().parent
for p in (OUT/'T6').glob('*/config.toml'):
    cfg=tomllib.loads(p.read_text());cfg['data']['graph']['disk_shards_indices']=[]
    cfg['data']['graph']['common_orbital_types']=''
    cfg['model']['advanced']['bs3b_orbital_types']=''
    p.write_text(tomli_w.dumps(cfg))
