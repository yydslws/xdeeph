from pathlib import Path
R=Path('/share/lws/projects/xdeeph');E=R/'experiments/nibr2-depth5-short-20261013-v1';C=E/'control';old=R/'experiments/onsite-weighted-retrain-20261013-v1/control'
text=(old/'lib.py').read_text().replace("E=R/'experiments/onsite-weighted-retrain-20261013-v1'","E=R/'experiments/nibr2-depth5-short-20261013-v1'").replace("CONFIG=R/'runs/NiBr2/runs-v3/capacity-scan-gaussian-n96-long/config.toml'","CONFIG=R/'runs/NiBr2/runs-v3/capacity-scan-gaussian-n96/config.toml'").replace("MODEL=R/'checkpoints/NiBr2/capacity-scan-gaussian-n96-long/model'","MODEL=R/'tmp/runtime-models/NiBr2/capacity-scan-gaussian-n96-model'")
text=text[:text.index('def hashes(')]+'''def finish_hashes():
 v=load(E/'preservation-check.json')
 for q,d in v['files'].items():
  d['end_sha256']=sha(q);d['unchanged']=d['start_sha256']==d['end_sha256']
 v.update(phase='end',all_unchanged=all(d['unchanged'] for d in v['files'].values()));save(E/'preservation-check.json',v);assert v['all_unchanged']
'''
(C/'lib.py').write_text(text)
text=(old/'evaluate.py').read_text();text=text[:text.index('def run(')]
# Same byte reservation protocol as the active weighted experiment, without touching any job/file owned by it.
text=text.replace('import tomllib,h5py,time,fcntl,socket,signal,threading,shutil,math','import tomllib,h5py,time,fcntl,socket,signal,threading,shutil,math,re')
text=text.replace("if not p.is_symlink():total+=q.stat().st_size","if not q.is_symlink():total+=q.stat().st_size")
# Fix ZIP concurrency for the shared source reader too.
text=text.replace("G['inferz']=zipfile.ZipFile(graph)\ndef fit", "G['inferz']=zipfile.ZipFile(graph);G['z']=zipfile.ZipFile(G['inp']['source'])\ndef fit")
(C/'eval_base.py').write_text(text)
text=(R/'experiments/ni3d-onsite-shift-20261012-v1/control/onsite_lib.py').read_text();a=text.index('def contribution(');b=text.index('\ndef finish_hashes',a)
(C/'contribution.py').write_text('import numpy as np\nfrom regression import regress,DELTA\n'+text[a:b]+'\n')
