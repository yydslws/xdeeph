from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).parent));from analyze import *
OUT=Path(__file__).parent
for j in read(OUT/'scaling-submission.json'):
 p=Path(j['folder'])/'manifest.json';m=read(p)
 m['source_combined_graph_sha256']=m['combined_graph_sha256'];m['combined_graph_sha256']=file_sha256(m['combined_graph']);m['metric_version']='a2-step-scaling-fp64-v1';m['protocol_id']=m['metric_version'];m['metric']={**m['metric'],'version':m['metric_version']};save_json(p,m)
 print(j['material'],j['run_id'],m['combined_graph_sha256'],flush=True)
