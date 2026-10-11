"""Locality geometry recovered exclusively from compact NPZ arrays."""
import ast,zipfile
from pathlib import Path
from collections import deque
import numpy as np
from evaluation.smoothness import score

def geometry(archive,target):
 # Preserve the experiment's exact MIC search and graph-hop definition.
 p=Path('/share/lws/projects/xdeeph/experiments/dtr-locality-20261010-v1/analyze.py')
 tree=ast.parse(p.read_text());fn=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='geometry')
 source=ast.get_source_segment(p.read_text(),fn)
 start=source.index(' parts=old.partitions')
 source='def restored(a,target):\n ei,ea,ek,sm,mask,pos,lat=[a[f] for f in ("edge_index","edge_attr","edge_key","shape_mask","mask","pos","lattice")]\n'+source[start:]
 env=dict(np=np,old=score,deque=deque);exec(source,env)
 return env['restored'](archive,target)
