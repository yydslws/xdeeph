import numpy as np
from noncollinear import Response as BaseResponse
from lkag import pairs

def shell_pairs(rec,counts):
 if 24 not in rec['x']:return pairs(rec,counts)
 ids=np.flatnonzero(rec['x']==24);lat=np.asarray(rec['lattice']).reshape(3,3);pos=rec['pos'];out=[]
 for i in ids:
  for j in ids:
   for a in range(-2,3):
    for b in range(-2,3):
     rr=np.array([a,b,0]);d=float(np.linalg.norm(pos[j]+rr@lat-pos[i]))
     for shell,(lo,hi) in enumerate([(3,5.5),(5.5,7.55),(7.55,9)],1):
      if lo<d<hi:out.append(dict(i=int(i),j=int(j),R=rr.tolist(),distance=d,shell=shell))
 assert [sum(r['shell']==s for r in out) for s in [1,2,3]]==[24,48,24]
 return out
class Response(BaseResponse):
 def __init__(self,rec,counts,S,H,nelec,nk,bonds=None):super().__init__(rec,counts,S,H,nelec,nk,shell_pairs(rec,counts) if bonds is None else bonds)
