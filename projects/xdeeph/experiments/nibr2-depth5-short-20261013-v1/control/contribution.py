import numpy as np
from regression import regress,DELTA
def contribution(x,total,bins):
 b,a,info=regress(x,total[...,None],huber=True)
 if x.ndim==2:
  res=total-x@b[0,:,0]-a[0,0];w=np.minimum(1,DELTA*info['scale'][0][0]/np.maximum(abs(res),1e-30));d=np.column_stack([np.ones(len(x)),x]);co=np.linalg.lstsq(d*np.sqrt(w)[:,None],bins*np.sqrt(w)[:,None],rcond=None)[0];return -b[0,0,0]/27,-co[1]/27
 res=total-np.einsum('bni,bi->bn',x,b[:,:,0])-a[:,0,None];w=np.minimum(1,DELTA*np.array(info['scale'])[:,0,None]/np.maximum(abs(res),1e-30));d=np.concatenate([np.ones((*x.shape[:2],1)),x],axis=-1);lhs=np.einsum('bni,bn,bnj->bij',d,w,d);rhs=np.einsum('bni,bn,bnt->bit',d,w,bins);return -b[:,0,0]/27,-np.linalg.solve(lhs,rhs)[:,1]/27

