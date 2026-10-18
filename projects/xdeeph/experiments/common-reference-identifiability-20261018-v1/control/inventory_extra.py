from ref_tasklib import *
p=Protect('inventory-extra-sha256')
for name in ['NiBr2-G96-long','NiBr2-G160-long','NiBr2-B16-long','NiBr2-B20-long']:
 path=R/'experiments/j-error-decomposition-20261011-v1/models'/name/'binned-statistics.npz'
 a=p.arr(path);print(name,{k:list(v.shape) for k,v in a.items()},flush=True)
p.finish()
