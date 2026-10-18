from ref_tasklib import *
p=Protect('spectral-compatibility-sha256');rows=[]
for name,alias in [('NiBr2-G96-long','NiBr2-existing-G96-epoch661'),('NiBr2-G96-long-seed43','NiBr2-G96-long-seed43'),('NiBr2-G96-long-seed44','NiBr2-G96-long-seed44')]:
 a=p.arr(M/'models'/alias/'per-structure.npz');v=p.arr(V/'models'/name/'binned-statistics.npz');d=a['energies'][:,2]-v['window_energies'][:,2]
 row=dict(model=name,alias=alias,max_abs=float(abs(d).max()),mean=float(d.mean()),std=float(d.std()),minimum=float(d.min()),maximum=float(d.max()));rows.append(row);print(row)
print(p.js(M/'models/NiBr2-existing-G96-epoch661/completion.json'))
save(C/'spectral-compatibility.json',rows);p.finish()
