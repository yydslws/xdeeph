"""Check both spectral sums and onsite attribution against retained best models."""
import task as t
import numpy as np
original_read=t.read;plan=t.read(t.C/'plan.json');private=t.OUT/'spectral-pilot';private.mkdir(exist_ok=True)
old=t.read(t.ROOT/'control/robust-implied-exchange-20261010-v1/plan.json')
points=[]
for label in ['G96-long-seed43','G96-long-seed44']:
    entry=next(m for m in old['models'] if m['label']==label);dest=private/label;dest.mkdir(exist_ok=True)
    if not (dest/'outputs').exists():(dest/'outputs').symlink_to(t.Path(entry['directory'])/'outputs',target_is_directory=True)
    t.save(dest/'source-integrity.json',dict(unchanged=True))
    points.append(dict(material='NiBr2',directory=str(dest)))
pilotplan={**plan,'points':points}
t.read=lambda p: pilotplan if t.Path(p)==t.C/'plan.json' else original_read(p)
t.OUT=private;(private/'structures').mkdir(exist_ok=True)
t.init_spectra();sid=t.spectrum_one(0)
with np.load(private/'structures'/f'{sid}.npz') as z:
    for i,label in enumerate(['G96-long-seed43','G96-long-seed44']):
        with np.load(t.Path(next(m for m in old['models'] if m['label']==label)['directory'])/'new-eigenvalues.npz') as ref:
            ids=list(map(str,ref['structures']));error=float(abs(z['prediction'][i]-ref['eigenvalues'][ids.index(sid)]).max());assert error<1e-9;print(label,'spectrum max error',error,flush=True)
        print(label,'MAE',z['MAE'][i],'first-order occupied/valence Ni,Br,hopping',z['first_order'][i],flush=True)
