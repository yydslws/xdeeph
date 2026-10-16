import json,zipfile,xml.etree.ElementTree as ET,csv,os
from pathlib import Path
import numpy as np
E=Path(__file__).resolve().parents[1];ns={'m':'http://schemas.openxmlformats.org/spreadsheetml/2006/main'}
inv=json.loads((E/'paper-source-data/inventory.json').read_text());bands={};rows=[]
with zipfile.ZipFile(E/'paper-source-data/43588_2023_424_MOESM3_ESM.xlsx') as z:
 for sheet in inv:
  if '1d' not in sheet['name']:continue
  root=ET.fromstring(z.read(sheet['target']));data=[]
  for row in root.findall('.//m:sheetData/m:row',ns)[1:]:
   vals={}
   for c in row:
    if c.attrib.get('t') in ['s','str','inlineStr']:continue
    v=c.find('m:v',ns)
    if v is None:continue
    col=''.join(s for s in c.attrib['r'] if s.isalpha());idx=0
    for a in col:idx=idx*26+ord(a)-64
    vals[idx-1]=float(v.text)
   data.append(vals)
  a=np.array([[r.get(c,np.nan) for c in range(1,61)] for r in data]);assert a.shape==(9088,60) and np.isfinite(a).all()
  # Source energies appear around zero; infer common zero gap and explicitly report occupation.
  cnt=np.sum(a<0,axis=0);assert len(set(cnt))==1,(sheet['name'],cnt)
  occ=int(cnt[0]);vbm=float(a[occ-1].max());cbm=float(a[occ].min());mid=(vbm+cbm)/2
  name=('radial' if 'left;' in sheet['name'] else 'fm')+('-DFT' if '(left; DFT)' in sheet['name'] or '(right; DFT)' in sheet['name'] else '-xDeepH')
  bands[name]=dict(raw=a,aligned=a-mid,occ=occ)
  rows.append(dict(sheet=sheet['name'],key=name,occupied_bands_below_source_zero=occ,vbm_source_eV=vbm,cbm_source_eV=cbm,gap_eV=cbm-vbm,midgap_source_eV=mid,kpoints=60))
np.savez_compressed(E/'paper-source-data/edfig1d.npz',**{k:v['raw'] for k,v in bands.items()},k=np.linspace(0,.5,60))
metrics=[]
for mag in ['radial','fm']:
 ref=bands[mag+'-DFT'];pred=bands[mag+'-xDeepH'];assert ref['occ']==pred['occ']
 for align in ['raw','aligned']:
  a=ref[align];b=pred[align];mask=((a>=.35)&(a<=.85))|((a>=-.9)&(a<=-.35));diff=np.abs(a-b)[mask]*1000
  metrics.append(dict(model='paper-xDeepH',magnetic_structure=mag,energy_alignment=align,count=int(mask.sum()),MAE_meV=float(diff.mean()),max_error_meV=float(diff.max()),pairing='valence/conduction rank at every k; DFT window mask'))
(E/'paper-source-data/band-summary.json').write_text(json.dumps(rows,indent=2))
with (E/'paper-comparison.csv').open('w') as f:
 w=csv.DictWriter(f,fieldnames=metrics[0]);w.writeheader();w.writerows(metrics)
print(json.dumps(rows,indent=2));print(json.dumps(metrics,indent=2))
