import zipfile,xml.etree.ElementTree as ET,json,hashlib,socket
from pathlib import Path
import numpy as np
E=Path(__file__).resolve().parents[1];C=E/'control';P=E/'paper-source-data/43588_2023_424_MOESM3_ESM.xlsx';ns={'m':'http://schemas.openxmlformats.org/spreadsheetml/2006/main'}
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
receipt=dict(url='https://static-content.springer.com/esm/art%3A10.1038%2Fs43588-023-00424-3/MediaObjects/43588_2023_424_MOESM3_ESM.xlsx',bytes=P.stat().st_size,sha256=sha(P),download_node=socket.gethostname(),download_on_login_node=True)
(C/'download.json').write_text(json.dumps(receipt,indent=2))
before=json.loads((C/'sha256-before.json').read_text());before[str(P)]=receipt['sha256'];(C/'sha256-before.json').write_text(json.dumps(before,indent=2))
with zipfile.ZipFile(P) as z:
 ss=[''.join(n.itertext()) for n in ET.fromstring(z.read('xl/sharedStrings.xml'))]
 rels={n.attrib['Id']:n.attrib['Target'] for n in ET.fromstring(z.read('xl/_rels/workbook.xml.rels'))}
 info=[]
 for sheet in ET.fromstring(z.read('xl/workbook.xml')).find('m:sheets',ns):
  name=sheet.attrib['name'];rid=sheet.attrib['{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id'];target=rels[rid];path=target.lstrip('/') if target.startswith('/') else 'xl/'+target
  headers=[];values=[];bands=[]
  for event,row in ET.iterparse(z.open(path),events=['end']):
   if row.tag!='{'+ns['m']+'}row':continue
   cells=[]
   for c in row:
    v=c.find('m:v',ns);v=v.text if v is not None else ''
    cells.append(ss[int(v)] if c.attrib.get('t')=='s' else v)
   if row.attrib['r']=='1':headers=cells
   elif cells and cells[0]:bands.append(int(float(cells[0])));values.append([float(v) for v in cells[1:]])
   row.clear()
  a=np.array(values);entry=dict(sheet=name,bands=len(a),kpoints=a.shape[1],high_symmetry_headers={str(i):v for i,v in enumerate(headers) if '(' in v});info.append(entry)
  if '1b' in name:
   assert np.array_equal(bands,np.arange(1,len(a)+1));a=a.T;vbm=a[:,1215].max();cbm=a[:,1216].min();mid=(vbm+cbm)/2
   entry.update(vbm_source_eV=float(vbm),cbm_source_eV=float(cbm),midgap_source_eV=float(mid),gap_eV=float(cbm-vbm),sorted_at_each_k=bool(np.all(np.diff(a,axis=1)>=-1e-10)))
   np.savez_compressed(E/'paper-source-data'/('fig1b-'+('DFT' if '(DFT)' in name else 'xDeepH')+'.npz'),energy=a,bands=bands,headers=np.array(headers[1:]),midgap=mid)
(C/'paper-inventory.json').write_text(json.dumps(info,indent=2,ensure_ascii=False));print(json.dumps(info,ensure_ascii=False,indent=2))
