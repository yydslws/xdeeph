import os,json,hashlib,time,zipfile,io,xml.etree.ElementTree as ET
from pathlib import Path
import numpy as np
R=Path('/share/lws/projects/xdeeph'); E=Path(__file__).resolve().parents[1]
def dump(p,x):p.write_text(json.dumps(x,indent=2,ensure_ascii=False))
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()
files={R/'AGENTS.md',R/'HANDOFF.md',Path('/share/lws/AGENTS.md')}
for folder in ['zenodo-xdeeph-dataset-check-20261015-v1','supercell-residual-source-20261015-v1','bs4-model-fix-check-20261016-v1']:
 for p in (R/'experiments'/folder).rglob('*'):
  if p.is_file() and (p.suffix in ['.py','.md','.json','.sbatch','.toml']):files.add(p)
models=json.loads((R/'experiments/smoothness-hopping-bands-20261014-v1/control/models.json').read_text())[:4]
files.add(R/'experiments/smoothness-hopping-bands-20261014-v1/control/models.json')
for m in models:
 p=Path(m['source']);files.update(q for q in p.rglob('*') if q.is_file());files.add(p.parent/'dataset_split.json')
for mat,typ in [('CrI3','HwithM'),('NiBr2','HSwithM')]:files.add(Path(f'/data/home/deeph/work/xDeepH/{mat}/graph/{mat}-mag.train-{typ}.memory.npz'))
files.update((E/'paper-source-data').glob('*.xlsx'))
print('hashing',len(files),flush=True);dump(E/'control/sha256-before.json',{str(p):sha(p) for p in sorted(files)})
# Read spreadsheet without installing packages; output only dimensions, text headers, numeric counts.
ns={'m':'http://schemas.openxmlformats.org/spreadsheetml/2006/main'}
book=E/'paper-source-data/43588_2023_424_MOESM3_ESM.xlsx';inventory=[]
with zipfile.ZipFile(book) as z:
 strings=[]
 if 'xl/sharedStrings.xml' in z.namelist():
  root=ET.fromstring(z.read('xl/sharedStrings.xml'));strings=[''.join(n.itertext()) for n in root]
 wb=ET.fromstring(z.read('xl/workbook.xml'));rels=ET.fromstring(z.read('xl/_rels/workbook.xml.rels'));targets={n.attrib['Id']:n.attrib['Target'] for n in rels}
 for sheet in wb.find('m:sheets',ns):
  rel=sheet.attrib['{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id'];target=targets[rel];target=target.lstrip('/') if target.startswith('/') else 'xl/'+target
  root=ET.fromstring(z.read(target));headers=[];numeric=0;rows=0;cells=[]
  for row in root.findall('.//m:sheetData/m:row',ns):
   rows+=1
   for c in row:
    v=c.find('m:v',ns);text=v.text if v is not None else ''.join(c.itertext())
    if c.attrib.get('t')=='s':text=strings[int(text)]
    elif c.attrib.get('t') not in ['inlineStr','str']:
     numeric+=v is not None
    if c.attrib.get('t') in ['s','inlineStr','str'] and text:headers.append({'cell':c.attrib['r'],'value':text})
    if int(row.attrib['r'])<=8:cells.append({'cell':c.attrib['r'],'value':text})
  inventory.append(dict(name=sheet.attrib['name'],target=target,rows=rows,numeric_cells=numeric,headers=headers,first_rows=cells))
dump(E/'paper-source-data/inventory.json',inventory)
dump(E/'paper-source-data/download.json',dict(url='https://static-content.springer.com/esm/art%3A10.1038%2Fs43588-023-00424-3/MediaObjects/43588_2023_424_MOESM3_ESM.xlsx',bytes=book.stat().st_size,sha256=sha(book)))
print('workbook',[(x['name'],x['rows'],x['headers'][:12]) for x in inventory],flush=True)
D=Path('/share/lws/environments/openmx-3.9-overlap/openmx3.9/DFT_DATA19')
for mat,typ,sid,species in [('NiBr2','HSwithM','1',[(28,'Ni','Ni6.0H-s3p2d1','Ni_PBE19H'),(35,'Br','Br7.0-s3p2d2','Br_PBE19')]),('CrI3','HwithM','100_1',[(24,'Cr','Cr6.0-s3p2d1','Cr_PBE19'),(53,'I','I7.0-s3p2d2','I_PBE19')])]:
 graph=Path(f'/data/home/deeph/work/xDeepH/{mat}/graph/{mat}-mag.train-{typ}.memory.npz')
 with np.load(graph,allow_pickle=True) as z:
  ids=[str(a) for a in z['__info__:all_structure_id']];i=ids.index(sid)
  record={k.split(':',1)[1]:z[k] for k in z.files if k.startswith(str(i)+':')}
 p=E/'validation'/mat;p.mkdir(parents=True,exist_ok=True)
 # Small input and reference snapshot, not full source graph.
 np.savez(p/'reference.npz',**record)
 names={a:b for a,b,c,d in species};n=len(record['x']);lines=['System.Name overlap','System.CurrrentDirectory ./',f'DATA.PATH {D}','Species.Number 2','<Definition.of.Atomic.Species']
 lines += [f'{b} {c} {d}' for a,b,c,d in species];lines+=['Definition.of.Atomic.Species>',f'Atoms.Number {n}','Atoms.SpeciesAndCoordinates.Unit Ang','<Atoms.SpeciesAndCoordinates']
 val={'Ni':18,'Br':7,'Cr':14,'I':7}
 for a,(x,pos) in enumerate(zip(record['x'],record['pos']),1):
  sym=names[int(x)];q=val[sym]/2;lines.append(f'{a} {sym} '+' '.join(f'{v:.16g}' for v in pos)+f' {q} {q}')
 lines+=['Atoms.SpeciesAndCoordinates>','Atoms.UnitVectors.Unit Ang','<Atoms.UnitVectors']+[' '.join(f'{v:.16g}' for v in row) for row in record['lattice'].reshape(3,3)]+['Atoms.UnitVectors>','scf.XcType GGA-PBE','scf.SpinPolarization off','scf.energycutoff 300','scf.Kgrid 1 1 1','scf.EigenvalueSolver band','MD.Type nomd']
 (p/'overlap.dat').write_text('\n'.join(lines)+'\n')
 print(mat,'reference',i,record.keys(),flush=True)
dump(E/'control/prepare-receipt.json',dict(job_id=os.getenv('SLURM_JOB_ID'),status='prepared'))
