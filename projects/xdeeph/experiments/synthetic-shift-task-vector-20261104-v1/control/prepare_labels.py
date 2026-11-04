"""New graph only; untouched members copied byte-for-byte, target label arithmetic in fp64."""
from common_local import *
import io,zipfile,numpy as np,shutil,tomllib

def arr(z,k):return np.load(io.BytesIO(z.read(k+'.npy')),allow_pickle=True)
def prepare(task):
 assert task in ['N','P','NP']
 dest=E/'labels'/task/'graph'/GRAPH.name;receipt=C/('label-check-'+task+'.json')
 if receipt.exists():assert load(receipt)['passed'];return dest
 assert not dest.exists(),'Partial output needs engineering recovery without overwriting protected outputs'
 # Conservative estimate: label complex64->complex128 doubles raw storage; compressed copy upper estimate 2x source.
 estimate=2*GRAPH.stat().st_size;copies=1 if task=='N' else 2
 save(C/('space-'+task+'.json'),dict(source_bytes=GRAPH.stat().st_size,estimated_copy_upper_bytes=estimate,stage_estimate_bytes=estimate*copies,limit_bytes=20*2**30,available_bytes=shutil.disk_usage(E).free))
 if estimate*copies>20*2**30:raise RuntimeError('SPACE_REQUIRES_USER: estimated copies exceed 20 GiB')
 assert shutil.disk_usage(E).free>estimate*copies+2*2**30
 dest.parent.mkdir(parents=True,exist_ok=True)
 defs=load(R/'experiments/j-error-decomposition-20261012-v2/layer-definitions.json')['spatial_index_labels'];records=[]
 with zipfile.ZipFile(GRAPH) as z,zipfile.ZipFile(dest,'x',compression=zipfile.ZIP_DEFLATED,compresslevel=1) as out:
  orbital=arr(z,'__info__:elements_orbital_map').item();assert orbital=={28:[0,0,0,1,1,2],35:[0,0,0,1,1,2,2]}
  ids=list(map(str,arr(z,'__info__:all_structure_id')))
  for item in z.infolist():
   raw=z.read(item)
   if not item.filename.endswith(':label.npy'):
    out.writestr(item.filename,raw);continue
   i=int(item.filename.split(':')[0]);a=np.load(io.BytesIO(raw),allow_pickle=False);b=a.astype(np.complex128);target=np.zeros(a.shape,dtype=bool);expected_delta=np.zeros(a.shape,dtype=np.float64)
   x=arr(z,f'{i}:x');keys=arr(z,f'{i}:edge_key');mask=arr(z,f'{i}:shape_mask');assert a.shape==(len(keys),1444)
   for e,k in enumerate(keys):
    if np.any(k[:3]) or k[3]!=k[4]:continue
    atom=int(k[3]);el=int(x[atom]);shift=.020 if el==28 and task in ['N','NP'] else .010 if el==35 and task in ['P','NP'] else 0
    if not shift:continue
    ix=np.flatnonzero(np.array(defs[str(el)])==('Ni_3d' if el==28 else 'Br_p'));assert len(ix)==(5 if el==28 else 6)
    for s in range(2):
     columns=np.ravel_multi_index((np.full(len(ix),s),np.full(len(ix),s),ix,ix),(2,2,19,19));target[e,columns]=True;expected_delta[e,columns]=shift
   assert np.all(mask[target]);assert target.sum()==(90 if task=='N' else 216 if task=='P' else 306)
   b[target]+=expected_delta[target]
   buf=io.BytesIO();np.save(buf,b,allow_pickle=False);out.writestr(item.filename,buf.getvalue())
   records.append(dict(structure=ids[i],index=i,target_elements=int(target.sum()),realized_delta_min=float((b-a)[target].real.min()),realized_delta_max=float((b-a)[target].real.max()),delta_roundoff_max_eV=float(abs((b-a)[target]-expected_delta[target]).max())))
   if len(records)%50==0:print('LABEL',task,len(records),flush=True)
 # Re-open entire output; exact expected fp64 addition and byte equality for every other ZIP member.
 with zipfile.ZipFile(GRAPH) as z,zipfile.ZipFile(dest) as out:
  assert z.namelist()==out.namelist()
  for item in z.infolist():
   if not item.filename.endswith(':label.npy'):
    assert z.read(item.filename)==out.read(item.filename);continue
   i=int(item.filename.split(':')[0]);a=arr(z,f'{i}:label').astype(np.complex128);b=arr(out,f'{i}:label');x=arr(z,f'{i}:x');keys=arr(z,f'{i}:edge_key');expected=a.copy();changed=0
   for e,k in enumerate(keys):
    if np.any(k[:3]) or k[3]!=k[4]:continue
    el=int(x[int(k[3])]);shift=.020 if el==28 and task in ['N','NP'] else .010 if el==35 and task in ['P','NP'] else 0
    if not shift:continue
    ix=np.flatnonzero(np.array(defs[str(el)])==('Ni_3d' if el==28 else 'Br_p'))
    for s in range(2):
     v=expected[e].reshape(2,2,19,19);v[s,s,ix,ix]+=shift;changed+=len(ix)
   assert np.array_equal(b,expected);assert np.count_nonzero(b-a)==changed
 assert len(records)==500
 save(receipt,dict(passed=True,task=task,structures=records,graph=str(dest),graph_sha256=sha(dest),actual_bytes=dest.stat().st_size,validation='bitwise equal to original complex128 + specified eV shift at target diagonals; all other members byte-identical; all other values exact; fp64 subtraction roundoff recorded, no tolerance gate'))
 return dest
if __name__=='__main__':
 import sys
 prepare(sys.argv[1])
