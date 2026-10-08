"""Regression for retained physical payloads and static graph metadata."""
import io,sys,tempfile,unittest,zipfile
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
import numpy as np
from evaluation.fp64_noise_validation import merge_graph

def payload(x):
 b=io.BytesIO();np.save(b,x,allow_pickle=False);return b.getvalue()
class MergeTests(unittest.TestCase):
 def test_static_metadata_and_physical_bytes_survive_merge(self):
  with tempfile.TemporaryDirectory() as d:
   source=Path(d)/'source.npz';dest=Path(d)/'joined.npz'
   static=payload(np.asarray(19));physical=payload(np.array([0.,-0.],dtype=np.float32))
   with zipfile.ZipFile(source,'w') as z:
    z.writestr('__info__:common_orbital_num.npy',static)
    for name,value in [('structure_id',np.asarray('old')),('x',np.array([28,35])),('edge_index',np.array([[0,1],[1,0]])),('magmom',np.array([0.,-0.],dtype=np.float32))]:z.writestr('0:'+name+'.npy',payload(value))
   merge_graph(dest,[(source,[(0,{'state_id':'first'}),(0,{'state_id':'second'})])])
   with zipfile.ZipFile(dest) as z:
    self.assertEqual(z.read('__info__:common_orbital_num.npy'),static)
    self.assertEqual(z.read('0:magmom.npy'),physical)
    self.assertEqual(z.read('1:magmom.npy'),physical)
    self.assertEqual(np.load(io.BytesIO(z.read('__info__:all_structure_id.npy'))).tolist(),['first','second'])
    self.assertEqual(int(np.load(io.BytesIO(z.read('__num_graphs__.npy')))),2)
if __name__=='__main__':unittest.main()
