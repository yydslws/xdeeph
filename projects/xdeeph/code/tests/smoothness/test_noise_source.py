"""A1 statistics/input/config checks; no training or model inference."""
import sys
from pathlib import Path
sys.path.insert(0,str(next(p for p in Path(__file__).resolve().parents if (p/'common').is_dir())))
import unittest
import tempfile
import h5py
import numpy as np
from evaluation.smoothness.noise_source import noise_statistics,array_comparison,settings,config_for
from evaluation.smoothness.score import unpack

class NoiseSourceTests(unittest.TestCase):
    def test_ten_repeats_complex_variance(self):
        a=np.arange(30).reshape(10,3)+1j*np.arange(30,60).reshape(10,3)
        stats,std=noise_statistics(a.astype(np.complex64))
        expected=np.sqrt(np.sum(abs(a-a.mean(axis=0))**2)/9)
        self.assertAlmostEqual(stats['sigma'],expected)
        self.assertEqual(stats['pairs'],45)
        np.testing.assert_allclose(std,np.std(a,axis=0,ddof=1))
        self.assertGreaterEqual(stats['relative_noise_max'],stats['relative_noise_mean'])
    def test_exact_repeats_have_zero_noise(self):
        stats,std=noise_statistics(np.ones((10,3),dtype=np.complex64))
        self.assertEqual(stats['sigma'],0)
        self.assertEqual(stats['relative_noise_max'],0)
        np.testing.assert_array_equal(std,0)
    def test_identical_fp64_predictions_have_exact_zero_variance(self):
        values=np.tile(np.array([np.pi+1j*np.e,0.1+0.3j,1e8+1j/7]),(10,1))
        stats,std=noise_statistics(values)
        self.assertEqual(stats['sigma'],0)
        self.assertEqual(stats['relative_noise_max'],0)
        np.testing.assert_array_equal(std,0)
    def test_fp64_variance_matches_pairwise_identity(self):
        values=np.tile(np.array([np.pi+1j*np.e,1e8+1j/7]),(10,1))
        values+=np.arange(10)[:,None]*np.array([1e-14+2e-14j,1e-7+1e-14j])
        stats,_=noise_statistics(values)
        pair_sum=sum(np.sum(abs(a-b)**2) for i,a in enumerate(values) for b in values[i+1:])
        self.assertAlmostEqual(stats['sigma']**2/pair_sum,1/90,places=14)
    def test_require_ten_finite_repeats(self):
        for a in (np.ones((9,2)),np.full((10,2),np.nan)):
            with self.assertRaises(ValueError):noise_statistics(a)
    def test_equal_values_signed_zero_still_byte_different(self):
        a=np.array([0.],dtype=np.float32);b=np.array([-0.],dtype=np.float32)
        result=array_comparison(a,b)
        self.assertFalse(result['byte_equal']);self.assertEqual(result['max_abs_difference'],0)
        self.assertTrue(array_comparison(a,a.copy())['byte_equal'])
    def test_matrix_coverage(self):
        cases=settings();names={c['name'] for c in cases}
        self.assertTrue({'N0','N1','N2','N3','N4'}.issubset(names))
        self.assertEqual(sum(n.startswith('N5-') for n in names),6)
        self.assertEqual(sum(n.startswith('N6-') for n in names),4)
        self.assertEqual(next(c for c in cases if c['name']=='N1')['processes'],10)
        self.assertEqual(next(c for c in cases if c['name']=='N0')['graph'],'zero40')
    def test_unsymmetrized_diagnostic_keeps_packed_values(self):
        keys=np.array([[0,0,0,0,1],[0,0,0,1,0]])
        mask=np.ones((2,1),dtype=bool)
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'hamiltonian_pred.h5'
            with h5py.File(path,'w') as f:
                f['atom_pairs']=keys;f['entries']=np.array([1+2j,3-4j])
                f['chunk_boundaries']=np.array([0,1,2]);f['chunk_shapes']=np.array([[1,1],[1,1]])
            with self.assertRaisesRegex(RuntimeError,'Hermitian check failed'):
                unpack(path,mask,keys)
            np.testing.assert_array_equal(unpack(path,mask,keys,check_hermitian=False),np.array([[1+2j],[3-4j]]))

if __name__=='__main__':unittest.main()
