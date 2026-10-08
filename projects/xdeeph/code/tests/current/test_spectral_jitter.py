"""Focused checks for edge spectra and quantized micro-angle input diagnosis."""
import unittest
import csv
import json
from pathlib import Path
import tempfile
from unittest.mock import patch
import zipfile
import h5py
import numpy as np
from evaluation import spectral_jitter as jitter
from evaluation.spectral_jitter import edge_spectra,micro_moments,micro_statistics,DELTAS,ratio
from evaluation.directional_benchmark_inputs import tangent_basis,to_cartesian
from evaluation.directional_benchmark_inputs import npy_bytes


class JitterTests(unittest.TestCase):
    def test_mean_pair_noise_and_high_complex_signal(self):
        angle=np.arange(73)*np.pi/36
        base=np.exp(22j*angle)
        v=np.stack([(base+scale*np.cos(5*angle))[:,None] for scale in (0.,1.,-1.)])
        P,N=edge_spectra(v)
        self.assertAlmostEqual(P[22,0],1.,places=12)
        self.assertAlmostEqual(N[22,0],0.,places=12)
        self.assertAlmostEqual(N[5,0],.5,places=12)
        self.assertAlmostEqual(P[5,0],1/3,places=12)
        self.assertLess(P[20:,0].sum()-P[22,0],1e-20)
        v[:,72]=10000
        otherP,otherN=edge_spectra(v)
        np.testing.assert_array_equal(P,otherP)
        np.testing.assert_array_equal(N,otherN)
        self.assertIsNone(ratio(1,0))

    def test_micro_float32_separation_fixed_magnitude_and_order(self):
        original=np.array([[1,2.5,60,37],[0,0,33,18]],dtype=np.float32)
        _,tangent,_=tangent_basis(to_cartesian(original)[0])
        records,moments,audit=micro_moments(original,0,tangent)
        self.assertEqual(len(records),24)
        self.assertEqual(len(audit),12)
        self.assertEqual(len({r['state_id'] for r in records}),24)
        for v in moments:
            self.assertEqual(v[:,:2].tobytes(),original[:,:2].tobytes())
            self.assertEqual(v[1:].tobytes(),original[1:].tobytes())
        for r in audit:
            self.assertGreater(r['serialized_pair_separation_deg'],0)
            self.assertLess(abs(r['separation_over_requested']-1),.06)

    def test_micro_linear_and_deterministic_step_scaling(self):
        original=np.array([[1.,2.,60.,37.]])
        _,tangent,_=tangent_basis(to_cartesian(original)[0])
        records,_,_=micro_moments(original,0,tangent)
        linear=np.array([r['angle_deg'] for r in records])
        step=np.array([r['angle_deg']+1e-3*r['sign'] for r in records])
        series=np.stack([np.stack([linear,step],axis=1)]*2)
        positions={'onsite':np.array([0]),'hopping':np.array([1])}
        base={p:{'mean_high_P_per_bin':1.,'mean_high_N_per_bin':0.,
                  'sqrt_2_high_P':1.,'sqrt_2_high_positive_excess':1.} for p in positions}
        rows=micro_statistics(series,records,positions,base)
        for r in rows:
            self.assertEqual(r['change_repeat_noise_rms'],0.)
            if r['partition']=='onsite':
                self.assertAlmostEqual(r['difference_per_2delta'],1.,places=8)
                if r['local_log_slope_to_next_delta'] is not None:self.assertAlmostEqual(r['local_log_slope_to_next_delta'],1.,places=8)
        r=next(r for r in rows if r['partition']=='hopping' and r['theta_deg']==0 and r['delta_deg']==DELTAS[0])
        self.assertLess(r['local_log_slope_to_next_delta'],.3)

    def test_nonfinite_and_misaligned_spectra(self):
        for v in (np.zeros((2,73,1)),np.full((3,73,1),np.nan)):
            with self.assertRaises(ValueError):edge_spectra(v)

    def test_micro_and_fp64_collection_preserves_raw_predictions(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);out=root/'diagnosis';graph=root/'graph.npz'
            keys=np.array([[0,0,0,0,0],[0,0,0,0,1],[0,0,0,1,0]])
            geometry={'edge_index':keys[:,3:].T,'edge_key':keys,
                      'edge_attr':np.array([[0.],[1.],[1.]]),'shape_mask':np.ones((3,4),bool)}
            with zipfile.ZipFile(graph,'w') as z:
                for name,value in geometry.items():z.writestr('0:'+name+'.npy',npy_bytes(value))
            original=np.array([[1.,2.,60.,37.]])
            _,tangent,_=tangent_basis(to_cartesian(original)[0])
            records,_,_=micro_moments(original,0,tangent)
            full=[{'state_id':f'full{i}','angle_deg':i*5} for i in range(73)]
            base={'graph':str(graph),'records':full,'target_index':0}
            manifest={'micro_graph':str(graph),'micro_graph_sha256':jitter.file_sha256(graph),
                      'target_index':0,'records':records,'fp64_enabled':True}
            jitter.save_json(out/'manifest.json',manifest)
            baseline={p:{'mean_high_P_per_bin':1e-9,'mean_high_N_per_bin':1e-10,
                         'sqrt_2_high_P':1e-4,'sqrt_2_high_positive_excess':1e-4} for p in jitter.PARTS}
            jitter.save_json(out/'cpu/summary.json',{'partitions':baseline})
            jitter.write_csv(out/'cpu/edge_power.csv',[{'edge_index':0,'hopping':False,'near-target':True},
                                                     {'edge_index':1,'hopping':True,'near-target':True}])
            jitter.write_csv(out/'cpu/edge_spectra.csv',[{'edge_index':edge,'abs_k':k,'P':.1,'N':.01} for edge in (0,1) for k in range(37)])
            raw=[]
            for job,states,dtype in [('micro-a',records,np.complex64),('micro-b',records,np.complex64),('fp64-full',full,np.complex128)]:
                for record in states:
                    angle=record['angle_deg']
                    value=np.sin(np.deg2rad(angle))
                    path=out/'jobs'/job/'outputs/date/dft'/record['state_id']/'hamiltonian_pred.h5'
                    path.parent.mkdir(parents=True)
                    with h5py.File(path,'w') as h:
                        h['entries']=np.full(12,value,dtype=dtype);h['atom_pairs']=keys
                        h['chunk_boundaries']=np.arange(4)*4;h['chunk_shapes']=np.full((3,2),2)
                    raw.append((path,jitter.file_sha256(path)))
            with patch.object(jitter,'OUT',out),patch.object(jitter,'source_manifest',return_value=base),patch.object(jitter,'report'):
                summary=jitter.analyze()
                self.assertEqual(summary['micro_raw_predictions'],48)
                self.assertEqual(summary['fp64_raw_predictions'],73)
                self.assertIsNone(summary['K'])
                self.assertLess(summary['fp64']['hopping']['high_P_fp64'],1e-25)
                with (out/'new_prediction_provenance.csv').open() as h:
                    self.assertEqual(len(list(csv.DictReader(h))),121)
                with (out/'micro_response.csv').open() as h:
                    rows=list(csv.DictReader(h))
                self.assertEqual(len(rows),36)
                self.assertTrue(all(float(r['change_repeat_noise_rms'])==0 for r in rows))
                self.assertTrue(all(jitter.file_sha256(path)==hash_ for path,hash_ in raw))
                self.assertEqual(jitter.analyze(),summary)


if __name__=='__main__':unittest.main()
