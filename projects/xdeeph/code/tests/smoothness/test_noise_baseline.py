"""Scientific checks for the A0 noise baseline; no model inference."""
import sys
from pathlib import Path
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "common").is_dir())))

import unittest
import numpy as np

from evaluation.smoothness.metrics import taylor_residual
from evaluation.smoothness.noise_baseline import (
    classification, estimate_sigma, monte_carlo, norms_match, projection,
    repeat_sigma, signed_records, checkpoint_identity, validate_candidate_manifest,
)


class NoiseBaselineTests(unittest.TestCase):
    def setUp(self):
        self.steps = np.array([-.1,.1,-.25,.25,-.5,.5])

    def test_noise_free_complex_cubic_and_projection(self):
        rng = np.random.default_rng(3)
        coefficients = rng.normal(size=(3,7))+1j*rng.normal(size=(3,7))
        design = np.column_stack((self.steps,self.steps**2,self.steps**3))
        center = np.full(7,2+3j)
        samples = center+design@coefficients
        _,r,_ = taylor_residual(center,samples,self.steps)
        p,c,eigenvalues = projection(self.steps)
        self.assertLess(r,1e-13)
        np.testing.assert_allclose(p@design,0,atol=1e-14)
        np.testing.assert_allclose(p@p,p,atol=1e-14)
        self.assertAlmostEqual(c,5.872286439244432,places=12)
        self.assertAlmostEqual(sum(eigenvalues),c,places=12)

    def test_shared_center_noise_term(self):
        p,c,_ = projection(self.steps)
        expected = np.ones(6)@p@np.ones(6)
        _,residual,_ = taylor_residual(np.array([1+2j]),np.zeros((6,1),complex),self.steps)
        self.assertAlmostEqual(residual**2,5*expected,places=12)
        self.assertAlmostEqual(c,3+expected,places=12)
        self.assertGreater(c,3)

    def test_complex_sample_variance_uses_both_components(self):
        repeats = np.array([[1+2j,2-1j],[3+4j,-1+2j],[-2-3j,4+5j]],dtype=np.complex64)
        values = repeats.astype(np.complex128)
        expected = np.sqrt(np.sum(np.abs(values-values.mean(axis=0))**2)/2)
        self.assertAlmostEqual(repeat_sigma(repeats),expected,places=12)

    def test_mc_second_moment_and_direct_metric_distribution(self):
        # Small dimension makes differences in variance/covariance visible.
        n,trials = 4,16000
        rng = np.random.default_rng(91)
        noise = (rng.normal(size=(trials,7,n))+1j*rng.normal(size=(trials,7,n)))/np.sqrt(2*n)
        p,c,eigenvalues = projection(self.steps)
        direct = np.empty(trials)
        for i in range(trials):
            _,direct[i],_ = taylor_residual(noise[i,0],noise[i,1:],self.steps)
        projected = np.einsum('ij,tjn->tin',p,noise[:,1:]-noise[:,0,None])
        np.testing.assert_allclose(direct,np.sqrt(np.sum(np.abs(projected)**2,axis=(1,2))),rtol=1e-12)
        simulated = monte_carlo(self.steps,n,trials,92)
        theoretical_variance = np.sum(eigenvalues**2)/n
        for samples in (direct,simulated):
            self.assertLess(abs(np.mean(samples**2)-c),6*np.sqrt(theoretical_variance/trials))
            self.assertLess(abs(np.var(samples**2)/theoretical_variance-1),.07)
        np.testing.assert_allclose(np.quantile(direct,[.025,.5,.975]),np.quantile(simulated,[.025,.5,.975]),rtol=.025)

    def test_mc_actual_dimension_and_reproducibility(self):
        a = monte_carlo(self.steps,670496,10000,20261008)
        b = monte_carlo(self.steps,670496,10000,20261008)
        np.testing.assert_array_equal(a,b)
        _,c,_ = projection(self.steps)
        self.assertLess(abs(np.mean(a*a)-c),6*np.std(a*a)/100)
        self.assertLess(np.std(a)/np.mean(a),.001)

    def test_missing_mismatch_identity_and_matched_branches(self):
        zero = .02
        values = np.array([[1+1j],[2+3j],[4-1j]])
        sigma,mode,reason = estimate_sigma(zero)
        self.assertAlmostEqual(sigma,zero/np.sqrt(2))
        self.assertEqual((mode,reason),("max_difference_proxy","raw_missing"))
        sigma,mode,reason = estimate_sigma(zero,values,[1,2,zero],[1.01,2,zero],True)
        self.assertEqual((mode,reason),("max_difference_proxy","raw_norm_mismatch"))
        sigma,mode,reason = estimate_sigma(zero,values,[1,2,zero],[1,2,zero],False)
        self.assertEqual(reason,"identity_unverified")
        sigma,mode,reason = estimate_sigma(zero,values,[1,2,zero],[1,2,zero],True)
        self.assertEqual((mode,reason),("triplicate_sample_variance","matched"))
        self.assertAlmostEqual(sigma,repeat_sigma(values))
        self.assertFalse(norms_match([1],[1.00001]))
        self.assertFalse(norms_match([1,2],[1]))

    def test_chord_steps_preserve_score_order(self):
        chords = [2*np.sin(np.deg2rad(a)/2) for a in (5,10,20)]
        records = [{"source_id":"x","direction":"tangent_1","step_multiplier":angle,
                    "sign":sign,"absolute_step":chord}
                   for angle,chord in zip((5,10,20),chords) for sign in (1,-1)]
        m = {"tangent_angles_deg":[5,10,20],"step_multipliers":[.1,.25,.5],
             "profiles":{"perturbations":{"records":records}}}
        _,steps = signed_records(m,"x","tangent_1")
        np.testing.assert_allclose(steps,np.array(chords).repeat(2)*np.tile([-1,1],3))
        self.assertAlmostEqual(projection(steps)[1],5.759998535462843,places=12)

    def test_invalid_design_and_zero_baseline(self):
        for steps in (np.ones(6),np.zeros(6),np.ones(5),np.full(6,np.nan)):
            with self.assertRaises(ValueError): projection(steps)
        self.assertEqual(classification(None),"undefined_zero_baseline")
        self.assertEqual(classification(1.499),"compatible_with_noise_baseline")
        self.assertEqual(classification(1.5),"intermediate")
        self.assertEqual(classification(3),"intermediate")
        self.assertEqual(classification(3.001),"exceeds_noise_baseline")
        with self.assertRaises(ValueError): estimate_sigma(-1)

    def test_manifest_rejects_wrong_input(self):
        import copy
        formal = {"material":"CrI3","metric_version":"se-taylor-v1",
                  "structures":[{"structure_id":"x","invariant_hashes":{"mask":"a"},"target_magnetic_atom":0}],
                  "profiles":{p:{"records":[{"source_id":"x","state_id":p,"magmom_sha256":"a"}]}
                              for p in ("zero","perturbations")}}
        validate_candidate_manifest(formal,copy.deepcopy(formal),"x")
        candidate = copy.deepcopy(formal)
        candidate["profiles"]["zero"]["records"][0]["magmom_sha256"] = "b"
        with self.assertRaises(ValueError): validate_candidate_manifest(formal,candidate,"x")

    def test_runtime_copy_requires_saved_identity_hash_and_epoch(self):
        root = Path('/example')
        model = {"material":"NiBr2","run_id":"run"}
        binding = {"checkpoint_epoch":143,"checkpoint_sha256":"verified-hash","model_id":"model-id",
                   "model_path":"/example/checkpoints/NiBr2/run/model"}
        config = {"model":{"model_dir":"/example/tmp/runtime-models/NiBr2/model-id-model","load_model_epoch":143}}
        meta = {"checkpoint_identity":"NiBr2/model-id","checkpoint_sha256":"verified-hash","protocol":"se-taylor-v1"}
        self.assertFalse(checkpoint_identity(root,model,binding,config)[0])
        self.assertTrue(checkpoint_identity(root,model,binding,config,meta)[0])
        for field,wrong in (("checkpoint_identity","NiBr2/wrong"),("checkpoint_sha256","wrong"),("protocol","wrong")):
            altered = {**meta,field:wrong}
            self.assertFalse(checkpoint_identity(root,model,binding,config,altered)[0])
        config["model"]["load_model_epoch"] = 144
        self.assertFalse(checkpoint_identity(root,model,binding,config,meta)[0])


if __name__ == "__main__":
    unittest.main()
