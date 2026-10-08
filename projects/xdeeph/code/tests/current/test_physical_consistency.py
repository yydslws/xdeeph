"""C0 analytic and format tests; CPU only, no model or DFT fabrication."""

import tempfile
from pathlib import Path
import unittest

import h5py
import numpy as np
from numpy.testing import assert_allclose
from scipy import linalg

from evaluation.physical_consistency import (
    assemble_bloch, decode_graph_labels, decode_spatial_overlap,
    hermitian_metrics, nominal_hexagonal_path, read_hdf5_blocks, solve_generalized,
)


def packed_graph(blocks, keys, counts, common):
    labels, masks = [], []
    for block, key in zip(blocks, keys):
        n, m = counts[key[3]], counts[key[4]]
        value = np.zeros((2, 2, common, common), dtype=complex)
        mask = np.zeros_like(value, dtype=bool)
        value[:, :, :n, :m] = block.reshape(2, n, 2, m).transpose(0, 2, 1, 3)
        mask[:, :, :n, :m] = True
        labels.append(value.reshape(-1))
        masks.append(mask.reshape(-1))
    return np.array(labels), np.array(masks)


class PhysicalConsistencyTests(unittest.TestCase):
    def setUp(self):
        self.onsite = np.array([[0, 0, 0, 0, 0]], dtype=int)
        self.lat = np.array([[2., 0., 0.], [-1., 3., 0.], [.2, .3, 4.]])

    def test_four_spin_blocks_preserve_cross_spin_and_reject_direct_reshape(self):
        matrix = np.array([[1, .2j, .7+.4j, .9], [-.2j, 3, .1, .6j],
                           [.7-.4j, .1, 4, .3j], [.9, -.6j, -.3j, 8]], dtype=complex)
        labels, mask = packed_graph([matrix], self.onsite, [2], 2)
        decoded = decode_graph_labels(labels, mask, self.onsite, [2], 2)
        assert_allclose(decoded[0], matrix)
        hk, sk, _ = assemble_bloch(decoded, self.onsite, [2], self.lat, [0, 0, 0])
        assert_allclose(hk[0], matrix)
        self.assertIsNone(sk)
        with self.assertRaisesRegex(ValueError, 'non-Hermitian'):
            assemble_bloch([labels[0].reshape(4, 4)], self.onsite, [2], self.lat, [0, 0, 0])

    def test_mixed_14_19_orbitals_padding_and_atom_major_spin_order(self):
        keys = np.array([[0, 0, 0, 0, 0], [0, 0, 0, 1, 1],
                         [1, 0, 0, 0, 1], [-1, 0, 0, 1, 0]])
        counts = [14, 19]
        rng = np.random.default_rng(24)
        hopping = rng.normal(size=(28, 38))+1j*rng.normal(size=(28, 38))
        blocks = [np.diag(np.arange(28)), np.diag(np.arange(38)), hopping, hopping.conj().T]
        labels, mask = packed_graph(blocks, keys, counts, 19)
        decoded = decode_graph_labels(labels, mask, keys, counts)
        for result, expected in zip(decoded, blocks):
            assert_allclose(result, expected)
        spatial = [np.eye(14), np.eye(19), np.zeros((14, 19)), np.zeros((19, 14))]
        padded_s = np.zeros((4, 19, 19))
        for e, block in enumerate(spatial):
            padded_s[e, :block.shape[0], :block.shape[1]] = block
        overlap = decode_spatial_overlap(padded_s.reshape(4, -1), keys, counts)
        hk, sk, _ = assemble_bloch(decoded, keys, counts, self.lat, [.25, 0, 0], overlap)
        self.assertEqual(hk.shape, (1, 66, 66))
        assert_allclose(hk[0, :28, 28:], 1j*hopping, atol=1e-14)
        assert_allclose(sk[0], np.eye(66))

    def test_hdf5_is_matrix_order_not_graph_order(self):
        matrix = np.array([[2, .2, 1j, .8], [.2, 3, .7j, .1],
                           [-1j, -.7j, 5, .3j], [.8, .1, -.3j, 7]])
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary)/'hamiltonian.h5'
            with h5py.File(path, 'w') as handle:
                handle['atom_pairs'] = self.onsite
                handle['entries'] = matrix.reshape(-1)
                handle['chunk_boundaries'] = [0, 16]
                handle['chunk_shapes'] = [[4, 4]]
            blocks = read_hdf5_blocks(path, self.onsite, [2])
            assert_allclose(blocks[0], matrix)
            with self.assertRaisesRegex(ValueError, 'shape mismatch'):
                read_hdf5_blocks(path, self.onsite, [1])
            with h5py.File(path, 'r+') as handle:
                handle['chunk_boundaries'][1] = 15
            with self.assertRaisesRegex(ValueError, 'chunk layout'):
                read_hdf5_blocks(path, self.onsite, [2])

    def test_complex_hopping_chain_and_nonorthogonal_analytic_bands(self):
        keys = np.array([[0, 0, 0, 0, 0], [1, 0, 0, 0, 0], [-1, 0, 0, 0, 0]])
        onsite = np.array([[2., .3+.4j], [.3-.4j, 4.]])
        hopping = .2+.35j
        blocks = [onsite, hopping*np.eye(2), hopping.conjugate()*np.eye(2)]
        spatial = [np.ones((1, 1)), np.full((1, 1), .12), np.full((1, 1), .12)]
        ks = np.array([[0., 0., 0.], [.13, 0., 0.], [.5, 0., 0.]])
        hk, sk, checks = assemble_bloch(blocks, keys, [1], self.lat, ks, spatial)
        for i, k in enumerate(ks):
            shift = 2*np.real(hopping*np.exp(2j*np.pi*k[0]))
            overlap = 1+.24*np.cos(2*np.pi*k[0])
            solved = solve_generalized(hk[i], sk[i])
            assert_allclose(solved['eigenvalues'], (np.linalg.eigvalsh(onsite)+shift)/overlap, atol=1e-12)
            assert_allclose(solved['eigenvectors'].conj().T@sk[i]@solved['eigenvectors'], np.eye(2), atol=1e-12)
        self.assertTrue(all(item['passed'] for item in checks['H_k']))

    def test_cartesian_k_conversion_skew_lattice_and_integer_periodicity(self):
        keys = np.array([[0, 0, 0, 0, 0], [1, -2, 1, 0, 0], [-1, 2, -1, 0, 0]])
        hop = np.array([[.3j, .2], [.5, .1-.2j]])
        blocks = [np.eye(2), hop, hop.conj().T]
        fractional = np.array([[.17, -.28, .31], [-.22, .13, .5]])
        cartesian = fractional@(2*np.pi*np.linalg.inv(self.lat).T)
        a, _, _ = assemble_bloch(blocks, keys, [1], self.lat, fractional)
        b, _, _ = assemble_bloch(blocks, keys, [1], self.lat, cartesian, k_coordinates='cartesian')
        c, _, _ = assemble_bloch(blocks, keys, [1], self.lat, fractional+[1, -2, 3])
        assert_allclose(a, b, atol=1e-13)
        assert_allclose(a, c, atol=1e-13)

    def test_generalized_eigenproblem_known_spectrum_and_whitening(self):
        overlap = np.array([[1., .2+.1j], [.2-.1j, 1.3]])
        lower = linalg.cholesky(overlap, lower=True)
        unitary = np.array([[1, 1j], [1j, 1]])/np.sqrt(2)
        matrix = lower@unitary@np.diag([-2., 7.])@unitary.conj().T@lower.conj().T
        result = solve_generalized(matrix, overlap)
        assert_allclose(result['eigenvalues'], [-2., 7.], atol=1e-12)
        assert_allclose(np.linalg.eigvalsh(result['whitened']), [-2., 7.], atol=1e-12)
        self.assertLess(result['metrics']['max_normwise_backward_error_frobenius'], 1e-14)
        self.assertLess(result['metrics']['S_orthogonality_max_abs'], 1e-14)

    def test_no_missing_S_or_nonpositive_S_fallback(self):
        with self.assertRaisesRegex(ValueError, 'missing overlap'):
            solve_generalized(np.eye(2), None)
        for overlap in (np.diag([1., 0.]), np.diag([1., -1.])):
            with self.assertRaisesRegex(ValueError, 'positive definite'):
                solve_generalized(np.eye(2), overlap)

    def test_nonhermitian_and_nonfinite_solver_inputs_rejected(self):
        with self.assertRaisesRegex(ValueError, 'non-Hermitian'):
            solve_generalized([[1, 2], [0, 1]], np.eye(2))
        with self.assertRaisesRegex(ValueError, 'non-Hermitian'):
            solve_generalized(np.eye(2), [[1, .2], [0, 1]])
        with self.assertRaisesRegex(ValueError, 'finite'):
            solve_generalized([[np.nan, 0], [0, 1]], np.eye(2))

    def test_roundoff_check_preserves_raw_matrix_and_records_correction(self):
        raw = np.array([[2+1e-8j, .1+.2j], [.1-.2j+1e-8, 3.]])
        original = raw.copy()
        hk, _, checks = assemble_bloch([raw], self.onsite, [1], self.lat, [0, 0, 0])
        assert_allclose(hk[0], original, atol=0, rtol=0)
        result = solve_generalized(hk[0], np.eye(2))
        assert_allclose(raw, original, atol=0, rtol=0)
        self.assertTrue(checks['H_k'][0]['passed'])
        self.assertGreater(result['metrics']['symmetrization_H_max_abs'], 0)

    def test_duplicate_missing_reverse_and_invalid_dimensions(self):
        cases = [(np.concatenate([self.onsite, self.onsite]), [np.eye(2)]*2, 'duplicate'),
                 (np.array([[1, 0, 0, 0, 0]]), [np.eye(2)], 'missing conjugate'),
                 (self.onsite, [np.eye(3)], 'dimensions'),
                 (self.onsite.astype(float), [np.eye(2)], 'integer'),
                 (np.array([[0, 0, 0, 0, 1]]), [np.eye(2)], 'out of range')]
        for keys, blocks, message in cases:
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                assemble_bloch(blocks, keys, [1], self.lat, [0, 0, 0])
        with self.assertRaisesRegex(ValueError, 'nonsingular'):
            assemble_bloch([np.eye(2)], self.onsite, [1], np.zeros((3, 3)), [0, 0, 0])
        with self.assertRaisesRegex(ValueError, 'kpoints'):
            assemble_bloch([np.eye(2)], self.onsite, [1], self.lat, [np.inf, 0, 0])

    def test_incorrect_mask_and_nonzero_overlap_padding_rejected(self):
        labels, mask = packed_graph([np.eye(2)], self.onsite, [1], 2)
        mask[0, 1] = True
        with self.assertRaisesRegex(ValueError, 'mask layout'):
            decode_graph_labels(labels, mask, self.onsite, [1], 2)
        with self.assertRaisesRegex(ValueError, 'padding'):
            decode_spatial_overlap(np.ones((1, 4)), self.onsite, [1], 2)

    def test_path_refinement_shares_endpoints_without_duplicate_vertices(self):
        coarse, fine = nominal_hexagonal_path(20), nominal_hexagonal_path(40)
        self.assertEqual(fine.shape, (121, 3))
        assert_allclose(coarse, fine[::2])
        assert_allclose(fine[[0, 40, 80, 120]], [[0, 0, 0], [.5, 0, 0], [1/3, 1/3, 0], [0, 0, 0]])
        self.assertTrue(np.all(np.linalg.norm(np.diff(fine, axis=0), axis=1) > 0))


if __name__ == '__main__':
    unittest.main()
