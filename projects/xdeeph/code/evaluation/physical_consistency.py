"""CPU-only Bloch reconstruction of DeepH spinful real-space H and spatial S.

Graph labels use (spin_row, spin_col, spatial_row, spatial_col) order;
HDF5 entries already use ordinary matrix order. Public orbital_counts are
SPATIAL counts. Returned matrices use atom-major, then spin-major order.
No missing overlap, edge, or reference data is synthesized.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import os
from pathlib import Path
import zipfile

import h5py
import numpy as np
from scipy import linalg

ATOL = RTOL = 1e-6
ROOT = Path('/share/lws/projects/xdeeph')
PATH_VERTICES = np.array([[0., 0., 0.], [.5, 0., 0.], [1/3, 1/3, 0.], [0., 0., 0.]])


def _counts_and_keys(orbital_counts, edge_key):
    counts, keys = np.asarray(orbital_counts), np.asarray(edge_key)
    if counts.ndim != 1 or not np.issubdtype(counts.dtype, np.integer) or not len(counts) or np.any(counts <= 0):
        raise ValueError('orbital_counts must be positive integer spatial counts')
    if keys.ndim != 2 or keys.shape[1] != 5 or not np.issubdtype(keys.dtype, np.integer) or not len(keys):
        raise ValueError('edge_key must be a nonempty integer (edges, 5) array')
    if np.any(keys[:, 3:] < 0) or np.any(keys[:, 3:] >= len(counts)):
        raise ValueError('edge_key atom index out of range')
    lookup = {tuple(row): e for e, row in enumerate(keys)}
    if len(lookup) != len(keys):
        raise ValueError('duplicate edge_key')
    for key in lookup:
        reverse = (-key[0], -key[1], -key[2], key[4], key[3])
        if reverse not in lookup:
            raise ValueError(f'missing conjugate reverse edge: {key}')
    return counts, keys, lookup


def decode_graph_labels(label, shape_mask, edge_key, orbital_counts, common_orbital_num=19):
    """Decode four padded spin blocks, NOT a flattened (2*common)^2 matrix."""
    counts, keys, _ = _counts_and_keys(orbital_counts, edge_key)
    common = int(common_orbital_num)
    if common <= 0 or np.any(counts > common):
        raise ValueError('common_orbital_num smaller than a spatial orbital count')
    values, mask = np.asarray(label), np.asarray(shape_mask)
    expected = (len(keys), 4 * common * common)
    if values.shape != expected or mask.shape != expected or mask.dtype != np.bool_:
        raise ValueError('label/shape_mask shape or boolean mask dtype mismatch')
    if not np.all(np.isfinite(values)):
        raise ValueError('nonfinite graph label')
    blocks = []
    for e, key in enumerate(keys):
        n, m = int(counts[key[3]]), int(counts[key[4]])
        wanted = np.zeros((2, 2, common, common), dtype=bool)
        wanted[:, :, :n, :m] = True
        if not np.array_equal(mask[e].reshape(wanted.shape), wanted):
            raise ValueError(f'shape_mask layout mismatch at edge {e}')
        block = values[e].reshape(2, 2, common, common)[:, :, :n, :m]
        blocks.append(block.transpose(0, 2, 1, 3).reshape(2*n, 2*m).astype(np.complex128))
    return blocks


def decode_spatial_overlap(overlap, edge_key, orbital_counts, common_orbital_num=19):
    """Decode the padded scalar spatial overlap; spin lifting happens later."""
    counts, keys, _ = _counts_and_keys(orbital_counts, edge_key)
    common = int(common_orbital_num)
    values = np.asarray(overlap)
    if common <= 0 or np.any(counts > common) or values.shape != (len(keys), common*common):
        raise ValueError('overlap shape/common spatial orbital count mismatch')
    if not np.all(np.isfinite(values)):
        raise ValueError('nonfinite overlap')
    result = []
    for e, key in enumerate(keys):
        n, m = int(counts[key[3]]), int(counts[key[4]])
        matrix = values[e].reshape(common, common)
        padding = matrix.copy()
        padding[:n, :m] = 0
        if np.any(padding != 0):
            raise ValueError(f'nonzero overlap padding at edge {e}')
        result.append(matrix[:n, :m].astype(np.complex128))
    return result


def read_hdf5_blocks(path, edge_key, orbital_counts):
    """Read already unpacked DeepH output matrices, matching keys exactly."""
    counts, keys, _ = _counts_and_keys(orbital_counts, edge_key)
    with h5py.File(path, 'r') as handle:
        pairs, entries, boundaries, shapes = [handle[name][:] for name in
                                             ('atom_pairs', 'entries', 'chunk_boundaries', 'chunk_shapes')]
    if not np.array_equal(pairs, keys):
        raise ValueError('HDF5 atom_pairs != edge_key')
    if (shapes.shape != (len(keys), 2) or boundaries.shape != (len(keys)+1,) or
            not np.issubdtype(shapes.dtype, np.integer) or
            not np.issubdtype(boundaries.dtype, np.integer) or entries.ndim != 1 or
            boundaries[0] != 0 or boundaries[-1] != len(entries) or np.any(np.diff(boundaries) <= 0)):
        raise ValueError('invalid HDF5 chunk layout')
    blocks = []
    for e, key in enumerate(keys):
        expected = (2*int(counts[key[3]]), 2*int(counts[key[4]]))
        if tuple(shapes[e]) != expected or boundaries[e+1]-boundaries[e] != np.prod(expected):
            raise ValueError('HDF5 chunk shape mismatch')
        block = entries[boundaries[e]:boundaries[e+1]].reshape(expected).astype(np.complex128)
        if not np.all(np.isfinite(block)):
            raise ValueError('nonfinite HDF5 entry')
        blocks.append(block)
    return blocks


def hermitian_metrics(matrix):
    value = np.asarray(matrix)
    if value.ndim != 2 or value.shape[0] != value.shape[1] or not len(value) or not np.all(np.isfinite(value)):
        raise ValueError('expected finite nonempty square matrix')
    delta = value - value.conj().T
    scale = float(np.max(np.abs(value)))
    absolute = float(np.max(np.abs(delta)))
    return {'max_abs': absolute,
            'relative_frobenius': float(linalg.norm(delta) / max(linalg.norm(value), np.finfo(float).tiny)),
            'scale_max_abs': scale, 'tolerance': ATOL + RTOL*scale,
            'passed': absolute <= ATOL + RTOL*scale}


def _checked_blocks(blocks, counts, keys, lookup, spinful, name):
    if len(blocks) != len(keys):
        raise ValueError(f'{name} edge count mismatch')
    checked = []
    multiplier = 2 if spinful else 1
    for block, key in zip(blocks, keys):
        value = np.asarray(block, dtype=np.complex128)
        shape = (multiplier*int(counts[key[3]]), multiplier*int(counts[key[4]]))
        if value.shape != shape or not np.all(np.isfinite(value)):
            raise ValueError(f'{name} block dimensions/nonfinite values: {tuple(key)}')
        checked.append(value)
    max_abs, max_relative = 0., 0.
    for e, key in enumerate(keys):
        reverse = lookup[(-key[0], -key[1], -key[2], key[4], key[3])]
        a, b = checked[e], checked[reverse].conj().T
        absolute = float(np.max(np.abs(a-b)))
        scale = float(max(np.max(np.abs(a)), np.max(np.abs(b))))
        relative = float(linalg.norm(a-b)/max(linalg.norm(a), linalg.norm(b), np.finfo(float).tiny))
        max_abs, max_relative = max(max_abs, absolute), max(max_relative, relative)
        if absolute > ATOL + RTOL*scale:
            raise ValueError(f'{name} non-Hermitian real-space pair: {tuple(key)}, residual={absolute}')
    return checked, {'max_abs': max_abs, 'max_relative_frobenius': max_relative, 'passed': True}


def assemble_bloch(H_blocks, edge_key, orbital_counts, lattice, kpoints, S_blocks=None,
                   k_coordinates='fractional'):
    """Return (Hk, Sk_or_None, checks), always with a leading k-point axis.

    H blocks have shape (2*n_i, 2*n_j); optional S blocks have (n_i, n_j).
    lattice rows are direct vectors; fractional k are reciprocal coordinates.
    Cartesian k use inverse direct-length units INCLUDING the 2*pi factor.
    H_ij(k) = sum_R H_ij(R) exp(+2*pi*i*k_fractional.R). Raw assembled
    matrices are returned; no symmetrization is done by this function.
    """
    counts, keys, lookup = _counts_and_keys(orbital_counts, edge_key)
    lat = np.asarray(lattice, dtype=float)
    if lat.shape == (1, 3, 3):
        lat = lat[0]
    if lat.shape != (3, 3) or not np.all(np.isfinite(lat)) or np.linalg.matrix_rank(lat) != 3:
        raise ValueError('lattice must be finite and nonsingular (3, 3)')
    points = np.asarray(kpoints, dtype=float)
    if points.shape == (3,):
        points = points[None, :]
    if points.ndim != 2 or points.shape[1] != 3 or not len(points) or not np.all(np.isfinite(points)):
        raise ValueError('kpoints must have shape (3,) or (nk, 3) and be finite')
    if k_coordinates == 'cartesian':
        fractional = points @ lat.T / (2*np.pi)
    elif k_coordinates == 'fractional':
        fractional = points
    else:
        raise ValueError('k_coordinates must be fractional or cartesian')
    hblocks, hpairs = _checked_blocks(H_blocks, counts, keys, lookup, True, 'H')
    sblocks, spairs = None, None
    if S_blocks is not None:
        sblocks, spairs = _checked_blocks(S_blocks, counts, keys, lookup, False, 'S')
        sblocks = [linalg.block_diag(block, block) for block in sblocks]
    offsets = np.r_[0, np.cumsum(2*counts)]
    hk = np.zeros((len(points), offsets[-1], offsets[-1]), dtype=np.complex128)
    sk = np.zeros_like(hk) if sblocks is not None else None
    for e, key in enumerate(keys):
        phase = np.exp(2j*np.pi*(fractional @ key[:3]))[:, None, None]
        rows, cols = slice(offsets[key[3]], offsets[key[3]+1]), slice(offsets[key[4]], offsets[key[4]+1])
        hk[:, rows, cols] += phase*hblocks[e]
        if sk is not None:
            sk[:, rows, cols] += phase*sblocks[e]
    checks = {'H_real_space': hpairs, 'S_real_space': spairs,
              'H_k': [hermitian_metrics(h) for h in hk],
              'S_k': [hermitian_metrics(s) for s in sk] if sk is not None else None}
    if not all(item['passed'] for name in ('H_k', 'S_k') for item in (checks[name] or [])):
        raise ValueError('assembled non-Hermitian Bloch matrix')
    return hk, sk, checks


def solve_generalized(Hk, Sk):
    """Solve one H v = E S v; missing or nonpositive S is an error.

    Uses scipy.linalg.eigh on the checked, roundoff-symmetrized matrices.
    Also returns the Cholesky-whitened matrix for a consistent continuity
    bound and diagnostics computed against the ORIGINAL matrices.
    """
    if Sk is None:
        raise ValueError('missing overlap S; orthogonality has not been established')
    h, s = np.asarray(Hk, dtype=np.complex128), np.asarray(Sk, dtype=np.complex128)
    hm, sm = hermitian_metrics(h), hermitian_metrics(s)
    if h.shape != s.shape:
        raise ValueError('H/S dimensions differ')
    if not hm['passed'] or not sm['passed']:
        raise ValueError('non-Hermitian H or S')
    hc, sc = (h+h.conj().T)/2, (s+s.conj().T)/2
    minimum = float(linalg.eigvalsh(sc, subset_by_index=[0, 0], check_finite=False)[0])
    if minimum <= 0:
        raise ValueError(f'overlap S is not positive definite: lambda_min={minimum}')
    try:
        lower = linalg.cholesky(sc, lower=True, check_finite=False)
    except linalg.LinAlgError as error:
        raise ValueError('overlap S is not numerically positive definite') from error
    values, vectors = linalg.eigh(hc, sc, check_finite=False, driver='gvd')
    left = linalg.solve_triangular(lower, hc, lower=True, check_finite=False)
    whitened = linalg.solve_triangular(lower, left.conj().T, lower=True, check_finite=False).conj().T
    residual = h@vectors - (s@vectors)*values[None, :]
    norms = np.linalg.norm(vectors, axis=0)
    denominator = (linalg.norm(h) + np.abs(values)*linalg.norm(s))*norms
    backward = np.linalg.norm(residual, axis=0)/np.maximum(denominator, np.finfo(float).tiny)
    orthogonality = vectors.conj().T@s@vectors - np.eye(len(values))
    metrics = {'H': hm, 'S': sm, 'S_min_eigenvalue': minimum,
               'max_eigen_residual_abs': float(np.max(np.linalg.norm(residual, axis=0))),
               'max_normwise_backward_error_frobenius': float(np.max(backward)),
               'S_orthogonality_max_abs': float(np.max(np.abs(orthogonality))),
               'symmetrization_H_max_abs': hm['max_abs']/2,
               'symmetrization_S_max_abs': sm['max_abs']/2}
    return {'eigenvalues': values, 'eigenvectors': vectors, 'whitened': whitened, 'metrics': metrics}


def nominal_hexagonal_path(intervals=40):
    if not isinstance(intervals, int) or intervals <= 0:
        raise ValueError('intervals must be a positive integer')
    return np.concatenate([np.linspace(a, b, intervals, endpoint=False)
                           for a, b in zip(PATH_VERTICES[:-1], PATH_VERTICES[1:])] + [PATH_VERTICES[-1:]])


def _sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(4*1024*1024), b''):
            digest.update(block)
    return digest.hexdigest()


def load_validation_structure(root, material, structure_id):
    """Read only one original cache record, with per-member byte hashes."""
    graph_type = 'HwithM' if material == 'CrI3' else 'HSwithM'
    source = root/'datasets'/f'{material}-graph'/f'{material}-mag.train-{graph_type}.memory.npz'
    split = root/'checkpoints'/material/'capacity-scan-gaussian-n96/dataset_split.json'
    partition = json.loads(split.read_text())
    if structure_id not in partition['validate'] or structure_id in partition['train'] or structure_id in partition['test']:
        raise ValueError('structure is not exclusively in saved validation split')
    hashes = {}
    with zipfile.ZipFile(source) as archive:
        def read(name, object_metadata=False):
            payload = archive.read(name)
            hashes[name] = hashlib.sha256(payload).hexdigest()
            # Only the trusted, existing orbital-map metadata requires pickle.
            return np.load(io.BytesIO(payload), allow_pickle=object_metadata)
        ids = read('__info__:all_structure_id.npy')
        matched = np.flatnonzero(ids == structure_id)
        if len(matched) != 1:
            raise ValueError('structure ID is missing or ambiguous')
        index = int(matched[0])
        fields = ('structure_id', 'x', 'pos', 'lattice', 'edge_key', 'edge_index', 'edge_attr',
                  'shape_mask', 'mask', 'label', 'magmom')
        arrays = {name: read(f'{index}:{name}.npy') for name in fields}
        if str(arrays['structure_id'].item()) != structure_id:
            raise ValueError('record ID does not match index metadata')
        metadata = {name: read(f'__info__:{name}.npy', name == 'elements_orbital_map')
                    for name in ('elements_orbital_map', 'common_orbital_num', 'common_orbital_types', 'spinful', 'graph_type')}
        if not metadata['spinful'].item():
            raise ValueError('expected spinful dataset')
        if f'{index}:overlap.npy' in archive.namelist():
            arrays['overlap'] = read(f'{index}:overlap.npy')
    mapping = metadata['elements_orbital_map'].item()
    counts = np.array([sum(2*int(l)+1 for l in mapping[int(element)]) for element in arrays['x']], dtype=int)
    common = int(metadata['common_orbital_num'])
    hblocks = decode_graph_labels(arrays['label'], arrays['shape_mask'], arrays['edge_key'], counts, common)
    sblocks = decode_spatial_overlap(arrays['overlap'], arrays['edge_key'], counts, common) if 'overlap' in arrays else None
    keys, lat = arrays['edge_key'], arrays['lattice'].reshape(3, 3)
    if not np.array_equal(keys[:, 3:].T, arrays['edge_index']):
        raise ValueError('edge_key indices do not match edge_index')
    displacement = arrays['pos'][keys[:, 4]]-arrays['pos'][keys[:, 3]]+keys[:, :3]@lat
    geometry_error = float(np.max(np.abs(displacement-arrays['edge_attr'][:, 1:])))
    distance_error = float(np.max(np.abs(np.linalg.norm(displacement, axis=1)-arrays['edge_attr'][:, 0])))
    if max(geometry_error, distance_error) > 1e-8:
        raise ValueError('edge translation geometry mismatch')
    stat = source.stat()
    provenance = {'material': material, 'structure_id': structure_id, 'source_index': index,
                  'cache_path': str(source), 'cache_resolved_path': str(source.resolve()),
                  'cache_size_bytes': stat.st_size, 'cache_mtime_ns': stat.st_mtime_ns,
                  'cache_sha256': _sha256_file(source),
                  'member_sha256': hashes, 'split_path': str(split), 'split_sha256': _sha256_file(split),
                  'partition': 'validate', 'orbital_map': {str(k): v for k, v in mapping.items()},
                  'common_orbital_types': metadata['common_orbital_types'].tolist(),
                  'spatial_counts': counts.tolist(), 'spinful_dimension': int(2*counts.sum()),
                  'lattice_rows': lat.tolist(), 'overlap_present': sblocks is not None,
                  'geometry_max_abs': geometry_error, 'distance_max_abs': distance_error,
                  'source_field_shapes_dtypes': {k: {'shape': list(v.shape), 'dtype': str(v.dtype)} for k, v in arrays.items()},
                  'energy_unit': '未知', 'DFT_parameters': '未知', 'DFT_reference_bands': '未知',
                  'CrI3_orthogonalization': '未知' if material == 'CrI3' else None}
    return arrays, counts, hblocks, sblocks, provenance


def validate_material(root, output, material, structure_id):
    arrays, counts, hblocks, sblocks, provenance = load_validation_structure(root, material, structure_id)
    directory = output/material
    directory.mkdir(exist_ok=True)
    (directory/'provenance.json').write_text(json.dumps(provenance, ensure_ascii=False, indent=2)+'\n')
    points = nominal_hexagonal_path(40)
    reciprocal = 2*np.pi*np.linalg.inv(arrays['lattice'].reshape(3, 3)).T
    distances = np.r_[0, np.cumsum(np.linalg.norm(np.diff(points@reciprocal, axis=0), axis=1))]
    eigenvalues, rows, previous, pair_checks = [], [], None, None
    step_bounds, coarse_bounds = [], []
    for index, k in enumerate(points):
        hk, sk, checks = assemble_bloch(hblocks, arrays['edge_key'], counts, arrays['lattice'], k, sblocks)
        if pair_checks is None:
            pair_checks = {name: checks[name] for name in ('H_real_space', 'S_real_space')}
        row = {'index': index, 'kx_fractional': float(k[0]), 'ky_fractional': float(k[1]), 'kz_fractional': float(k[2]),
               'distance_inverse_lattice_unit': float(distances[index]),
               'H_hermitian_max_abs': checks['H_k'][0]['max_abs'],
               'H_hermitian_relative_frobenius': checks['H_k'][0]['relative_frobenius']}
        if sk is not None:
            solved = solve_generalized(hk[0], sk[0])
            metrics = solved['metrics']
            row.update({name: metrics[name] for name in ('S_min_eigenvalue', 'max_eigen_residual_abs',
                        'max_normwise_backward_error_frobenius', 'S_orthogonality_max_abs')})
            row['S_hermitian_max_abs'] = checks['S_k'][0]['max_abs']
            row['S_hermitian_relative_frobenius'] = checks['S_k'][0]['relative_frobenius']
            values = solved['eigenvalues']
            eigenvalues.append(values)
            whitened = solved['whitened']
            if previous is not None:
                bound = float(linalg.norm(whitened-previous))
                change = float(np.max(np.abs(values-eigenvalues[-2])))
                step_bounds.append(bound)
                row.update({'adjacent_max_band_change': change, 'whitened_frobenius_bound': bound})
                if change > bound + 1e-8*max(1., float(np.max(np.abs(values)))):
                    raise ValueError('adjacent band change violates whitened Weyl bound')
            else:
                row.update({'adjacent_max_band_change': 0., 'whitened_frobenius_bound': 0.})
            if index % 2 == 0:
                if index:
                    coarse_bounds.append(float(linalg.norm(whitened-previous_coarse)))
                previous_coarse = whitened.copy()
            previous = whitened
            if index == 0:
                np.savez_compressed(directory/'gamma.npz', Hk=hk[0], Sk=sk[0], eigenvalues=values,
                                    eigenvectors=solved['eigenvectors'], k_fractional=k)
        elif index == 0:
            np.savez_compressed(directory/'gamma.npz', Hk=hk[0], k_fractional=k)
        rows.append(row)
        if index % 10 == 0 or index == len(points)-1:
            print(f'{material}: {index+1}/{len(points)} CPU k-points checked', flush=True)
    with (directory/'k_checks.csv').open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary = {'material': material, 'structure_id': structure_id, 'nk_fine': len(points), 'nk_coarse': len(points[::2]),
               'dimension': int(2*counts.sum()), 'H_real_space': pair_checks['H_real_space'], 'S_real_space': pair_checks['S_real_space'],
               'max_H_hermitian_abs': max(row['H_hermitian_max_abs'] for row in rows),
               'max_H_hermitian_relative_frobenius': max(row['H_hermitian_relative_frobenius'] for row in rows),
               'reference_agreement': '未知', 'status': 'blocked_missing_S' if sblocks is None else 'numerically_verified',
               'continuity': '未知：缺少 S，未求物理能带' if sblocks is None else {}}
    if sblocks is not None:
        bands = np.asarray(eigenvalues)
        changes = np.max(np.abs(np.diff(bands, axis=0)), axis=1)
        coarse_changes = np.max(np.abs(np.diff(bands[::2], axis=0)), axis=1)
        fine_max, coarse_max = float(changes.max()), float(coarse_changes.max())
        summary.update({'max_S_hermitian_abs': max(row['S_hermitian_max_abs'] for row in rows),
                        'min_S_eigenvalue': min(row['S_min_eigenvalue'] for row in rows),
                        'max_eigen_residual_abs': max(row['max_eigen_residual_abs'] for row in rows),
                        'max_normwise_backward_error_frobenius': max(row['max_normwise_backward_error_frobenius'] for row in rows),
                        'max_S_orthogonality_abs': max(row['S_orthogonality_max_abs'] for row in rows),
                        'gamma_energy_range_native_unit': [float(bands[0, 0]), float(bands[0, -1])],
                        'gamma_closure_max_band_error': float(np.max(np.abs(bands[0]-bands[-1])))})
        summary['continuity'] = {'fine_max_adjacent_band_change': fine_max, 'coarse_max_adjacent_band_change': coarse_max,
                                 'fine_to_coarse_max_ratio': fine_max/coarse_max if coarse_max else None,
                                 'fine_max_whitened_frobenius_bound': max(step_bounds),
                                 'coarse_max_whitened_frobenius_bound': max(coarse_bounds),
                                 'all_fine_and_coarse_Weyl_bounds_pass': bool(np.all(coarse_changes <= np.asarray(coarse_bounds)+1e-8*np.max(np.abs(bands)))),
                                 'max_step_reduced_after_refinement': fine_max < coarse_max}
        if (summary['max_normwise_backward_error_frobenius'] > 1e-8 or summary['max_S_orthogonality_abs'] > 1e-6 or
                not summary['continuity']['all_fine_and_coarse_Weyl_bounds_pass'] or
                not summary['continuity']['max_step_reduced_after_refinement']):
            raise ValueError('generalized eigenproblem/continuity acceptance check failed')
        np.savez_compressed(directory/'bands.npz', k_fractional=points, k_cartesian_inverse_lattice_unit=points@reciprocal,
                            distance_inverse_lattice_unit=distances, eigenvalues=bands,
                            coarse_indices=np.arange(0, len(points), 2), vertex_indices=np.array([0, 40, 80, 120]))
        _plot_bands(directory, material, structure_id, distances, bands)
    else:
        np.savez_compressed(directory/'path.npz', k_fractional=points, distance_inverse_lattice_unit=distances)
    (directory/'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2)+'\n')
    return summary


def _plot_bands(directory, material, structure_id, distances, bands):
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt
    figure, ax = plt.subplots(figsize=(9, 6))
    ax.plot(distances, bands, color='#245a9e', linewidth=.25, alpha=.6)
    ticks = distances[[0, 40, 80, 120]]
    ax.set_xticks(ticks, [r'$\Gamma$', 'M', 'K', r'$\Gamma$'])
    for tick in ticks:
        ax.axvline(tick, color='gray', linewidth=.5)
    ax.set_xlim(distances[0], distances[-1])
    ax.set_ylabel('Eigenvalue (native H units; energy unit unknown)')
    ax.set_title(f'{material} validation {structure_id}: DFT-label H + cached S\nNominal supercell hexagonal path; no Fermi-level shift')
    figure.tight_layout()
    figure.savefig(directory/'bands.png', dpi=200)
    figure.savefig(directory/'bands.svg')
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=ROOT)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    # No JAX/model import or scheduler invocation. Set guards even though the
    # actual linear algebra is exclusively NumPy/SciPy CPU BLAS/LAPACK.
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    os.environ['JAX_PLATFORMS'] = 'cpu'
    output = args.output or args.root/'experiments/physical-consistency'
    output.mkdir(parents=True, exist_ok=True)
    for material, sid in (('CrI3', '74_9'), ('NiBr2', '181')):
        summary = validate_material(args.root, output, material, sid)
        print(json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
