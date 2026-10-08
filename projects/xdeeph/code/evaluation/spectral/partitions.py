"""Canonical edge and valid-element masks, without h5py or inference imports."""

import numpy as np

PRIMARY_PARTITION = "near-target"


def partition_masks(edge_index, edge_attr, edge_key, target_index, shape_mask, *, tolerance=1e-5):
    """Return boolean masks shaped like shape_mask (edges, matrix positions).

    target_index uses the same atom indexing as edge_index. Periodic self edges
    with nonzero radius are hopping, not onsite. No distance cutoff is imposed
    on near-target beyond the graph's existing edge selection.
    """
    index, attr, keys, valid = map(np.asarray, (edge_index, edge_attr, edge_key, shape_mask))
    n = len(keys) if keys.ndim else 0
    if keys.shape != (n, 5) or keys.dtype.kind not in "iu" or index.shape != (2, n) or index.dtype.kind not in "iu" or np.any(index < 0):
        raise ValueError("expected integer edge_key (edges, 5) and edge_index (2, edges)")
    if attr.ndim != 2 or attr.shape[0] != n or attr.shape[1] < 1 or attr.dtype.kind not in "iuf" or not np.all(np.isfinite(attr)) or np.any(attr[:, 0] < 0):
        raise ValueError("edge_attr must have finite nonnegative radii")
    if valid.ndim != 2 or valid.shape[0] != n or valid.dtype.kind not in "biuf" or not np.all((valid == 0) | (valid == 1)):
        raise ValueError("shape_mask must be a binary (edges, positions) array")
    if isinstance(target_index, (bool, np.bool_)) or not isinstance(target_index, (int, np.integer)) or target_index < 0:
        raise ValueError("target_index must be a nonnegative integer")
    if not np.isfinite(tolerance) or tolerance < 0:
        raise ValueError("tolerance must be finite and nonnegative")
    tuples = [tuple(int(v) for v in row) for row in keys]
    known = set(tuples)
    if len(known) != n:
        raise ValueError("duplicate edge keys")
    canonical = np.zeros(n, dtype=bool)
    for i, key in enumerate(tuples):
        reverse = (-key[0], -key[1], -key[2], key[4], key[3])
        if reverse not in known:
            raise ValueError(f"missing reverse edge for {key}")
        canonical[i] = key <= reverse
    onsite = canonical & (index[0] == index[1]) & (attr[:, 0] <= tolerance)
    near = canonical & ((index[0] == target_index) | (index[1] == target_index))
    valid = valid.astype(bool)
    return {name: mask[:, None] & valid for name, mask in {
        "full": canonical, "onsite": onsite, "hopping": canonical & ~onsite,
        PRIMARY_PARTITION: near,
    }.items()}
