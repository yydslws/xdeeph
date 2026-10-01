# Directional response block metadata

Directional response decomposition is optional for legacy packed HDF5 files and
required for new evaluation outputs that claim orbital/spin detail.  Metadata
must be explicit; the scorer must never infer labels from matrix dimensions.

For each packed Hamiltonian HDF5 file, add one dataset per edge in
`atom_pairs` order:

- `block_type`: `onsite` or `hopping`.
- `atom_indices`: the source and target atom indices for the block.

- `orbital_pair`: UTF-8 labels such as `d_xy->p_x` (or a two-column integer
  orbital index array with a documented `orbital_labels` table).
- `spin_block`: UTF-8 labels such as `up->up`, `up->down`, `down->up`, or
  `down->down`.

The arrays must have length equal to `len(atom_pairs)`, use the same ordering
as `entries`/`chunk_boundaries`, and be present in every directional sample of
one evaluation.  A manifest may instead provide a stable sidecar JSON with the
same fields and an `atom_pairs_digest` matching the graph cache.

When any required field is absent or inconsistent, the evaluation records
`status=unavailable` for that decomposition and still reports full, onsite, and
hopping response.  This is the required behavior for all migrated historical
models.
