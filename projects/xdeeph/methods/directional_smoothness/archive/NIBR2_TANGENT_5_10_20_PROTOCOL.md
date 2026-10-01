# NiBr2 5/10/20 Degree Tangent Protocol

The `magnetic-smoothness-20260929-tangent-5-10-20` campaign uses fixed
constant-magnitude tangent rotations of 5, 10, and 20 degrees. Radial
perturbations retain the standard `0.1, 0.25, 0.5 * sigma_m` steps.

The four validation structures are pinned from the completed shared
`wide-lr-2p5e-4-long` dataset split, rather than inferred from the migrated
baseline directory.

The original graph cache is read once from the existing `/small_file` data
location while preparing inputs. Both generated inference caches reside under
the campaign root on `/share`; Slurm inference jobs do not read `/home`.

Each model is evaluated on four validation structures with two tangent
directions and three identical zero-input repeats. `SE_tangent` remains the
mean cubic Taylor residual over the eight full-canonical tangent checks. A
point is reliable when its SNR is at least 10; ranking requires at least seven
of eight reliable tangent points.

The older `magnetic-smoothness-20260928-new-trains` NiBr2 campaign used the
implicit chord-length defaults and is retained only as superseded history.

All future NiBr2 smoothness input generation defaults to this angle triplet.
Attempts to request a different NiBr2 tangent window fail before caches or
Slurm jobs are created.
