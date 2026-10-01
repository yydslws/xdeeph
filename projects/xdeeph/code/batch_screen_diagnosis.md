# CrI3 Batch-Screen Dry-Run Diagnosis

## Conclusion

**Root cause: a DeepH-pack/PyArmor runtime ABI failure, not a cache schema,
inference TOML, batch size, GPU-memory, or model-forward failure.**

Job `13169` fails before `deeph` parses its subcommand or TOML. The first real
exception is the dynamic loader failure while importing the encrypted package:

```text
ImportError: .../deepx/pyarmor_runtime_015018/pyarmor_runtime.so:
undefined symbol: PyLongWriter_Discard
```

No code has read `inputs_dir`, opened either NPZ cache, validated the inference
configuration, built a DataLoader, loaded a checkpoint, compiled JAX, allocated
GPU memory, or run a forward pass. The same exception is reproduced by
`deeph --help` and every 1/2/3/4-graph dry-run.

The prior successful one-graph result was produced before the current package
replacement: `pyarmor_runtime.so` and its infer-schema file have modification
time `2026-09-24 10:58:56 +0800`, while the existing single-state baseline HDF5
output was written at `09:44:54`. Thus it does not establish that the current
CLI can parse a one-graph input.

No existing smoothness protocol, training code, checkpoint, shared cache, or
encrypted package was modified during this diagnosis.

## Job 13169 Traceback

`logs/slurm-13169.err` has nine traceback lines. The first exception is also
the only exception raised by the `deeph` child process:

```text
Traceback (most recent call last):
  File "/home/lws/software/env/DeepH-pack/bin/deeph", line 4, in <module>
    from deepx.X8IIF8ORPWfPWnp47.XS8nEgrhSGPplaf8A import cli
  File ".../site-packages/deepx/__init__.py", line 2, in <module>
    from .pyarmor_runtime_015018 import __pyarmor__
  File ".../deepx/pyarmor_runtime_015018/__init__.py", line 2, in <module>
    from .pyarmor_runtime import __pyarmor__
ImportError: .../deepx/pyarmor_runtime_015018/pyarmor_runtime.so:
undefined symbol: PyLongWriter_Discard
```

The final `batch inference failed: Command [...] returned non-zero exit status
1` is only the wrapper error from `run_batch_infer.py`.

`readelf -Ws pyarmor_runtime.so` reports `UND PyLongWriter_Discard`. The CLI
uses `/share/uv-python/cpython-3.12.12-linux-x86_64-gnu/bin/python3.12`.
Package metadata identifies `deepx-pack 1.3.2` and declares
`Requires-Python: ==3.12.12`. The unresolved CPython symbol nevertheless proves
this encrypted runtime binary cannot load in the interpreter process that starts
`deeph`.

## Cache Schema Comparison

| Input | Path | Graphs |
| --- | --- | ---: |
| Known single state | `CrI3/smoothness/inputs/baseline_a/graph/CrI3-smoothness.infer-HwithM.memory.npz` | 1 |
| Screen batch | `CrI3/smoothness/batch_screen/inputs/screen/graph/CrI3-smooth-batch.infer-HwithM.memory.npz` | 15 |

Both archives contain exactly the same top-level metadata keys:

```text
__num_graphs__.npy
__info__:all_structure_id.npy, common_fitting_num.npy,
common_fitting_types.npy, common_orbital_num.npy, common_orbital_types.npy,
dataset_name.npy, dtype.npy, edge_num_list.npy, elements_fitting_map.npy,
elements_orbital_map.npy, graph_type.npy, magmom_mean.npy, magmom_std.npy,
node_num_list.npy, spinful.npy, structure_num.npy
```

Both use the same indexed record layout, `i:<field>.npy`, with exactly these
fields:

```text
edge_attr, edge_index, edge_key, label, lattice, magmom, mask,
pos, shape_mask, structure_id, x
```

There are no stored `ptr`, `batch`, or runtime `graph_index` keys in either
cache. Graph boundaries are represented by `__num_graphs__`, `node_num_list`,
`edge_num_list`, and `all_structure_id`; the `by_structure` DataLoader creates
its runtime batch representation. `atom_pairs` is likewise not an NPZ input
field: it is an HDF5 output field. The legacy one-state output has
`atom_pairs: int64 (1016, 5)` and exactly equals the input `edge_key`. There is
no batch HDF5 output because the CLI fails before output generation.

### Metadata

All scalar metadata dtypes/shapes match. The expected graph-count differences
are:

| Key | Single | Batch | Meaning |
| --- | --- | --- | --- |
| `__num_graphs__`, `structure_num` | `int64 () = 1` | `int64 () = 15` | record count |
| `node_num_list` | `int64 (1,)` | `int64 (15,)`, all 32 | graph boundaries |
| `edge_num_list` | `int64 (1,)` | `int64 (15,)`, all 1016 | graph boundaries |
| `all_structure_id` | `<U5 (1,)` | `<U43 (15,)` | unique output metadata IDs |
| `dataset_name` | `<U8 ()` | `<U8 ()` | distinct equal-length names |
| `magmom_mean/std` | `float64 ()` | `float64 ()` | identical saved statistics |
| fitting/orbital maps | same object/scalar arrays | same object/scalar arrays | copied verbatim |

For record 0 (`baseline_a`), every model-relevant tensor is bytewise equal.
Only the expected metadata `structure_id` differs: `63_10` versus
`63_10__baseline_a`.

| Field | dtype | shape | Record-0 equal |
| --- | --- | --- | --- |
| `x` | `int64` | `(32,)` | yes |
| `pos` | `float64` | `(32, 3)` | yes |
| `lattice` | `float64` | `(1, 3, 3)` | yes |
| `edge_index` | `int64` | `(2, 1016)` | yes |
| `edge_attr` | `float64` | `(1016, 4)` | yes |
| `edge_key` | `int64` | `(1016, 5)` | yes |
| `label` | `complex64` | `(1016, 1444)` | yes |
| `mask`, `shape_mask` | `bool` | `(1016, 1444)` | yes |
| `magmom` | `float32` | `(32, 4)` | yes for baseline |

All 15 records have the same tensor dtypes/shapes. For perturbations, only
Cr atom 0's `magmom[0, 1:]` differs. Coordinates, lattice, species, graph
topology, labels, `mask`, and `shape_mask` remain equal to the source graph.

## Infer Configuration And Interface

The plaintext installed `CONFIG_INFER_VALID.toml` explicitly accepts:

```toml
[data.dataloader]
sampler_type = ["by_structure", "by_edge", "by_edge_with_triad", "by_structure_by_grid_infer"]
batch_size = "--INT--"
multi_way_jit_num = "--INT--"
```

It has no `batch_size = 1` validation constraint and no one-graph restriction.
The default `batch_size = 1` is only a default. Relative to the single-state
baseline TOML, the screen config changes only `inputs_dir`, `outputs_dir`,
`dataset_name`, `batch_size` (`1` to `15`), and its informational `note`.
It retains `storage_type = "memory"`, `graph_type = "HwithM"`,
`sampler_type = "by_structure"`, checkpoint selection, and normal output mode.

The implementation itself is PyArmor encrypted, and the root import failure
prevents an executed CLI/config-validation test. Therefore the schema is strong
evidence that multi-record inference is intended, but runtime confirmation must
wait for a package that can import. There is no evidence of a schema defect,
invalid TOML, or an infer-CLI one-graph limitation.

## Incremental Dry-Run

Job `13171` ran on `qdd10nb24a10g1`. It built isolated exact-format subsets of
the screen cache and invoked only `deeph infer --dry-run`.

| Graphs | Nodes | Edges | Exit | Result |
| ---: | ---: | ---: | ---: | --- |
| 1 | 32 | 1,016 | 1 | same PyArmor import error |
| 2 | 64 | 2,032 | 1 | same PyArmor import error |
| 3 | 96 | 3,048 | 1 | same PyArmor import error |
| 4 | 128 | 4,064 | 1 | same PyArmor import error |

The captured `stderr` strings are identical. Each subset passed structural
audit: metadata count/list lengths match its graph count and record 0 is raw
byte-equal to screen record 0. The first failure is **one graph**, before cache
inspection, so no 2/3/4/15-graph threshold exists in the observed failure.

## Classification And Minimal Resolution

| Candidate | Finding |
| --- | --- |
| Cache schema | ruled out by key/field/dtype/shape comparison and subset audits |
| Batch configuration | no invalid value found; schema permits `by_structure` and integer `batch_size` |
| Infer CLI multi-graph limit | no evidence; no CLI code executes |
| GPU/model computation | excluded; failure precedes TOML, data, checkpoint, JIT, and forward |
| Current package runtime | root cause: unresolved PyArmor extension symbol at import |

The minimal resolution is operational: restore a DeepH-pack environment revision
that could import before `2026-09-24 10:58:56`, or provide a PyArmor runtime
binary built for the launching CPython 3.12.12 process. This is an environment
owner action, not a smoothness-protocol change. Before rerunning batch screen,
the repaired environment must pass:

```bash
deeph --help
deeph infer --dry-run <existing one-graph baseline TOML>
```

Then repeat the already-prepared 1/2/3/4 tests and finally the unchanged
15-graph screen.

## One Model Load For 15 States

**Preferred approach B is viable in design and is the minimum path after the
import repair.** The existing cache is multi-record, all 15 records have equal
node/edge shapes, and the allowed `by_structure, batch_size = 15` interface
can load the checkpoint once and reuse compatible JIT compilation. The required
post-repair acceptance is: log `Infer size: 15`, 15 distinct per-state HDF5
outputs, HDF5 `atom_pairs == edge_key`, valid packed masks/chunks, and batch
baseline agreement with legacy single-state H at the established fp32 noise
scale.

Alternative A, a custom Python sequential-forward loop with one checkpoint
load, is not the minimal fix. The encrypted installation exposes no usable
public loader/forward/output API to inspect, and it would fail at the same
PyArmor import boundary. It requires an editable, pinned DeepH-pack source
checkout and is justified only if the repaired CLI is proven unable to emit
per-structure outputs for a multi-graph cache.

## Artifacts

- `CrI3/smoothness/batch_screen/logs/slurm-13169.err`: original traceback.
- `CrI3/smoothness/batch_screen/diagnosis/incremental_dry_run.json`: 1--4
  captured dry-run results.
- `CrI3/smoothness/batch_screen/logs/diagnosis-13171.out`: incremental job log.
- `CrI3/smoothness/batch_screen/diagnose_incremental_dry_run.py`: isolated
  reproducible diagnostic; it does not change the protocol.
