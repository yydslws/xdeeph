# xDeepH Architecture Report

## Scope and Evidence

This report is a read-only architecture audit of the active xDeepH experiments on papp. It does not modify training code, checkpoints, graph caches, data, or environment settings.

| Item | Verified location / evidence |
| --- | --- |
| Experiment workspace | `/home/lws/workdir/xDeepH` |
| Active materials | `CrI3` and `NiBr2` |
| Installed implementation | `/home/lws/software/env/DeepH-pack` |
| Package and version | `deepx-pack 1.3.2`, from `deepx_pack-1.3.2.dist-info/METADATA` |
| CLI entry point | `/home/lws/software/env/DeepH-pack/bin/deeph` -> `deepx.XKC8nhxE7zZj0naag.X1bZ6aA0XzwQxRqYm.cli` |
| Train / infer commands | `deeph train CONFIG` and `deeph infer CONFIG` |
| CrI3 active configuration | `/home/lws/workdir/xDeepH/CrI3/runs/irreps-wide-add-l6-blocks-5-batch-4-long/config.toml` |
| NiBr2 active configuration | `/home/lws/workdir/xDeepH/NiBr2/runs/irreps-wide-add-l6-blocks-2-batch-2-lr-2p5e-4-long/config.toml` |

The installed `deepx` Python modules are PyArmor-encrypted and have obfuscated filenames. The package metadata provides the canonical source layout, but it cannot be mapped line-by-line to readable installed implementation code. Assertions below are therefore labeled as either direct graph/checkpoint evidence, configuration evidence, or documented package structure.

## Version and Code Structure

The implementation is **DeepH-pack/deepx 1.3.2**, the JAX/Flax successor family of DeepH. It is not the legacy PyTorch DeepH-E3 code path. The active network is `xeagle-H`, an SO(3)/SO(2) equivariant node-and-edge architecture with a magnetism-specific tail.

The documented canonical layout from package metadata is:

| Responsibility | Canonical logical path | Server-resident evidence |
| --- | --- | --- |
| CLI main entry | `deepx/_command/_cli.py` | obfuscated CLI module imported by `/bin/deeph` |
| Train command / pipeline | `deepx/_command/train.py`, `deepx/pipeline/train/`, `deepx/process/train/` | `deeph train config.toml` in each `submit.sh` |
| Infer command / pipeline | `deepx/_command/infer.py`, `deepx/pipeline/infer.py`, `deepx/process/infer/` | `deeph infer [CONFIG]` CLI help |
| Graph building / reading | `deepx/data/graph_builder.py`, `graphset.py`, `dataloader.py` | graph NPZ and training log messages |
| Model registry and construction | `deepx/model/_registry.py`, `_recipe.py`, `network/eagle/` | checkpoint module tree under `nn_main_net` |
| Hamiltonian output processing | `deepx/model/physics/hamiltonian/`, `deepx/data/graph_unpacker.py` | complex H labels, masks, and spinful metadata |
| Loss | `deepx/control/loss/` | `[process.train.loss] type = "mae"` and training log |
| Config defaults and validation | `deepx/utils/config.py` | actual encrypted-package resources `deepx/XRIhFbLq7xRV3ndRE/CONFIG_*` |

### Input-to-output call chain

```mermaid
flowchart TD
  D["DFT structure input\nlattice, species x, positions pos, magnetic moment"] --> G["GraphBuilder\nHwithM or HSwithM graph"]
  G --> T["GraphSet and DataLoader\nnode/edge tensors and masks"]
  T --> E["xeagle-H SO(3) embedding\nspecies, node, edge, radial geometry"]
  E --> B["Repeated SO(3)/SO(2) node + edge blocks\nCrI3: 5; NiBr2: 2"]
  B --> M["nn_mag_tail\nlocal magnetic blocks, node MP, exchange tensor product"]
  M --> O["Hamiltonian head\ncomplex spin-orbital H_ij blocks"]
  O --> U["Graph unpacker / infer output\nonsite and hopping blocks"]
```

The training path is `deeph train config.toml -> configuration parser -> GraphBuilder -> ModelBuilder -> DataLoaderBuilder -> Trainer -> MAE loss/checkpoint`. The inference path is `deeph infer infer.toml -> configuration parser -> GraphBuilder -> ModelBuilder(load checkpoint) -> infer DataLoader -> Inferencer -> graph unpacker/output`.

## Atomic Structure and Neighbor Graph

### Serialized graph inputs

The NiBr2 graph cache is a symlinked, prebuilt graph file:

`/home/lws/workdir/xDeepH/NiBr2/graph/NiBr2-mag.train-HSwithM.memory.npz`

Its actual storage target is `/data/home/deeph/work/xDeepH/NiBr2/graph`. The graph contains 500 structures. Direct NPY-header inspection of sample 0 gives:

| Field | Shape / dtype | Role supported by evidence |
| --- | --- | --- |
| `x` | `(N,)`, `int64` | atomic number / species; sample has Ni=28 and Br=35 |
| `pos` | `(N, 3)`, `float64` | Cartesian atomic coordinates |
| `lattice` | per-structure lattice tensor | periodic cell input |
| `edge_index` | `(2, E)`, `int64` | directed source/target atom indices |
| `edge_attr` | `(E, 4)`, `float64` | first component is distance; remaining three are relative Cartesian components, verified by `r = sqrt(dx^2 + dy^2 + dz^2)` on sampled rows |
| `edge_key` | `(E, 5)`, `int64` | edge identity / periodic bookkeeping used for reconstruction |
| `label` | `(E, 1444)`, `complex64` | flattened H labels |
| `shape_mask`, `mask` | `(E, 1444)`, `bool` | valid physical block entries and loss/output masking |
| `overlap` | `(E, 361)`, `float32` | available in `HSwithM` data |
| `magmom` | `(N, 4)`, `float32` | per-atom magnetic input |

For sample 0, `N=27`, `E=1053`. It has 27 zero-distance self-edges where source and target indices are identical. These are the onsite H blocks. All nonzero-distance edges are hopping blocks, including periodic images represented by graph edge bookkeeping.

### Cutoff and radial geometry

Both active configs set:

```toml
[model.advanced]
gaussian_basis_rmax = 7.2
```

This is the configured Gaussian radial-basis range. It must not be reported as a hard graph-neighbor cutoff: sample graph edges include distances up to approximately `7.4031`. No separate hard neighbor-cutoff setting is exposed in the active user TOML or the readable default/validation TOML. The exact GraphBuilder cutoff code location is obscured in the installed package.

## Magnetic Moment Data Flow

### Input representation

`magmom` is **not** a scalar-only input and not a direct Cartesian `(mx, my, mz)` tensor. Direct cache inspection finds four float32 values per atom. The stored values and the graph metadata are consistent with the following serialized representation:

```text
[magnetic-site flag, magnitude |m|, polar angle theta_deg, azimuthal angle phi_deg]
```

For NiBr2 sample 0, Ni rows have flag `1` and magnitudes near `1.38`, while Br rows have flag `0` and smaller magnitudes. The last two fields span angular ranges in degrees. The package cache also stores:

```text
magmom_mean = 1.3832965257432726
magmom_std  = 0.0014778985636443797
```

for NiBr2. The checkpoint `variables.json` persists these two values. This is direct evidence that the magnitude is standardized using dataset statistics. Because the source is encrypted, the exact code statement for angle preprocessing and the formal field names cannot be read; the semantic interpretation above is supported by the serialized values, not by an accessible source identifier.

The CrI3 and NiBr2 graph types are respectively `HwithM` and `HSwithM`. The latter retains overlap data; both pass `magmom` alongside structure/edge inputs into the magnetic model path.

### Network entry and fusion

Checkpoint metadata verifies this hierarchy under `nn_main_net`:

```text
nn_so3_embed
  - nn_scalar_species_embedding
  - nn_so3_node_embedding
  - nn_so3_edge_embedding
nn_so3_blocks
nn_node_so3_layernorm
nn_edge_so3_layernorm
nn_mag_tail
  - nn_loc_mag_blocks
  - nn_node_mp_blocks
  - nn_exchange_tp
  - nn_nbr_weight
  - nn_onsite_mag
  - lin_edge / lin_edge_prev
```

Therefore magnetic moments enter a **separate magnetic tail**, rather than being only appended to the raw species feature. The tail has local magnetic message-passing blocks, a neighbor weighting path, an exchange tensor product (`nn_exchange_tp`), and separate onsite-magnetism handling before the Hamiltonian output. The exact arithmetic at the fusion point is unavailable in readable form, but the checkpoint parameter tree proves the branch exists and is trained jointly with the main SO(3) branch.

## Active Network Architecture

| Setting | CrI3 active run | NiBr2 active run |
| --- | ---: | ---: |
| Graph type | `HwithM` | `HSwithM` |
| Model type | `xeagle-H` | `xeagle-H` |
| Main `nn_so3_blocks` | 5 | 2 |
| Node updates | 5, one within each main block | 2, one within each main block |
| Edge updates | 5, one within each main block | 2, one within each main block |
| `nn_loc_mag_blocks` | 3 | 3 |
| `nn_node_mp_blocks` in magnetic tail | 3 | 3 |
| Attention heads | 2 | 2 |
| Feature irreps | `96x0e+72x1e+24x2e+12x3e+12x4e+6x5e+2x6e` | same |
| Maximum angular order | `l_max=6` | `l_max=6` |
| Time reversal | enabled | enabled |
| Precision | fp32 | fp32 |
| Gaussian basis range | 7.2 | 7.2 |

`xeagle-H` is the DeepH-pack Eagle-family node-and-edge SO(2)-attention/SO(3)-equivariant architecture, extended with the verified magnetism tail. The documented package structure identifies `model/network/eagle/` and `_common/` as the logical locations for SO(2), SO(3), tensor-product, and spherical-harmonic operations. The checkpoint names `nn_so3_*`, `nn_so2_*`, and `nn_exchange_tp` verify the corresponding trained modules. The encrypted distribution prevents a source-level line reference for an individual spherical-harmonics call.

Normalization is explicit in the trained parameter tree as `nn_node_so3_layernorm` and `nn_edge_so3_layernorm`. Magnetic-magnitude standardization is recorded in the graph metadata and model variables as described above.

## Hamiltonian Output and Loss

### H block format

The output is a sparse edge-list representation of a **complex, spin-orbital Hamiltonian**, not one already assembled dense global matrix. Each directed graph edge has one flattened H block:

```text
H_edge: label[e, :] complex64
label shape: (E, 1444) = (E, 38 * 38)
```

The maximum 38-spin-orbital basis comes from 19 common orbital channels multiplied by two spin channels. The orbital maps are:

```text
Ni: [0, 0, 0, 1, 1, 2]       -> 14 spatial orbitals -> 28 spin orbitals
Br: [0, 0, 0, 1, 1, 2, 2]    -> 19 spatial orbitals -> 38 spin orbitals
Cr: [0, 0, 0, 1, 1, 2]       -> 14 spatial orbitals -> 28 spin orbitals
I:  [0, 0, 0, 1, 1, 2, 2]    -> 19 spatial orbitals -> 38 spin orbitals
```

Consequently the physical, unpadded block sizes are 28x28 for transition-metal/transition-metal pairs, 28x38 or 38x28 for mixed pairs, and 38x38 for halogen/halogen pairs. `shape_mask` removes padded basis entries; `mask` is the training/evaluation validity mask. The sample mask counts `784`, `1064`, and `1444` match these dimensions exactly.

Onsite blocks are the zero-displacement self-edges. Hopping blocks are nonzero-displacement directed edges. The logical Hamiltonian output and reconstruction locations are `deepx/model/physics/hamiltonian/` and `deepx/data/graph_unpacker.py`; their installed implementation files are encrypted.

### Loss and MAE

Both active configs use:

```toml
[process.train.loss]
type = "mae"
```

The NiBr2 `deepx.log` confirms `[loss] Using loss type: mae` and logs `Train-Loss` and `Val-Loss` each epoch. The package documents `deepx/control/loss/` as the loss implementation location. The precise masked-H MAE expression cannot be source-inspected in this encrypted wheel, but configuration, graph masks, and runtime logs establish that MAE is the active Hamiltonian training metric.

## Hamiltonian Smoothness Evaluation

### Recommended minimal approach: repeated inference

For a fixed structure `R`, prepare a series of magnetic states `m_k`, run inference independently, and compare the corresponding masked H outputs:

```text
S_H(m_a, m_b) = || M o (H(m_a) - H(m_b)) ||_F / || m_a - m_b ||_2
```

Use the same edge ordering, `shape_mask`, and `mask` for each member of a sweep. For the denominator, convert each stored `(magnitude, theta_deg, phi_deg)` to a physical Cartesian 3-vector before taking the atomwise L2 norm; keep the magnetic-site flag fixed. This avoids measuring a coordinate artifact of angular parameterization. Count directed Hermitian edge pairs consistently, or reconstruct the global Hermitian H once per state and compare only a canonical edge set.

The existing CLI can be reused:

```bash
deeph infer infer.toml
```

A future per-material `infer.toml` needs, at minimum:

```toml
[data]
inputs_dir = "PATH_TO_MUTABLE_INPUTS"
outputs_dir = "PATH_TO_SMOOTHNESS_OUTPUT"

[data.graph]
dataset_name = "..."
graph_type = "HwithM" # CrI3, or "HSwithM" for NiBr2

[model]
model_dir = "PATH_TO_TRAIN_OUTPUT/model"
load_model_type = "best"
load_model_epoch = -1

[process.infer]
output_into = "to_output"
target_symmetrize = true
```

There is no existing `infer.toml` in the experiment workspace. The current roots preserve training graph caches, but no original `dft` directories are present at the resolved training locations. Therefore a direct in-place perturbation is not currently possible. The minimal evaluation setup must first supply a mutable DFT input set or an explicitly supported copied/rebuilt inference graph for every magnetic state. It must not alter the shared training graph NPZ.

### Latent-feature alternative

There is no public `deeph infer` option that emits latent tensors. The existing CLI provides inference and profiling, not feature extraction. A feature-level study would require an editable source checkout pinned to DeepH-pack 1.3.2 and an optional feature-return/callback interface around:

```text
nn_so3_blocks output
nn_mag_tail input/output
```

The encrypted installed package must not be modified. The first usable latent comparison should save per-edge and per-node tensors with their graph keys, then compare the same fixed structure across the magnetic sweep.

## Expected Future File Changes

No changes are made by this audit. A later smoothness implementation should be limited to new, non-training artifacts:

| Purpose | Expected new files |
| --- | --- |
| CrI3 inference sweep | `CrI3/smoothness/infer.toml`, immutable magnetic-state inputs, and an output directory |
| NiBr2 inference sweep | `NiBr2/smoothness/infer.toml`, immutable magnetic-state inputs, and an output directory |
| H comparison | standalone `smoothness_eval.py` that loads outputs, applies masks, reconstructs/canonicalizes H blocks, and writes metrics |
| Optional latent study | editable DeepH-pack 1.3.2 source checkout only; feature hook in Eagle/xEagle forward path and infer process |

Training TOMLs, `submit.sh`, the installed encrypted wheel, shared graph caches, checkpoint trees, and current Slurm jobs remain out of scope.

## Limitations

- The installed package is encrypted, so canonical logical source paths are documented package paths rather than readable server file/line mappings.
- The four-component magnetic serialization is directly observed and physically interpretable, but its field names and exact angle transformation code cannot be read from the encrypted implementation.
- A user-configurable hard neighbor cutoff was not found. The graph's observed maximum distance differs from `gaussian_basis_rmax`, demonstrating that they should be treated separately.
- Current best checkpoints are actively updated. Future inference should reference `best.pytree` through its model directory rather than a transient epoch number.
