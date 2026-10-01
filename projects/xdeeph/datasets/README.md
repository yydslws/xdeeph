# Dataset References

Large datasets stay at their existing server locations and are not copied into
Git. Existing links and split files are protected research data.

GitHub includes this reference and the generated ../control/assets/inventory.json
map. Dataset and graph payloads stay server-only; symlink targets are recorded
without traversal. The map does not replace frozen splits or source provenance.

| Material | Canonical source graph directory | Graph type |
| --- | --- | --- |
| CrI3 | /data/home/deeph/work/xDeepH/CrI3/graph | HwithM |
| NiBr2 | /data/home/deeph/work/xDeepH/NiBr2/graph | HSwithM (includes overlap) |

datasets/CrI3-graph and NiBr2-graph link to these sources. Upstream simulation
provenance is only as documented in retained original inputs; do not fabricate
an unrecorded DFT source. Graph caches preserve lattice, positions, atomic
features, edge indices/keys/attributes, shape masks, masks, moments and labels.

Use the exact dataset_split.json retained with each training output/checkpoint.
Preserve split hashes; do not re-split frozen models. Formal inputs select four
validation structures and fixed-|m| synthetic tangent perturbations. Radial
perturbations are diagnostic. Full-rotation/local-tangent inputs are synthetic
benchmarks, not training examples or reference Hamiltonian accuracy data.

Original Hamiltonians, source arrays, frozen splits, unique synthetic inputs and
their manifests/certificates cannot be assumed regenerable. Some restored input
containers differ in ZIP bytes while exact structural/magnetic arrays match
existing recovery certificates. Preserve both facts and all evidence.
