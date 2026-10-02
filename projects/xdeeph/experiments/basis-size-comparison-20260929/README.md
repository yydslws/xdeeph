# Basis Size Comparison

Compare radial basis sizes: **Gaussian 96/128/160 and Bessel 12/16/20**.
The default configuration is **Gaussian 128**. In the DeepH config it is
encoded as `basis_num = 0`, which means an effective basis size of 128, not
zero functions. This default candidate is tracked for both CrI3 and NiBr2.
Measure Hamiltonian validation MAE and fixed-|m| magnetic directional smoothness.

The hypothesis is that more basis functions may improve accuracy but reduce
smoothness, giving an accuracy-smoothness trade-off (Pareto front).
This is a hypothesis, not an established trend. See [results.md](results.md)
for the evidence and limitations.

Control backbone, optimizer, batch, blocks, seed and budget within each material
and stage. Vary basis family and absolute size. CrI3 and NiBr2, short and long
budgets, and each family's reasonable size range are analyzed separately.
Equal Gaussian/Bessel sizes are not required.

Formal metric: [Directional Taylor Residual](../../methods/directional_smoothness/CURRENT.md),
`se-taylor-v1`, four structures, two tangent directions and cubic Taylor fit.
Formal comparison requires `MAE <= 1.20 * best comparable MAE`, within material,
stage and budget. Objectives: validation MAE and mean residual only.
Directional response, derivative consistency, interpolation, onsite/hopping
decomposition and PCA are auxiliary. Radial response is diagnostic.

- Per-run results: `../../results/<material>/<evaluation-method>/<run_id>/`.
- Summary results: [../../results/summaries/basis-size-comparison/](../../results/summaries/basis-size-comparison/).
- Experiment conclusions: [results.md](results.md).
- Settings and existing members: [experiment.json](experiment.json).
- Fixed run plan: [manifest.json](manifest.json).
- Commands: [BASIS_SIZE_EXPERIMENT.md](../../code/BASIS_SIZE_EXPERIMENT.md).

Historical experiment_id `capacity-scan-20260929`, material experiment IDs and
model/run IDs remain unchanged. `control/mappings/experiment-id-aliases.json`
maps those experiment IDs to this directory. Old path links support historical
records without a second experiment definition. Existing plans do not authorize
duplicate training or additional runs.
