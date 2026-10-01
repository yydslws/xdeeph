# Radial Basis Capacity Scan

Active main scientific experiment: capacity-scan-20260929. experiment.json is
the scientific definition; manifest and short/long plans preserve execution
scope. Material-specific historical experiment IDs are execution aliases.

Question: basis capacity -> Hamiltonian MAE -> fixed-|m| Directional Taylor
Residual -> accuracy-smoothness Pareto balance. Hypothesis: increasing capacity
may improve MAE, while excessive capacity may weaken directional smoothness.

Gaussian absolute sizes: 96/128/160. Bessel absolute sizes: 12/16/20. Analyze
each family's reasonable range; equal Gaussian/Bessel sizes are not required.
Gaussian config 0 is sentinel 128, not zero capacity. Existing default128 run IDs
are retained identities; scientific labels use absolute 128.

Control backbone, optimizer, batch, blocks, seed and budget within each material
and stage; vary basis family and absolute size. CrI3 and NiBr2, and short/long
budgets, are analyzed separately. Existing runs are retained; plans do not
authorize duplicate training or new runs.

Formal evaluation: methods/directional_smoothness/CURRENT.md, se-taylor-v1.
Formal objectives: validation MAE and mean Directional Taylor Residual.
Response, derivative, interpolation, partitions and PCA are auxiliary; radial
response is diagnostic. Current results and limitations: results.md.
