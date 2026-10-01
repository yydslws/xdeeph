# Experiments

Current main experiment: [Basis Size Comparison](basis-size-comparison-20260929/README.md).
It compares Gaussian 96/128/160 and Bessel 12/16/20 using Hamiltonian MAE and
Directional Taylor Residual. The mathematical definition is
[here](../methods/directional_smoothness/CURRENT.md).

Each experiment contains its settings in experiment.json, fixed run plans
and scientific conclusions in results.md. Combined tables are in
[results/summaries/](../results/summaries/README.md); individual model results
are in `results/<material>/<evaluation-method>/<run_id>/`.

New submissions, job status updates, mappings and locks belong in `../control/`.
Existing supporting evaluations keep historical IDs and job records.
Their local summary files describe those evaluations; current project
summary tables are under `results/summaries/`.
Old capacity-scan IDs map to the current directory through
`control/mappings/experiment-id-aliases.json`. There is one experiment definition.
