# Evaluation Results

| Results | Location | Purpose |
| --- | --- | --- |
| Per-run results | `<material>/<evaluation-method>/<run_id>/` | Individual model measurements |
| Summary results | [summaries/](summaries/README.md) | Combined tables and figures |
| Experiment conclusions | [experiment results.md](../experiments/basis-size-comparison-20260929/results.md) | Scientific interpretation |

Current comparison summary: [summaries/basis-size-comparison/](summaries/basis-size-comparison/).
Small CSV/JSON/TXT/Markdown results are uploaded from their existing paths.
No extra copy of per-run results is created.

For `se-taylor-v1`, read `results.csv` with `metrics-detail.csv` and
`manifest.json`. Detail rows identify model, structure, direction and partition,
Taylor residual (`se`), residual norm, response norm, SNR and reliability.
Formal statistics use four structures and two tangent directions; radial rows
are diagnostic. Existing directional-response files include angle, path/profile
and full, onsite and hopping partitions where measured.
Historical evaluations may contain several models in a table; select model_id
before recomputing statistics.

Summary tables are derived from per-run results and experiment settings.
If they disagree, report the difference and rebuild the summary; preserve
per-run measurements. Missing results are unavailable, not zero.
Older completed_models_summary.csv and campaign tables are historical records.

Weights, Hamiltonian containers, prediction arrays, graph files, inputs and
logs stay on the server. See the [server file index](../control/server-files/index.json).
