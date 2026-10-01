# xDeepH: Current Work

## What We Study

**Basis Size Comparison** changes radial basis_num and compares Hamiltonian
validation MAE with magnetic directional smoothness at fixed-|m|.
Models: **Gaussian 96/128/160; Bessel 12/16/20**, for CrI3 and NiBr2.
Gaussian configuration value 0 means 128. Materials, short/long training and
different budgets are compared separately. No current c2/c3/c4/c6 aliases.

The hypothesis is that more basis functions may improve accuracy but reduce
smoothness. Current evidence does not establish a monotonic trend: Gaussian
160 versus 96 has slightly worse MAE but lower residual in CrI3 short and NiBr2
short; NiBr2 long has better MAE but higher residual. The hypothesis remains open.

## Metrics And Results

Official metric: **Directional Taylor Residual**, `se-taylor-v1`:
fixed-|m|, cubic Taylor fit, four structures and two tangent directions.
See [the metric definition](methods/directional_smoothness/CURRENT.md).
Formal comparison requires **MAE <= 1.20 * best comparable MAE**, within material,
stage and budget, then the accuracy-smoothness trade-off (Pareto front).
Directional response, onsite/hopping response, derivative consistency,
interpolation and PCA are auxiliary. Radial response is diagnostic.

- Per-run results: `results/<material>/<evaluation-method>/<run_id>/`.
- Summary results: [results/summaries/basis-size-comparison/](results/summaries/basis-size-comparison/).
- Experiment settings: [experiment.json](experiments/basis-size-comparison-20260929/experiment.json).
- Scientific conclusions: [results.md](experiments/basis-size-comparison-20260929/results.md).
- Official saved models and availability: [model index](control/mappings/models.json).
- Large server-only files: [server file index](control/server-files/index.json).

The model index records 96 verified and 10 unavailable identities. Unavailable
originals remain unavailable. Historical model/run IDs are unchanged; old
experiment IDs map to the Basis Size Comparison directory.

## Current Commands

Python: `/share/lws/environments/deeph/bin/python`. Scripts below are under `code/`.

| Work | Script |
| --- | --- |
| Short training | training/submit_basis_size_training.py |
| Long training | training/submit_basis_size_long_training.py |
| Prepare formal evaluation | evaluation/prepare_basis_size_evaluation.py |
| Submit smoothness evaluation | evaluation/submit_basis_size_smoothness.py |
| MAE-filtered evaluation with fixed settings | evaluation/v3_gated_evaluation.py |
| Update job status / apply MAE filter / build summary | run_management/experiment_manager.py |
| Build basis size tables and figures | analysis/build_basis_size_summary.py |
| Compare accuracy and smoothness | analysis/analyze_accuracy_smoothness_tradeoff.py |

Official models: `checkpoints/<material>/<run_id>/model`.
Training outputs: `runs/<material>/<run_id>/outputs/`.
Job records and mappings: `control/`. Scientific interpretation: `experiments/`.
Small per-run results are uploaded directly from `results/`, without another
result directory. Weights, large arrays, inputs, caches and logs stay on the server.

## Missing Evidence And Next Steps

Check Gaussian 128 availability and training evidence before calling the
comparison complete. NiBr2 short Bessel candidates fail the recorded MAE filter.
Seven original CrI3 short-rerun models are unavailable; the authorized
`cri3-short-retrain-20261001` runs are independent new models. Some recovered
NiBr2 models lack original logs and retain their previously recorded MAE evidence.

Next: continue evaluating available models, resolve Gaussian 128 availability,
rebuild summary results and interpret comparable material/stage/budget groups.
Older backbone and basis experiments stay in `experiments/` as history.
Update this file only when the user explicitly requests it.
