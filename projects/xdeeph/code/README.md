# xDeepH Code

Start with [HANDOFF](../HANDOFF.md) and the [experiment index](../experiments/INDEX.md).
The current smoothness method is [360-point Fourier decomposition](../methods/fourier_smoothness/CURRENT.md).
[Directional Taylor Residual](../methods/directional_smoothness/CURRENT.md) is a secondary quality indicator; see the [DTR conclusion](../results/summaries/dtr-conclusion-20261017/conclusion.md).
The table below retains code entry points for completed basis studies and historical evaluation protocols; it is not a current job plan.

| Work | Files |
| --- | --- |
| Training | training/submit_basis_size_training.py, training/submit_basis_size_long_training.py |
| Prepare evaluation | evaluation/prepare_basis_size_evaluation.py |
| Historical Taylor evaluation | evaluation/submit_basis_size_smoothness.py, evaluation/smoothness/ |
| Auxiliary directional benchmark | evaluation/submit_basis_size_benchmark.py |
| Read historical basis results | evaluation/basis_size_metrics.py |
| Run inference and report JAX settings | evaluation/basis_size_infer.py |
| MAE-filtered evaluation with fixed settings | evaluation/v3_gated_evaluation.py, evaluation/evaluate_all.py |
| Run management and summary tables | run_management/experiment_manager.py |
| Basis Size Comparison tables/figures | analysis/build_basis_size_summary.py |
| Accuracy-smoothness trade-off (Pareto front) | analysis/analyze_accuracy_smoothness_tradeoff.py |
| Shared model/path helpers | common/ |
| Tests | tests/ |

The historical v3-gated MAE filter is inclusive: `MAE <= 1.20 * best comparable MAE`,
within material, stage and budget. It is not a general current gate; the completed
24-point basis comparison has no MAE filter. Historical Taylor calculations live in
`evaluation/smoothness/metrics.py`. Helpers in directional_metric_benchmark.py
and plot_rotation_trajectory.py are auxiliary calculations.
See [BASIS_SIZE_EXPERIMENT.md](BASIS_SIZE_EXPERIMENT.md) for commands.

Old capacity-named scripts and lifecycle/experiment_lifecycle.py only forward
to the current modules, so submitted jobs and historical scripts keep working.
They contain no second implementation. Other retired code is described in
legacy/README.md and recovered from Git history when needed.
Material directories are links to historical research files.
