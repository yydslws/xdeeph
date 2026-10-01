# Current Code

Start with [HANDOFF](../HANDOFF.md). The official metric is
[Directional Taylor Residual](../methods/directional_smoothness/CURRENT.md).

| Work | Files |
| --- | --- |
| Training | training/submit_basis_size_training.py, training/submit_basis_size_long_training.py |
| Prepare evaluation | evaluation/prepare_basis_size_evaluation.py |
| Formal smoothness evaluation | evaluation/submit_basis_size_smoothness.py, evaluation/smoothness/ |
| Auxiliary directional benchmark | evaluation/submit_basis_size_benchmark.py |
| Read formal results | evaluation/basis_size_metrics.py |
| Run inference and report JAX settings | evaluation/basis_size_infer.py |
| MAE-filtered evaluation with fixed settings | evaluation/v3_gated_evaluation.py, evaluation/evaluate_all.py |
| Run management and summary tables | run_management/experiment_manager.py |
| Basis Size Comparison tables/figures | analysis/build_basis_size_summary.py |
| Accuracy-smoothness trade-off (Pareto front) | analysis/analyze_accuracy_smoothness_tradeoff.py |
| Shared model/path helpers | common/ |
| Tests | tests/ |

The MAE filter is inclusive: `MAE <= 1.20 * best comparable MAE`, within
material, stage and budget. Formal Taylor calculations live in
`evaluation/smoothness/metrics.py`. Helpers in directional_metric_benchmark.py
and plot_rotation_trajectory.py are auxiliary calculations.
See [BASIS_SIZE_EXPERIMENT.md](BASIS_SIZE_EXPERIMENT.md) for commands.

Old capacity-named scripts and lifecycle/experiment_lifecycle.py only forward
to the current modules, so submitted jobs and historical scripts keep working.
They contain no second implementation. Other retired code is described in
legacy/README.md and recovered from Git history when needed.
Material directories are links to historical research files.
