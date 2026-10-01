# Current Implementation

Research state: [HANDOFF](../HANDOFF.md). Formal definition:
[Directional Taylor Residual](../methods/directional_smoothness/CURRENT.md).

| Responsibility | Current modules |
| --- | --- |
| Training | training/submit_capacity_scan.py, training/submit_capacity_scan_long.py |
| Formal evaluation | evaluation/submit_capacity_smoothness.py, evaluation/smoothness/ |
| Frozen evaluation | evaluation/v3_gated_evaluation.py, evaluation/evaluate_all.py |
| Run state, gate, summary | lifecycle/experiment_lifecycle.py |
| Capacity interpretation and figures | analysis/sync_capacity_benchmark.py, analysis/analyze_capacity_pareto.py |
| Shared identity and paths | common/ |
| Tests | tests/ |

The formal Taylor residual implementation is evaluation/smoothness/metrics.py.
The similarly named helpers in analysis/directional_metric_benchmark.py and
analysis/plot_rotation_trajectory.py are auxiliary benchmark/plotting calculations,
not additional formal metric authorities. Their scientific behavior is unchanged.

compat/ is forwarding only and currently requires no code wrappers; legacy/
is a short historical index. The all-trained historical experiment retains its
experiment-local evaluate_all.py forwarding path for frozen bundle compatibility.
Material directories are protected asset/index aliases, not code subsystems.
Dated root reports/workflow snapshots and runtime/legacy-xeagle.json are historical
records; AGENTS.md defines the current runtime. Obsolete source recovery uses Git.
