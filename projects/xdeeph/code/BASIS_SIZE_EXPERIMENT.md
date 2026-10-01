# Basis Size Comparison Commands

Compare Gaussian 96/128/160 and Bessel 12/16/20 on Hamiltonian validation MAE
and magnetic directional smoothness at fixed-|m|. Gaussian configuration 0
means 128. Keep material, short/long stage and training budget separate.
The accuracy-smoothness trade-off (Pareto front) uses MAE and Directional Taylor
Residual, after the inclusive `MAE <= 1.20 * best comparable MAE` filter.
See [the scientific definition](../methods/directional_smoothness/CURRENT.md)
and [experiment conclusions](../experiments/basis-size-comparison-20260929/results.md).

## Runtime

Use `/share/lws/environments/deeph/bin/python` on papp. Set temporary files and
Python/JAX/matplotlib caches below `/share/lws/projects/xdeeph/tmp`, following
[AGENTS.md](AGENTS.md). Commands below are run from `code/`.

## Update Status And Tables

```bash
python run_management/experiment_manager.py --root /share/lws/projects/xdeeph update-job-status --material CrI3 --experiment-type basis_capacity_scan
python run_management/experiment_manager.py --root /share/lws/projects/xdeeph summary
python analysis/build_basis_size_summary.py --material CrI3 --root /share/lws/projects/xdeeph/results/CrI3/directional-metric-benchmark-capacity-scan-20260930/capacity-scan
```

The long historical result path and `basis_capacity_scan` field are recorded
identities; they do not change the display name of the experiment.

## Training And Evaluation

Inspect existing runs and submitted jobs before considering new work. These
commands show the available interfaces; this naming update submits no jobs.

```bash
python run_management/experiment_manager.py --root /share/lws/projects/xdeeph basis-size-plan --material CrI3 --stage short --dry-run
python training/submit_basis_size_training.py --help
python training/submit_basis_size_long_training.py --help
python evaluation/prepare_basis_size_evaluation.py --help
python evaluation/submit_basis_size_smoothness.py --help
python evaluation/submit_basis_size_benchmark.py --help
```

The MAE filter and complete formal results determine comparison eligibility.
Directional response is auxiliary; radial response is diagnostic. No final
model is selected automatically. Incomplete results remain unavailable.

Per-run measurements are in `results/<material>/<evaluation-method>/<run_id>/`.
Combined tables/figures are in `results/summaries/basis-size-comparison/`.
Interpretation is in the experiment's `results.md`.
Weights, inputs and existing predictions are preserved. Old script paths
forward to the new scripts for submitted jobs and historical callers.
