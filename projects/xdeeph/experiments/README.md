# Scientific Experiments

Active main experiment: [capacity-scan-20260929](capacity-scan-20260929/README.md).
Scientific definitions are experiment.json, README, manifest, frozen scientific
plans and results.md. The formal method is
[Directional Taylor Residual](../methods/directional_smoothness/CURRENT.md).
Current generated summaries live only in [results/summaries](../results/summaries/README.md).

New job state, submissions, bindings, execution/reconcile state and locks belong
in ../control, not experiment definitions. Existing supporting campaigns such
as v3-gated-evaluation-20261001 and all-trained-evaluation-20261001 retain their
historical execution bundles in place; this is not a template for new experiments.
Campaign-local summary files are historical snapshots, not current project entrypoints.
