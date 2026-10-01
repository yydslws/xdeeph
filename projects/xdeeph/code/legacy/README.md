# Legacy Code

**DO NOT USE FOR NEW EXPERIMENTS.** Current research and commands are in the
project HANDOFF. Current formal method is methods/directional_smoothness/CURRENT.md.

implementation-snapshots/ retains the original implementations and tests, with
pre-migration contents also saved in control/restructure/before/code. The exact
legacy entrypoint list and audit reasons are in control/restructure/legacy-entrypoints.json.

| Archived implementation | Evidence / reason |
| --- | --- |
| se-pilot | Earlier finite-difference pilot, superseded by se-taylor-v1 |
| submit_directional_benchmark.py | v2 runtime and historical phase-1 aliases |
| smoothness/control duplicate inputs/infer/score | Both had real callers; merged features into evaluation/smoothness, old versions retained |
| basis.py / basis_se.py / eligible_se.py and old controllers | Multiplicative historical sweep orchestration; current capacity uses absolute manifest and share controller |
| submit_v3_long_runs / submit_cri3_tangent_long_runs | Historical backbone/tangent followups tied to old sweep index; current scan uses training/submit_capacity_scan_long |
| nibr2_tangent_protocol | Historical window-selection pilot; frozen selected geometry remains current |

Historical scientific experiments remain in experiments, not here. Auxiliary
directional inputs, scoring, reporting, onsite-circle and trajectories remain
current auxiliary code in evaluation/analysis. Archive does not imply data deletion.

Old executable reproduction wrappers require XDEEPH_ALLOW_LEGACY=1 and identify
the preserved source. Current compatibility wrappers contain no independent logic.

`submit_directional_benchmark.py` is retained only for historical phase-1
reproduction. It uses the old DeepH-pack-v2 runtime and historical basis
aliases. New evaluations must use `experiment_lifecycle.py
run-directional-benchmark`, which resolves canonical v3 checkpoints and
absolute basis numbers.
