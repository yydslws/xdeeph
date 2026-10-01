# xDeepH

Study how neural Hamiltonian model capacity affects prediction accuracy and
magnetic directional smoothness. The current direction is radial basis capacity
and the accuracy-smoothness Pareto balance at fixed magnetic moment magnitude.

## Start Here

Read [AGENTS.md](AGENTS.md), then [HANDOFF.md](HANDOFF.md). Current commands and
research state are in HANDOFF. The official method is
[CURRENT.md](methods/directional_smoothness/CURRENT.md).

| Directory | Responsibility |
| --- | --- |
| methods | Formal methods and archived protocols |
| experiments | Scientific definitions, frozen plans and interpretation |
| code | training, evaluation, lifecycle, analysis, common, tests; compat forwards only |
| configs | Shared configuration and historical naming mappings |
| runs | Training sites, including protected historical outputs |
| checkpoints | Verified canonical retained model assets |
| results | Raw evaluation outputs and generated summaries |
| datasets | Data references; large datasets remain in place |
| control | Run state, bindings, executions, locks, sync and historical evidence |
| tmp | Working files; existing scientific assets remain protected |
| legacy | Retained historical paths and assets |

## Current Research And Results

The active experiment is [capacity-scan-20260929](experiments/capacity-scan-20260929/README.md).
The capacity-accuracy-smoothness hypothesis remains open: the observed trend
depends on material and training budget. See its [scientific results](experiments/capacity-scan-20260929/results.md).
The only current generated summary root is [results/summaries](results/summaries/README.md).
Older campaign summaries and completed_models_summary.csv are historical evidence.

## Server Assets And GitHub

[Canonical checkpoint bindings](control/bindings/checkpoints.json) record model
identity, availability and retained server paths. [Generated asset inventory](control/assets/inventory.json)
maps runs, checkpoints, datasets and raw results using filesystem metadata;
it is not a second source of truth. [Dataset references](datasets/README.md)
describe the graph sources and frozen splits.

GitHub contains the project documents, scientific definitions, current code,
configuration, public machine metadata and current summaries, including small
generated figures. Weights, training states, datasets, raw large outputs and logs
remain on the server. Credentials, caches, tmp and environments are excluded.
See [sync scope](control/github-sync/README.md). Historical asset locations and
symlink aliases remain protected in place; they do not identify current code.
The project .ignore keeps tool-owned local mirrors, historical evidence copies
and payload trees out of default code searches. It does not change sync scope
or remove assets; the asset inventory describes the excluded scientific data.
