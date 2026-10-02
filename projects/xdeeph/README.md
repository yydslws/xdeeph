# xDeepH

## Basis Size Comparison

We compare radial basis sizes in neural Hamiltonian models: **Gaussian
96/128/160 and Bessel 12/16/20**, for CrI3 and NiBr2. The default configuration
is **Gaussian 128**: in the DeepH config this is written as `basis_num = 0`,
whose effective basis size is 128. We measure Hamiltonian validation MAE and
magnetic directional smoothness at fixed-|m|.

The hypothesis is that more basis functions may improve accuracy but reduce
smoothness. Present evidence varies with material and training budget; the
hypothesis remains open. Materials, short/long training and budgets are compared
separately. Read [AGENTS](AGENTS.md), then [HANDOFF](HANDOFF.md) for current work.
The official metric is [Directional Taylor Residual](methods/directional_smoothness/CURRENT.md),
protocol `se-taylor-v1`. Formal comparison requires
**MAE <= 1.20 * best comparable MAE**, within material, stage and budget.
The accuracy-smoothness trade-off (Pareto front) uses MAE and this residual.
Directional response, derivative checks, interpolation and PCA are auxiliary;
radial response is diagnostic.

## Read The Results

| Results | Location | Contents |
| --- | --- | --- |
| Per-run results | [results/](results/README.md): `<material>/<evaluation-method>/<run_id>/` | Individual measurements, including structure/direction details |
| Summary results | [results/summaries/](results/summaries/README.md) | Combined comparison tables and figures |
| Experiment conclusions | [experiment results.md](experiments/basis-size-comparison-20260929/results.md) | Scientific interpretation and remaining questions |

See the [experiment README](experiments/basis-size-comparison-20260929/README.md)
and [Basis Size Comparison summary](results/summaries/basis-size-comparison/).
Small per-run CSV/JSON/TXT/Markdown files are on GitHub, so readers can check
combined tables against individual measurements. Missing results are unavailable,
not zero. Some historical evaluations put multiple models in one table; select
the model_id before recomputing statistics.

## Project Files

| Directory | Contents |
| --- | --- |
| methods | Metric definitions and older protocols |
| experiments | Experiment settings, fixed run plans and conclusions |
| code | Training, evaluation, run management, analysis and tests |
| configs | Shared settings and historical name mappings |
| runs | Training files and outputs |
| checkpoints | Official saved models |
| results | Per-run results and combined tables |
| datasets | Dataset locations and split references |
| control | Model/path mappings, job status, submissions and GitHub sync |
| tmp | Working files; existing research data remains protected |
| legacy | Older paths and research files |

The [model index](control/mappings/models.json) lists IDs, official saved paths
and availability. Official models are in `checkpoints/<material>/<run_id>/model`;
training outputs stay in `runs/`. The
[server file index](control/server-files/index.json) describes large research
files and their locations; it does not verify models.

Weights, optimizer states, datasets, Hamiltonian matrix containers, prediction
arrays and logs stay on the server. GitHub contains code, documents, public job
records, small per-run results and summary results, including small figures.
See [GitHub sync](control/github-sync/README.md) and [datasets](datasets/README.md).
Historical model/run IDs and scientific records keep their names. Old entrypoints
and path links support submitted jobs without duplicating code.
