# Naming Update And Result Checks

The main experiment is now **Basis Size Comparison**. Its settings are in
`experiments/basis-size-comparison-20260929/` and combined tables are in
`results/summaries/basis-size-comparison/`.

[changes.json](changes.json) lists exact file/directory name changes.
Old entrypoints only forward to new code; old directory links and the experiment
ID mapping support submitted jobs and fixed historical paths. There is one
experiment definition and one implementation of each script.

[validation.json](validation.json) compares the model index, scientific settings
and formal method code with the recorded previous GitHub version, and checks
document links. The model index is unchanged. Scientific settings are unchanged
apart from display_name. Formal metric code is unchanged. No weights were read,
edited, moved or deleted by this naming update.

[result-check.json](result-check.json) checks 11 available formal measurements
against their per-structure/per-direction rows. They agree within CSV rounding.
Five experiment members lack formal measurements and remain unavailable.
Only derived summary tables and figures were rebuilt; original results stay intact.

Full test outputs are in code-tests.log and sync-tests.log on the server.
GitHub sync uploads small per-run CSV/JSON/TXT/Markdown files directly from
results/. Weights, large arrays, graphs, input files, logs and caches stay local.
