# NiBr2 Tangent Protocol on Shared Storage

The control copy for this experiment belongs under
`/share/lws/xDeepH/NiBr2/evaluations-v3/magnetic-smoothness-tangent-v2/control/tools`.

All generated inputs, private compatible model copies, jobs, HDF5 outputs, logs,
scores, and pilot reports stay under the shared experiment root. Source training
models and `runs-v3.csv` are read from `/home/lws/workdir/xDeepH/NiBr2` only.

Use `SMOOTHNESS_EVALUATION_ROOT` to select the shared experiment root and
`SMOOTHNESS_SKIP_INDEX_REFRESH=1` while the `/home` filesystem has no free space.
This preserves the existing run index and prevents scoring from rewriting it.
