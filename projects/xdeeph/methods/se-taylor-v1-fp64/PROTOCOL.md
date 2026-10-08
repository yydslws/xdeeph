# se-taylor-v1-fp64

This protocol repeats the 24 current formal se-taylor-v1 evaluations with N3
inference: `float_type=fp64`, `JAX_ENABLE_X64=1`, and `batch_size=1`.
It uses the retained checkpoint and existing runtime adapter for each model.
No training is performed.

The existing zero and perturbation graph payloads are reused byte for byte,
including the serialized magnetic moments and their original dtype. The
combined input changes only the outer graph-record routing. Each model has
the original 12 zero records and 72 perturbation records. This keeps the
original zero-repeat and radial diagnostics alongside the tangent metric.

The unchanged `evaluation.smoothness.score.score_structure` function scores
the new predictions. It uses the unchanged `taylor_residual` implementation,
signed steps, full-canonical mask, and epsilon=1e-12. The main DTR is the
arithmetic mean of the eight normalized cubic Taylor-fit residuals from four
structures and two fixed-magnitude tangent directions. Zero repeats are not
included in DTR. Every output must be finite complex128, and runtime evidence
must confirm JAX x64 before the model is marked done.

Validation MAE remains the retained formal training validation value. All six
current candidates participate in each material x stage x budget group, with
no MAE gate. DTR and MAE are ranked ascending. Pareto objectives are validation
MAE and DTR; a candidate is dominated only if another is no worse in both and
strictly better in at least one. Historical sweep models are excluded.

The fp32 comparison uses the existing formal results without rewriting them.
Each direction records R_fp64/R_fp32, where R is the unnormalized Taylor
residual Frobenius norm. The model-level ratio is mean(R_fp64)/mean(R_fp32)
over the same eight directions. It is not an average of the direction ratios.
Both precisions' DTR rankings, Pareto sets, and 12 matched short-to-long changes
are reported side by side. MAE changes are independent of inference precision.

Results: `results/<material>/se-taylor-v1-fp64/<run_id>/`.
Aggregate: `results/summaries/se-taylor-v1-fp64/`.
Submission records: `control/a3-fp64-20261009/`.
HANDOFF and all retained formal results remain read-only.
