# Results: v3-gated-evaluation-20261001

This supporting campaign evaluates frozen v3 identities passing the recorded
1.20 MAE gate. It is not a new capacity training campaign. MAE comes from original
training logs or frozen evidence; perturbations have no reference MAE.

At restructuring, 42 frozen records contain 35 retained and verified checkpoints
and seven unavailable original CrI3 short-rerun identities. Four evaluations had
completed before interruption. The 31 unfinished available evaluations retain
successful inference stages and resume in separate attempts. Artificial cancellation
for migration is recorded as interruption, not scientific failure.

Formal results: `../../results/<material>/se-taylor-v1/<run_id>/gated-20261001/`.
Auxiliary results: `../../results/<material>/directional-response-v1/<run_id>/gated-20261001/`.
Generated tables: `../../results/summaries/v3-gated-evaluation-20261001/`.
Execution state: `../../control/evaluations/v3-gated-evaluation-20261001/`.
Checkpoint identity: `../../control/bindings/checkpoints.json`.

Recovered NiBr2 models lacking original logs use frozen MAE evidence; missing
logs are not recreated. Seven independently authorized CrI3 retrains remain
separate identities and cannot fill missing frozen rows. Interpretation is limited
until pending evaluation and quality checks finish; amplitude is auxiliary.
