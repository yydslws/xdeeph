# xDeepH Research Handoff

## Question And Hypothesis

How does radial basis capacity affect Hamiltonian prediction accuracy and
fixed-|m| magnetic directional smoothness? Higher capacity may improve MAE but
weaken directional smoothness, producing an accuracy-smoothness Pareto balance.
This is a hypothesis, not an established universal trend.

Current evidence does not establish a general monotonic relationship:
Gaussian 160 versus 96 has slightly worse MAE but lower Directional Taylor
Residual in CrI3 short and NiBr2 short; in NiBr2 long it has better MAE but
higher residual. **Hypothesis remains open**; capacity-accuracy-smoothness may
depend on material and training budget. Continue Pareto and within-family
analysis without assuming a monotonic trend. Full measurements:
[capacity scan results](experiments/capacity-scan-20260929/results.md).

## Main Experiment And Formal Method

- Active: experiments/capacity-scan-20260929/experiment.json and its README.
- Gaussian absolute basis_num: **96 / 128 / 160**; Bessel: **12 / 16 / 20**.
  Gaussian config sentinel 0 displays as 128; compare each family's reasonable
  range without requiring equal Gaussian/Bessel sizes. No current c2/c3/c4/c6.
- Official: **Directional Taylor Residual**, **se-taylor-v1**; fixed |m|,
  cubic Taylor fit residual, four structures x two tangent directions.
  Full definition: methods/directional_smoothness/CURRENT.md.
- Full directional amplitude, onsite/hopping response, derivative consistency,
  interpolation and PCA are auxiliary. Radial/magnitude response is diagnostic.
  Formal Pareto uses validation MAE and the directional residual only, with the
  inclusive 1.20 MAE gate within material/stage/budget.

## Current Entrypoints And Assets

Use /share/lws/environments/deeph/bin/python and these scripts under code:

| Work | Current entrypoint |
| --- | --- |
| Capacity training / long validation | training/submit_capacity_scan.py / training/submit_capacity_scan_long.py |
| Formal capacity evaluation | evaluation/submit_capacity_smoothness.py |
| Frozen gated evaluation | evaluation/v3_gated_evaluation.py |
| Auxiliary directional benchmark | lifecycle/experiment_lifecycle.py run-directional-benchmark |
| Reconcile / gate / generated summary | lifecycle/experiment_lifecycle.py |
| Capacity results / Pareto / figures | analysis/sync_capacity_benchmark.py / analysis/analyze_capacity_pareto.py |

Canonical models: checkpoints/<material>/<run_id>/model; verified identities in
control/bindings/checkpoints.json. Training sites: runs/<material>/<run_id>/;
historical runs-v3/runs/retries remain in place. Raw results:
results/<material>/se-taylor-v1/<run_id>/; auxiliary outputs use their own protocol
directory. Generated tables: results/summaries/. Scientific findings:
experiments/capacity-scan-20260929/results.md.
The [registry](control/bindings/checkpoints.json) currently records 96 verified
and 10 unavailable identities; unavailable originals remain unavailable.
[Asset map](control/assets/inventory.json) describes server-only payloads.
GitHub includes project metadata, not weights, datasets, raw payloads or logs.

## Limits, History And Next Actions

Gaussian 128 coverage/evidence must be checked before declaring the scan complete.
NiBr2 short Bessel candidates fail the recorded accuracy gate; missing metrics
are not zero. Materials and short/long budgets cannot be pooled.
Seven original CrI3 short-rerun models remain unavailable; already authorized
cri3-short-retrain-20261001 runs are independent new models, never replacements.
Some NiBr2 recovered models lack original logs and retain frozen MAE evidence.

Backbone sweep, old basis sweep, long comparison and old smoothness experiments
remain in experiments as historical records. Retired source is recovered from
Git history, not implementation snapshots. code/compat is forwarding only;
code/legacy/README.md is the historical index. Audit/test/job evidence:
control/restructure/ and control/cleanup/. Existing historical execution bundles
are retained; new machine execution state belongs in control.

Next: resume available checkpoint evaluation; resolve Gaussian 128 availability;
rebuild summaries; interpret within-family and comparable-budget Pareto behavior
with the stated coverage/quality limits. Update this handoff only on an explicit
user request, not automatically after routine tasks.
