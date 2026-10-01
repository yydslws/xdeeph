# CrI3 Local Magnetic-Moment Smoothness Protocol

## Scope And Model Interface

This protocol evaluates the cache-backed `HwithM` interface of DeepH-pack/deepx
1.3.2 without changing training sources, checkpoints, the shared graph cache,
training configuration, or the encrypted package. It fixes structure `63_10`
(source-cache record 576) and perturbs magnetic Cr atom 0.

The currently scheduled protocol is the **batch screen**: `baseline` and
`wide`, three directions (`radial`, `tangent_1`, `tangent_2`), and relative
steps 1%/5%. The earlier 39-state, three-model protocol remains a later,
paper-scale extension; it is not submitted by the batch-screen scripts.

| Model | Model directory |
| --- | --- |
| baseline | `CrI3/runs/baseline/outputs/2026-09-19_19-12-21/model` |
| wide | `CrI3/runs/irreps-wide/outputs/2026-09-23_01-10-34/model` |
| add-l6 | `CrI3/runs/irreps-add-l6/outputs/2026-09-23_01-10-34/model` |

The observed serialization is:

```text
magmom[N, 4] = [magnetic-site flag, magnitude, theta_deg, phi_deg]
```

The fixed graph fields `x`, `pos`, `lattice`, `edge_index`, `edge_attr`,
`edge_key`, `label`, `shape_mask`, and `mask` are copied verbatim into every
isolated cache. Only the selected Cr's three magnetic parameters can change.
Cartesian perturbations are converted back to the stored representation without
re-estimating the model's `magmom_mean/std`.

`deeph infer` writes packed complex edge blocks to
`dft/63_10/hamiltonian_pred.h5`. The evaluator verifies HDF5 `atom_pairs ==
edge_key`, restores padded `(E, 1444)` blocks with `shape_mask`, and uses
`shape_mask & mask` plus a canonical Hermitian edge set for every comparison.

## Experiment 0: Numerical Noise Floor

`baseline_a`, `baseline_b`, and `baseline_c` are byte-identical inputs. The
batch screen carries those three records in the 15-graph `screen` batch, then
runs the same three records in an independent three-graph `zero_repeat` batch.
This is a numerical-reproducibility measurement, not a physical-smoothness
criterion. For full canonical H, onsite H, and nearest-neighbor hopping,
`zero_noise_floor.json` and `.csv` record matching cross-process pairs, their
median/max relative Frobenius values, and maximum complex-element errors.

The prior two-run baseline measurement observed relative differences of roughly
`1.5e-7` to `1.7e-7`, while the absolute maximum difference reached
`1.9073486328125e-05`. Such fp32 GPU/JAX variation is a numerical noise floor,
not evidence that `H(m)` is physically discontinuous. Therefore numerical
values never block the perturbation sweep. Missing outputs, inconsistent masks,
edge ordering, or packed block shapes remain hard failures.

The zero job runs on `qdd10nb24a10g1` using the existing CUDA 12.9
DeepH-pack/JAX CUDA 12 environment. It has a four-hour walltime for nine
inferences.

## Finite-Perturbation Smoothness

The baseline Cr moment is `|m| = 3.47733998`. For each Cartesian axis and the
radial/two tangent directions, generate centered pairs with

```text
delta = alpha * |m|,  alpha = 0.01, 0.05, 0.10
```

The full diagnostic extension produces 39 states: three zero states plus six
directions, three relative steps, and two signs. The batch screen instead uses
15 states: three zero states plus `radial`, `tangent_1`, and `tangent_2` at
1%/5%, with both central-difference signs. The manifest records requested and
float32-recovered effective Cartesian steps. S1/S2 denominators use the
effective plus/minus steps; their mean is used by the second-order central
formula.

For each model and H partition, report raw values:

```text
S1_central = ||H_plus - H_minus||_F / (delta_plus + delta_minus)
S2 = ||H_plus - 2 H0 + H_minus||_F / ((delta_plus + delta_minus) / 2)^2
```

`H0` is the elementwise complex mean of the three baseline predictions. Raw
values are never reduced by a direct norm subtraction. Instead, the report
includes signal-to-noise ratios. First-order SNR divides the normalized central
difference by the partition's median zero-noise floor. Second-order SNR divides
the normalized curvature by `sqrt(5/3)` times that floor, the factor expected
when three independent baseline samples are averaged under equal-variance
noise. This is a finite-perturbation smoothness study, not a claim about the
strict infinitesimal derivative limit.

## Outputs And Execution

The legacy full evaluator writes its full diagnostic outputs. The batch-screen
evaluator writes `results/zero_noise_floor.json`,
`results/zero_noise_floor.csv`, `results/smoothness_metrics.csv`,
`results/batch_equivalence.csv`, and `results/smoothness_summary.json`. The
metric table contains raw absolute/relative H differences, central S1/S2,
requested/effective steps, numerical floor, and first/second-order SNR.

The legacy full diagnostic runs the two stages in order:

```bash
cd /home/lws/workdir/xDeepH/CrI3/smoothness
sbatch submit_zero_check.sh
sbatch --dependency=afterok:<zero_job_id> submit_perturbations.sh
```

The perturbation job performs 108 inference calls and retains valid packed HDF5
outputs on resubmission. It requires a structurally valid noise-floor report,
but deliberately does not impose an absolute or relative numerical threshold.
The current batch screen uses `submit_baseline_preflight.sh`, followed by
`submit_wide_screen.sh` only after the baseline job has succeeded.

## Validation

- The preparer checks all graph-field invariants, exact equality of the three
  zero states, target-only magnetic updates, recovered effective-step tolerance,
  and radial/tangent orthogonality.
- The numerical test covers constant and linear complex Hamiltonians plus the
  first- and second-order SNR definitions.
- All three TOMLs are checked by `deeph infer --dry-run` before submission.
- The evaluator rejects missing H, mismatched edge order, masks, or packed block
  dimensions before calculating any smoothness result.

## Batch Screen

The original one-state-per-process workflow is retained only as a diagnostic
reference. `CrI3/smoothness/batch_screen/` provides the routine-cost screen:
one 15-graph `screen` cache contains three identical baselines and the 12
centered perturbations for `radial`, `tangent_1`, and `tangent_2` at 1% and 5%.
Its `batch_size = 15` corresponds to 480 nodes and 15,240 edges, below the
already trained batch-16 configuration (514 nodes and 16,770 edges).

Each graph has a unique `structure_id` metadata value such as
`63_10__baseline_a`; the manifest maps it to physical structure `63_10`.
This prevents output-path collisions while preserving all model-relevant graph
tensors. A separate three-graph `zero_repeat` cache is inferred in a second
process. Cross-process differences for matching baseline states define the
numerical noise floor; within-screen differences are only supplementary.

For the batch screen, H0 is the complex mean of six baseline H values (three in
each process). Its curvature SNR uses `sqrt(4/3)` times the cross-process noise
floor, which is the equal-variance factor for two single predictions and a
six-sample baseline mean. The runner validates every packed HDF5 output and
retries a failed CLI invocation at most twice, limiting exposure to the
observed transient PyArmor import failure without modifying DeepH-pack.
