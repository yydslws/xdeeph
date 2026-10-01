# Current Directional Smoothness Method

**Directional Taylor Residual**, protocol_id **se-taylor-v1**, is the official
directional smoothness baseline. Accuracy uses the original best-checkpoint
validation MAE. Synthetic perturbations have no reference Hamiltonian MAE.

## Definition

Fix magnetic moment magnitude |m| and rotate direction using the preserved
material-specific inputs. For each of four validation structures and two tangent
directions, fit six signed perturbations:

`H(s)-H(0) = A1*s + A2*s^2 + A3*s^3`.

The score is the Frobenius norm of the least-squares residual divided by the
Frobenius norm of the response plus epsilon=1e-12. Aggregate eight tangent scores
by arithmetic mean on full-canonical edges. Lower residual is smoother;
response amplitude is not a lower-is-better objective.

- CrI3: saved chord multipliers 0.1/0.25/0.5 scaled by the recorded training
  moment standard deviation. Preserve each fixed run plan.
- NiBr2: signed rotations +/-5/10/20 degrees, fixed |m|. Radial steps retain
  0.1/0.25/0.5 only for diagnostics.
- Identical-input zero repeats check numerical consistency. SNR < 10 marks
  unreliable points; it does not redefine or silently reweight the residual.
- Preserve graph fields, sampled structures, signed states and checkpoint
  identities. Container hash recovery exceptions require existing certificates
  proving exact structural and magnetic arrays; never waive identity checks.

## Comparison And Auxiliary Analysis

The inclusive MAE filter is MAE <= 1.20 * best comparable completed MAE.
Compare material, stage and scheduler budget separately. Current basis size
membership comes from the current experiment. Formal accuracy-smoothness trade-off (Pareto front) has two objectives
only: validation MAE and mean Directional Taylor Residual.

Auxiliary: full directional amplitude, onsite/hopping decomposition, derivative
consistency, interpolation error, PCA trajectories and Fourier diagnostics.
Radial/magnitude residual and magnetic response gain are diagnostic only.
None enters formal trade-off. Legacy multi-objective exploratory rankings
remain historical auxiliary results.

## Implementation And History

Current code: code/evaluation/smoothness/{inputs,infer,metrics,score}.py.
Basis size evaluation submission: code/evaluation/submit_basis_size_smoothness.py.
Fixed evaluation setup: code/evaluation/v3_gated_evaluation.py. The mathematical
definition and fixed evaluation inputs are unchanged by structural migration. archive/
preserves earlier SE definitions, NiBr2 documents and metric explorations;
those are not independent current authorities.
