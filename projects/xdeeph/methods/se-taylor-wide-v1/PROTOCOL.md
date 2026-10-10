# se-taylor-wide-v1

This protocol is independent of `se-taylor-v1-fp64-x64in`; it never replaces
the retained four-structure, two-direction arithmetic-mean results.

Use retained best checkpoints, N3 fp64 inference (`float_type=fp64`,
`JAX_ENABLE_X64=1`), batch_size=1, and float64 spherical magnetic inputs and
trigonometry. CPU execution is permitted, as in the validated wide pilot.
Require finite complex128 predictions and runtime evidence of x64.

Select 20 validation IDs uniformly without replacement from the sorted
retained validation split using numpy default_rng(20261010). Use identical
structures and perturbations for every model of the material. For each of
the eight magnetic atoms, rotate that atom alone at fixed magnitude along
four tangent azimuths: 0,45,90,135 degrees in the existing deterministic
tangent basis. Other atoms, geometry, labels and masks remain unchanged.
CrI3 uses signed endpoint chords ±(0.1,0.25,0.5)*sigma_m, with retained
sigma_m=0.0460874606758751. NiBr2, if evaluated, uses signed angular rotations
±5,±10,±20 degrees (fit coordinates are the corresponding signed chords).
Include three identical baseline states per structure: 195 states total.

For each direction use the existing full-canonical masked Hamiltonian and
fixed-H(0) cubic least-squares fit to six signed samples:
H(s)-H(0)=A1*s+A2*s²+A3*s³. Normalize the residual Frobenius norm by the
six-point response Frobenius norm + 1e-12, as implemented by the retained
`evaluation.smoothness.metrics.taylor_residual`.

Primary DTR = exp(mean(log(residual))) across 20*8*4=640 scores, with equal
weight for structures, atoms and directions. Also retain the arithmetic
mean. Require positive scores for logarithmic analysis; an exact zero must
be reported and handled explicitly, never replaced by an arbitrary floor.
SNR<10 is flagged and retained; no MAE or reliability filtering.

Use 2000 paired structure-cluster bootstrap replicates, RNG20261010,
resampling 20 structures with replacement and retaining all 32 directions
per sampled structure. Share the same draws between models. Ratios are
exp(mean(log(DTR_A directions))-mean(log(DTR_B directions))); intervals are
the 2.5/97.5 percentiles of paired bootstrap log ratios, exponentiated.
Compare all model pairs within a training budget. The primary basis claims
use the six formal seed42 models; extra G128/G160 seeds are robustness
evidence. A descriptive significant >1.5-fold contrast requires a ratio
point estimate >1.5 and a 95% interval excluding 1 (or the inverse).
These are individual, unadjusted intervals conditional on retained models,
not uncertainty over retraining seeds or multiplicity-adjusted claims.

Report paired wide long/short ratios alongside retained original protocol
ratios. Also compute old eight-score geometric means to distinguish the
aggregation change from wider sampling. Ratios >1 mean long is rougher.

Split-half reliability: randomly permute the 20 shared structures with
default_rng(20261011), split 10/10, calculate geometric DTR per model in each
half, and calculate Spearman correlation across model ranks between halves.
Report the fixed split for all models and within each budget, plus the
distribution over 1000 random 10/10 splits. This measures ranking stability
for this model panel, not the correlation of observations within one model.

Retained sources and HANDOFF are read-only and hash-verified. New temporary
raw inference outputs may be scored on node-local scratch and removed only
after successful scoring; preserve exact input references/hashes, configs,
checkpoint hashes, runtime receipts and all 640 directional scores per model.
