# 2026-10-09 completed follow-up

| Item | Outcome | Artifact |
|---|---|---|
| Float64 magmom | CPU pilot passed; 12/12 CrI3 N3 fp64 models measured with batch_size=1. Onsite mean falls from approximately 1.308e-5 to 1.02e-10..2.88e-10 and varies across models. All six full DTR long/short ratios exceed one. | results/summaries/se-taylor-v1-fp64-x64in/results.md |
| Training preparation | 10 configurations (seed 42 long trajectories; seeds 43/44 short and long), dry-run and sbatch --test-only passed, none submitted. Expected 92.85 GPU h, planning allowance 121.42 GPU h; checkpoint disk 15.48 GiB, reserve total ~25.5 GiB. | control/fp64-x64in-followup-20261009/training-prepared/results.md |
| NiBr2 energy | Gamma and 4x4 inferred filling 72 at every angle; high Fourier RMS grows ~22.9x but is only ~0.0151% of long low-order RMS. Native energy units; original electron count is not assumed. | results/NiBr2/physical-scale-fp64-20261009/results.md |

Float64 inputs remove the CrI3 input floor; NiBr2 long high-order band-energy response increases but remains small relative to low-order anisotropy. All retained results and HANDOFF are untouched.
