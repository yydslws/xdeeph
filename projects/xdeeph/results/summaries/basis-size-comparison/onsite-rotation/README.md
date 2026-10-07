# Onsite rotation: inference running

The 32_6 / Cr(0) / 73-point circle was rebuilt from the current CrI3 HwithM training graph using make_onsite_circle.py.
Moment magnitude, radial/tangent units match the old manifest exactly. State IDs follow 32_6__theta-000 through 32_6__theta-360.
Static fields and all non-target magnetic moments are unchanged; 0° and 360° magnetic moments are exactly equal.
Verification is recorded in reconstruction-verification.json. The old manifest is unchanged.

| Model | Inference job |
|---|---:|
| Gaussian 160 | 16249 |
| Bessel 12 | 16250 |

Plot job 16252 runs after both inference jobs succeed.

Outputs will be onsite-rotation.png/pdf and onsite-rotation.csv (model, angle_deg, real, minus_imag, abs).
Extraction reuses plot_rotation_trajectory.hamiltonian_block for the Cr(0) 28×28 onsite block, element [11,25].
The figure annotates the existing formal MAE/DTR. It does not define a new smoothness metric or replace se-taylor-v1.
No model was trained; formal results and HANDOFF were not modified.
