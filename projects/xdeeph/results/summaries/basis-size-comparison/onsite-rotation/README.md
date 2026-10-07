# Onsite magnetic rotation

Two formal long checkpoints on the rebuilt 73-state circle: structure 32_6, Cr atom 0, fixed |m|, 0–360° at 5° intervals. The existing onsite extraction function reads the 28×28 block and selects [11,25], orbital_index=11.

Panel A shows Re(H_up_down) and −Im(H_up_down); Panel B shows the complex-plane trajectory with quarter-turn markers. The measured 360° point is retained rather than forced to equal 0°. Values use the units stored in hamiltonian_pred.h5.

MAE and DTR annotations are the unchanged formal results, not metrics recomputed from this element. This visualization does not establish relative smoothness or replace se-taylor-v1. No PCA, new smoothness score, training, or HANDOFF update was performed.

Source graph/checkpoint identities and hashes are recorded in provenance.json and protected-hashes.json.

The circle was regenerated from the current CrI3 HwithM training graph using make_onsite_circle.py. Moment magnitude, radial/tangent units, 73 state IDs, fixed |m|, static graph fields and exact 0°/360° closure were checked against the old manifest. Non-target magnetic moments are preserved exactly; the old manifest is unchanged.
