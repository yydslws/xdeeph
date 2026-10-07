# Onsite rotation visualization: waiting for original input

The requested 32_6 / Cr(0) / orbital 11 / 73-angle manifest is present.
Its graph path is missing: /share/lws/xDeepH/CrI3/evaluations-v3/magnetic-onsite-circle/inputs/graph/CrI3-magnetic-onsite-circle.infer-HwithM.memory.npz

The only other circle graph located is /share/lws/onsite-circle-v3/run/inputs/graph/CrI3-onsite-circle.infer-HwithM.memory.npz, which belongs to structure 63_10, 37 points at 10-degree intervals. It cannot substitute for this request.

No matching circle predictions were found for the two formal long checkpoints. No inference or training was submitted.
No figure or CSV has been fabricated; source inputs, checkpoints, formal DTR and HANDOFF were not changed.

Prepared script: code/analysis/basis_onsite_rotation.py. It reads the original manifest and validates the existing graph state IDs, fixed magnitude, rotation geometry and static fields. It reuses plot_rotation_trajectory.hamiltonian_block to extract [11,25], producing only the requested two-panel PNG/PDF and model/angle_deg/real/minus_imag/abs CSV.

Once the original graph is located, run prepare --graph EXISTING_PATH, submit the two prepared GPU scripts, and run plot after both jobs succeed. No graph regeneration is performed.
