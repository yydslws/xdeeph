# CrI3 Gaussian 160 training trajectory

Training job 16189 reruns only the formal CrI3 Gaussian 160 long configuration.
Evaluation job 16191 is queued with dependency `afterok:16189` and will measure
five checkpoints from this execution using the existing streaming se-taylor-v1
scorer. No measurements or scientific trajectory conclusions exist yet.

Dataset graph and dataset split are unchanged. The inputs directory links to
the original graph while isolating this run's native compilation cache.
The existing deeph-xlafix runtime is used without installation changes.
Backbone, optimizer, batch size, seed, basis and scheduler configuration are
unchanged. The run saves ten latest checkpoints at 67-epoch intervals and best.

The configured 202000-step long budget is not an exact update count: the
formal source checkpoint at epoch 338 contains 198744 optimizer updates.
Evaluation reads the actual optimizer counters at each saved checkpoint.
Expected interior points are around 39k, 79k, 118k and 158k, with the final
retained point near the end. If the final state was not retained, the last
periodic checkpoint is explicitly identified rather than called final.

After successful training and evaluation, this directory will contain:

- `checkpoint-summary.csv`: exact step/epoch, validation MAE, R/S/DTR,
  zero-repeat and SNR means.
- `structure-direction-details.csv`: the eight tangent points per checkpoint.
- `checkpoint-inventory.json`: saved and selected checkpoint identities.
- `transitions.json`: observed changes and eight-direction support.
- `trajectory.png` and `trajectory.pdf`: one figure with MAE, R/DTR and
  S/zero-repeat curves.
- `results.md`: sampled behavior and its scientific limits.

DTR is the mean of eight pointwise R/(S+1e-12) ratios. Zero-repeat is only a
diagnostic and is shared by the two directions of each structure. No gate,
noise subtraction or new score is introduced. Each structure's reproducible
Hamiltonian outputs are released only after scalar accumulation. Existing
formal results, metric code and HANDOFF are verified against read-only hashes.

Run and submission records:
`/share/lws/projects/xdeeph/runs/CrI3/runs-v3/capacity-scan-gaussian-n160-long-trajectory/`.
