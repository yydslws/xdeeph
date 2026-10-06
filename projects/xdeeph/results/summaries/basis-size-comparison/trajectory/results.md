# Basis Size Comparison: checkpoint trajectory availability

**No analyzable checkpoint trajectory is available for any of the five requested configurations.** Each selected long execution contains only one committed paired params/states checkpoint. The corresponding independent short executions also retain one checkpoint each. No inference, training or model creation was performed. Per-object trajectory analysis stops here.

## Retained checkpoints

| Configuration | Short execution best epoch | Long execution best epoch | Last long logged epoch | Same-execution intermediate checkpoints |
|---|---:|---:|---:|---|
| CrI3 G160 | 74 | 338 | 338 | none found |
| CrI3 B20 | 74 | 338 | 338 | none found |
| NiBr2 G96 | 144 | 661 | 661 | none found |
| NiBr2 G128 | 143 | 661 | 661 | none found |
| CrI3 G128 | 74 | 337 | 338 | none found |

All selected model train.toml files record `best=true`, `latest=false`, `latest_interval=100`, `latest_num=10`. The latter two settings do not enable periodic checkpoint saving when latest=false. Directory inventory establishes that only the retained best epoch is present; it does not imply that every historical best checkpoint was preserved.

The audit inspects only these five configurations' actual short/long output directories, formal checkpoint paths, registered aliases, provenance-recorded preserved copies, and existing runtime model adapters. Other attempted executions under these same run directories have no committed params/states checkpoint. Copies of the same epoch do not count as extra trajectory points. Historical sweeps and unrelated runs are not searched.

CrI3 G128 long retained best epoch 337; training logs extend to epoch 338. Thus its formal endpoint is the best saved checkpoint, not necessarily the final optimization state. The other four selected long best epochs coincide with their last logged epochs. No optimizer step is inferred from epoch or the scheduler's 202,000-step budget; the tables use verified epochs and leave checkpoint_step empty.

## What can be recovered

The existing long-run validation logs supply MAE(t). They show a broad decline with local increases, rather than universally strict monotonic decrease. Exact transition counts and epoch values are recorded below and in the raw history table. These log entries are not additional checkpoints and cannot recover R/S/DTR or zero-repeat at those epochs.

| Configuration | Logged long epochs | MAE increases | MAE decreases | First logged MAE | Last logged MAE |
|---|---:|---:|---:|---:|---:|
| CrI3 G160 | 338 | 127 | 210 | 1.495342e-01 | 4.743669e-05 |
| CrI3 B20 | 338 | 124 | 213 | 1.477783e-01 | 4.786239e-05 |
| NiBr2 G96 | 661 | 283 | 377 | 2.047597e-01 | 3.104780e-05 |
| NiBr2 G128 | 661 | 273 | 387 | 2.039086e-01 | 3.157368e-05 |
| CrI3 G128 | 338 | 129 | 208 | 1.500071e-01 | 4.936388e-05 |

checkpoint_summary.csv and structure_direction_details.csv contain **only the five existing formal long endpoint measurements**, bound to retained epochs through the verified model registry, matching checkpoint directory, Use-Best-Epoch test record and epoch-specific validation MAE. They are not new trajectory measurements. DTR remains the mean of eight pointwise R/(S+1e-12) ratios, not mean(R)/mean(S). R and S means are descriptive summaries of the eight norms. Zero-repeat is the existing maximum zero-repeat difference norm per structure, repeated for its two directions; the eight-point mean is therefore a four-structure mean, not eight independent noise observations. No noise subtraction or corrected metric is introduced.

One MAE-history/checkpoint-availability figure is provided. A core MAE-versus-R evolution figure and R/DTR/zero-repeat curves cannot be drawn from a single saved epoch without inventing temporal observations or connecting independent training runs, so they are not generated.

## Answers to the research questions

1. No trajectory has demonstrated MAE continuing downward while R/DTR reverses upward: all five trajectories are unavailable. This is missing evidence, not evidence of no reversal.
2. The onset of a reversal cannot be dated, even approximately. An independent short endpoint at a different budget is not an observation at the corresponding epoch of the long execution.
3. Temporal consistency across the eight directions cannot be assessed. Endpoint comparisons retain their previous meaning: CrI3 G160/B20 worsen in 7/8 and 6/8 points, NiBr2 G96 improves 8/8 and G128 worsens 8/8; CrI3 G128 is mixed and removal-sensitive.
4. Zero-repeat temporal synchronization cannot be assessed or ruled out with one retained epoch. The endpoint R/zero-repeat scale concern remains; high response SNR alone does not resolve the much smaller residual's numerical contribution.
5. The five configurations still provide a clear contrast between independent short/long endpoints, but no same-run temporal contrast has been established.
6. The evidence supports measured residual growth for the worsening endpoint pairs, not late-training directional Taylor consistency degradation or physical high-order nonlinearity.
7. Minimum next evidence: recover earlier checkpoints from the **same selected execution**, if an external backup exists. To demonstrate a fall followed by a rise requires at least three temporal points: an earlier point, a candidate minimum, and the retained late endpoint; the 8-point R/S/DTR/zero-repeat measurements must share the current geometry. Start with CrI3 G160, then NiBr2 G96 for a direct contrast. No recovery or new training is authorized or performed here. If no such backup exists, these trajectories cannot be reconstructed without a separately authorized new training run that retains intermediate checkpoints.

## Files

- run_checkpoint_summary.csv: ten actual short/long executions, availability and save policy.
- checkpoint_inventory.csv: each explicitly inspected model location and committed paired epochs.
- checkpoint_summary.csv: five long endpoint observations only.
- structure_direction_details.csv: forty long endpoint direction observations only.
- validation_mae_history.csv: all available log epochs from the five selected long executions.
- mae_history_checkpoint_availability.png/svg/pdf: one figure, explicitly showing missing residual trajectories.
- provenance.json: source hashes, verified registry bindings and preserved existing artifact hashes.

Existing 24-model results, mechanism analysis, Pareto, se-taylor-v1, model payloads and HANDOFF are unchanged. No training or inference job was submitted.
