# Directional Smoothness Metric Benchmark

This report is an isolated diagnostic benchmark. The formal Directional Taylor Residual protocol and historical results are unchanged.

Models with scored outputs: 6
Candidate metrics: arc_length_irregularity, curvature_residual, derivative_consistency, high_frequency_energy_fraction, local_interpolation_error, low_order_reconstruction_residual, spectral_entropy, tangent_variation, taylor_residual

## Evidence

- Aggregation includes mean, median, p90 and worst case per model, structure, direction and partition.
- CrI3 and NiBr2 are analyzed independently; absolute metric values are not compared across materials.
- Fourier values are reported as Directional Spectral Complexity, not as an automatic physicality test.
- No weighted composite smoothness score is constructed.

## Figures

- `response_curve_capacity-scan-bessel-n12.png`
- `response_curve_capacity-scan-bessel-n16.png`
- `response_curve_capacity-scan-bessel-n20.png`
- `response_curve_capacity-scan-gaussian-default128.png`
- `response_curve_capacity-scan-gaussian-n160.png`
- `response_curve_capacity-scan-gaussian-n96.png`
- `metric_model_heatmap.png`
- `scale_stability.png`
- `metric_correlation.png`
- `metric_distributions.png`
- `model_separation_effect_size.png`
- `normalization_sensitivity.png`
- `fourier_spectral_diagnostics.png`
- `structure_direction_heatmap.png`

## Outputs

- `response_summary.csv` contains full/local response amplitude summaries by structure, direction and partition.
- `bootstrap_rank_intervals.csv` uses seed 42 and 1000 resamples.
- `rank_stability.csv` contains Spearman and Kendall correlations.
- `pareto.csv` marks non-dominated models across the three smoothness metrics; response amplitude is excluded.

## Noise floor

The noise CSV records identical-input repeat differences for each structure and partition. Metrics near this floor should not be used for model selection.

