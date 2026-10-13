# Precision check, 2026-10-14

Only existing experiment results and source text were read. No inference, training, or DeepH import was performed. One Slurm CPU task, 4 cores and 16 GiB, job 22067. The existing partition is named `gpu`, but no GPU resource was requested and CUDA_VISIBLE_DEVICES is empty.

## Direct representation check

All complete saved selected blocks at 0, 90 and 180 degrees were checked in eV before any unit conversion. Real and imaginary values were individually cast float64 → float32 → float64. Equality is exact numerical equality. Zero values are included in the main proportion; the nonzero-only proportion is also reported to expose any inflation from zeros. Maximum relative difference uses |roundtrip-original|/|original| for nonzero values; zeros have zero absolute error. `precision-by-block.csv` retains individual blocks and angles; `precision-by-shell.csv` pools the three angles and blocks, separately for real and imaginary parts. Other-edge shells follow the existing distance-to-rotated-atom convention, not bond length.

## Harmonics and reference line

All real/imaginary components of all saved selected blocks are included, without dropping the lower-variation half. Amplitude A_n = 2|FFT(y-mean(y))_n|/360, with the Nyquist amplitude halved, exactly matching the existing analysis. Plateau = median(A_20,…,A_40); size = mean(|y|) over all 360 samples. The ratio is dimensionless; size and plateau are plotted in micro-eV. Zero-size or zero-platform points cannot be displayed on logarithmic axes and are counted separately. Group CSV also reports the ratio and platform for the top half ranked by component RMS, matching the original figure's selection. Matrix-element CSV contains every row/column/component and its ratio. Tail 120–179 is supplied as an additional noise estimate; excluding the differently normalized Nyquist bin avoids bias.

The 6e-8 line describes the scale of a pointwise float32 rounding limit, not the expected FFT amplitude of independent errors. For independent Gaussian per-angle errors with RMS σ, median A_n ≈ 2σ sqrt(ln 2/360) = 0.08776σ. Float32 round-to-nearest has relative error at most about 5.96e-8 for normal numbers; typical RMS is smaller. A flat harmonic platform need not lie exactly on the 6e-8 line. Small imaginary components can also inherit errors from much larger real components or intermediate calculations, so component-wise scaling is a diagnostic, not a universal law.

## Band-energy estimate and its limitations

The stored energy is the mean over 16 k points of the sum of bands 109–288 (rank r=180). Complete H, S and eigenvectors are not saved in these experiments. Thus exact first-order sensitivities c†δHc, or an exact all-block noise injection, cannot be reconstructed from eigenvalues alone under the read-only scope.

`energy-noise-estimate.csv` instead gives an explicit first-order isotropic projector surrogate: δE = Re Tr(P δH), treating S as identity. N is obtained from saved eigenvalue array shape. For a random complex rank-r orthogonal projector, E|P_ij|² = r(N-r)/[N(N²-1)] for i≠j. Each real/imaginary coefficient has half that variance. Same-atom/same-orbital hopping through nonzero translations uses approximately (r/N)²/2 per component, assuming typical Bloch phases. Directed entries are initially independent; perfectly correlated Hermitian reverse pairs can raise RMS by sqrt(2).

For every saved hopping component, σ is inferred from its harmonic plateau using σ = A sqrt(360)/(2 sqrt(ln 2)). Both 20–40 and 120–179 are reported; the former may contain genuine high harmonics, whereas the latter is a better noise-only proxy. Variances add with the projector weights above. The all-hopping scenario multiplies saved-edge variance by (actual_graph_edges - number_of_atoms)/saved_hopping_edges, assuming unsaved edges have the same mean component noise contribution. This is a stationarity assumption, not a measurement: sampling favors edges close to the rotated atom and may overestimate remote-edge noise.

For each scenario, 200 fixed-seed Gaussian angle-noise realizations are generated after contracting the matrix-element variances into energy variance. This is equivalent to explicit independent Gaussian element noise under the stated linear surrogate. The resulting energy FFT tail is compared with the stored energy tail. Effective independent k-point counts 1 and 16 bracket fully correlated and independent k scenarios, not rigorous physical bounds. S conditioning, orbital localization, inter-entry and inter-angle correlations, reverse-edge dependencies, and unsaved-edge amplitudes are not known. These estimates can test order-of-magnitude compatibility, but cannot establish that rounding explains the actual energy floor. They cannot explain genuine low-order/high-order response above the floor.

## Source audit

Neither allowed experiment retains hamiltonian_pred.h5. Historical extraction checks assert a common entries dataset of complex128, used for both onsite and hopping. The workflow slices that dataset and saves blocks losslessly; storage_slim invokes fp64 inference. The optional complex64 branch of compact() only promotes complex64 to complex128 and is not called by this experiment's extraction. The infer_compressed wrapper applies lossless LZF compression and invokes the native CLI; it does not cast values. Relevant lines and source hashes are preserved in code-dtype-audit.json. No encrypted model code was opened or modified.

Input NPZ SHA256 and metadata are stored in input-manifest.json; size and mtime are verified unchanged at the end. Job 22035 was verified as hopping-bands-analysis with this experiment's analysis.sbatch before cancelling only that job.
