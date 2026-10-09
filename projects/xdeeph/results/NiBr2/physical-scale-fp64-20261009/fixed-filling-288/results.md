# NiBr2 G96 fixed-filling 288 correction

Structure 256, first great circle. Fixed filling 288 occupies the lowest 288 spinor bands without an extra spin factor. The previously reported largest gap at n=72 is an internal gap and does not define the occupied-band count for this check. The composition is 9 Ni + 18 Br; 288 is consistent with 18/7 valence pseudopotentials, but those pseudopotential files have not been established here.

Reuses saved N3 fp64 batch_size=1 spectra (73 angles, 16 k points, 936 spinor bands); input magmom remained float32 in those predictions.
Original native Hamiltonian units; no conversion or Fermi shift.
This occupied-band sum is a band-energy diagnostic, not a DFT total energy.

| Sampling | Stage | Mean E | k=1 amplitude | k=2 amplitude | High RMS | High/low (%) | Gap at 288 |
|---|---|---:|---:|---:|---:|---:|---|
| Gamma | short | -8171.01771263 | 0.019276174 | 0.00529295479 | 1.26788933e-06 | 0.00896997173 | 1.34097008–1.35075252 |
| grid4x4 | short | -8171.51755256 | 0.019756834 | 0.00528307245 | 1.27539424e-06 | 0.00881951962 | 1.28264981–1.30112784 |
| Gamma | long | -8171.1399213 | 0.00797162744 | 0.0393798151 | 6.72631451e-06 | 0.0236754259 | 1.34195596–1.35089912 |
| grid4x4 | long | -8171.63951053 | 0.00801576851 | 0.0394104594 | 6.96516669e-06 | 0.0244924847 | 1.2847409–1.30499368 |

72 distinct angles; closure excluded. Amplitudes=2|c_k| for positive k. Low RMS uses 0<|k|<=2; high RMS uses |k|>=10, including Nyquist once. DC is reported separately.

Gamma: long/short high RMS = 5.30512746; low RMS = 2.00996778.
grid4x4: long/short high RMS = 5.46118719; low RMS = 1.96652354.

All 73 angles have a positive gap at filling 288 for both samplings and stages. The n=72 figures are preserved and must not be substituted for fixed-filling 288 anisotropy. Per-angle energies, band edges, six bands around 288, and full Fourier coefficients are saved alongside this report. Source hashes, independent DFT, Parseval and cumulative-energy checks passed.
