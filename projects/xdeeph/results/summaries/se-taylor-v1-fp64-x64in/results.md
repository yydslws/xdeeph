# CrI3 float64 magnetic inputs

CPU pilot: 21 states of validation structure 84_4 using G96 short, fp64, batch_size=1 and JAX_ENABLE_X64=1. DeepH accepted the cache and produced complex128 HDF5. The installed DeepH Python source is PyArmor-protected; acceptance is established by the executed CPU test and full inference, not guessed from source.

Protocol se-taylor-v1-fp64-x64in runs alongside se-taylor-v1-fp64. Same four structures, two tangent definitions, signed chord lengths, six samples/direction and scoring code. Spherical input storage and trigonometry are float64 from the unperturbed input onward; unperturbed recorded values are promoted exactly. Other atoms remain exactly at their original recorded moments. The tangent construction is unchanged, with its float32 roundoff removed. All twelve full runs use N3 GPU fp64, batch_size=1 and JAX_ENABLE_X64=1.

| Model | Stage | se-taylor-v1-fp64 full DTR | se-taylor-v1-fp64-x64in full DTR | Old onsite | New onsite |
|---|---|---:|---:|---:|---:|
| G96 | short | 2.13943925e-05 | 1.03409996e-05 | 1.30794038e-05 | 1.28438454e-10 |
| G128 | short | 1.38905301e-05 | 1.97197476e-06 | 1.30799138e-05 | 1.65793453e-10 |
| G160 | short | 1.5783497e-05 | 4.01622681e-06 | 1.30797648e-05 | 2.42701287e-10 |
| B12 | short | 2.70994772e-05 | 1.62303054e-05 | 1.30790526e-05 | 1.44328533e-10 |
| B16 | short | 2.45907043e-05 | 1.38585842e-05 | 1.30797679e-05 | 2.11207352e-10 |
| B20 | short | 1.52667121e-05 | 4.04593266e-06 | 1.30793784e-05 | 1.01852007e-10 |
| G96 | long | 4.83540548e-05 | 4.38446211e-05 | 1.30802283e-05 | 2.24431749e-10 |
| G128 | long | 9.93209886e-05 | 9.81412432e-05 | 1.30809726e-05 | 2.14284373e-10 |
| G160 | long | 7.94757998e-05 | 7.72597294e-05 | 1.30806872e-05 | 2.66138399e-10 |
| B12 | long | 8.48852242e-05 | 8.32748861e-05 | 1.30808146e-05 | 2.88174194e-10 |
| B16 | long | 0.000138217851 | 0.000136865538 | 1.30806426e-05 | 2.40930491e-10 |
| B20 | long | 0.000155715956 | 0.000154981638 | 1.30803197e-05 | 2.05204155e-10 |

New onsite values are compared across all 12 models in onsite-constancy.json. They are near the fp64 numerical limit and should not be interpreted as physical onsite roughness. The disappearance of the old input-quantization floor does not by itself establish a mechanism for residual hopping roughness.

Existing Hamiltonian validation MAE is retained; no model filtering or training was performed. The eight direction residuals remain an arithmetic mean.
