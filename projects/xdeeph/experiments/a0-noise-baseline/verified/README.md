# A0 noise baseline

Purpose: calibrate existing DTR against a conditional independent Gaussian noise baseline.
Protocol: `a0-noise-baseline-v1`; source: `se-taylor-v1`; seed=20261008; repetitions=10000.
No training, model inference, data cleanup, or changes to existing results.
First validate CrI3 G96 short / 20_7, then run all 24 models automatically after checks pass.

Commands (project root):
```bash
/share/lws/environments/deeph/bin/python code/tests/smoothness/test_noise_baseline.py
/share/lws/environments/deeph/bin/python code/evaluation/smoothness/noise_baseline.py --pilot
/share/lws/environments/deeph/bin/python code/evaluation/smoothness/noise_baseline.py
```

Outputs are exclusive-create; reruns refuse to overwrite existing artifacts.
Use --material, --model, --structure for a filtered analysis (written under subset/).
Use --output-tag NAME for a separate revision; previously generated artifacts remain preserved.
Actual invocation: `/share/lws/environments/deeph/bin/python code/evaluation/smoothness/noise_baseline.py --output-tag verified`.
Raw predictions are evaluated within coherent inference sessions, never selected by file mtime.
Monte Carlo uses the exact weighted chi-square representation of projected isotropic complex noise.
Intervals are conditional null distributions, not empirical confidence intervals.

Models:
- CrI3/capacity-scan-gaussian-n96
- CrI3/retrain-20261002-basis-gaussian-default128
- CrI3/capacity-scan-gaussian-n160
- CrI3/capacity-scan-bessel-n12
- CrI3/capacity-scan-bessel-n16
- CrI3/capacity-scan-bessel-n20
- CrI3/capacity-scan-gaussian-n96-long
- CrI3/retrain-20261002-basis-gaussian-default128-long
- CrI3/capacity-scan-gaussian-n160-long
- CrI3/capacity-scan-bessel-n12-long
- CrI3/capacity-scan-bessel-n16-long
- CrI3/capacity-scan-bessel-n20-long
- NiBr2/capacity-scan-gaussian-n96
- NiBr2/retrain-20261002-basis-gaussian-default128
- NiBr2/capacity-scan-gaussian-n160
- NiBr2/capacity-scan-bessel-n12
- NiBr2/capacity-scan-bessel-n16
- NiBr2/capacity-scan-bessel-n20
- NiBr2/capacity-scan-gaussian-n96-long
- NiBr2/retrain-20261002-basis-gaussian-default128-long
- NiBr2/capacity-scan-gaussian-n160-long
- NiBr2/capacity-scan-bessel-n12-long
- NiBr2/capacity-scan-bessel-n16-long
- NiBr2/capacity-scan-bessel-n20-long
