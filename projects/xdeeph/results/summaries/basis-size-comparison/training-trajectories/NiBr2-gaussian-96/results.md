# NiBr2-gaussian-96 training trajectory

Five checkpoints from one run; unchanged se-taylor-v1 and eight-point arithmetic mean. MAE is the validation loss at that exact checkpoint. Raw values are retained in CSV. The horizontal axis uses actual optimizer counters; the unchanged stopping rule may end before 202000.

| Step | MAE | DTR | R | S | Zero-repeat |
|---:|---:|---:|---:|---:|---:|
| 44100 | 1.59046800e-04 | 1.22717031e-03 | 4.14602481e-03 | 3.37784601e+00 | 1.16775203e-03 |
| 80100 | 1.21804500e-04 | 4.08532959e-04 | 1.37922121e-03 | 3.37595951e+00 | 6.75883263e-04 |
| 120000 | 6.97612000e-05 | 2.61050453e-04 | 8.81243520e-04 | 3.37597488e+00 | 3.39625247e-04 |
| 159900 | 3.83513400e-05 | 2.42504022e-04 | 8.18774776e-04 | 3.37627102e+00 | 2.57155702e-04 |
| 198300 | 3.07904800e-05 | 2.62416496e-04 | 8.85891391e-04 | 3.37578651e+00 | 2.32950228e-04 |

MAE decreases while DTR increases in 1/4 sampled intervals. This describes the sampled points only; no extra mechanism or physical nonlinearity claim is made.
