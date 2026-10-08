# CrI3-bessel-12 training trajectory

Five checkpoints from one run; unchanged se-taylor-v1 and eight-point arithmetic mean. MAE is the validation loss at that exact checkpoint. Raw values are retained in CSV. The horizontal axis uses actual optimizer counters; the unchanged stopping rule may end before 202000.

| Step | MAE | DTR | R | S | Zero-repeat |
|---:|---:|---:|---:|---:|---:|
| 44100 | 2.46097000e-04 | 2.21666693e-03 | 1.80021095e-04 | 8.12219168e-02 | 1.06523681e-04 |
| 79968 | 1.45947000e-04 | 2.28772175e-03 | 1.85808199e-04 | 8.12107443e-02 | 9.64790874e-05 |
| 119952 | 8.85593700e-05 | 2.27357017e-03 | 1.84374265e-04 | 8.11221281e-02 | 1.04326667e-04 |
| 159936 | 5.68547000e-05 | 2.40740028e-03 | 1.95341365e-04 | 8.11513781e-02 | 1.00631413e-04 |
| 198744 | 4.87415300e-05 | 2.37771523e-03 | 1.92989113e-04 | 8.11654388e-02 | 1.04436229e-04 |

MAE decreases while DTR increases in 2/4 sampled intervals. This describes the sampled points only; no extra mechanism or physical nonlinearity claim is made.
