# NiBr2-gaussian-128 training trajectory

Five checkpoints from one run; unchanged se-taylor-v1 and eight-point arithmetic mean. MAE is the validation loss at that exact checkpoint. Raw values are retained in CSV. The horizontal axis uses actual optimizer counters; the unchanged stopping rule may end before 202000.

| Step | MAE | DTR | R | S | Zero-repeat |
|---:|---:|---:|---:|---:|---:|
| 44100 | 1.78960700e-04 | 2.45900787e-04 | 8.29812711e-04 | 3.37466065e+00 | 3.67434043e-04 |
| 80100 | 1.05499700e-04 | 2.89426990e-04 | 9.76633050e-04 | 3.37437145e+00 | 3.60372386e-04 |
| 120000 | 7.33274000e-05 | 3.10637866e-04 | 1.04898886e-03 | 3.37690838e+00 | 3.61993557e-04 |
| 159900 | 3.95302100e-05 | 3.89099368e-04 | 1.31352331e-03 | 3.37577261e+00 | 4.24036566e-04 |
| 198300 | 3.26882200e-05 | 3.93669270e-04 | 1.32893530e-03 | 3.37570509e+00 | 3.34545801e-04 |

MAE decreases while DTR increases in 4/4 sampled intervals. This describes the sampled points only; no extra mechanism or physical nonlinearity claim is made.
