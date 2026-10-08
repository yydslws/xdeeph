# CrI3-gaussian-96 training trajectory

Five checkpoints from one run; unchanged se-taylor-v1 and eight-point arithmetic mean. MAE is the validation loss at that exact checkpoint. Raw values are retained in CSV. The horizontal axis uses actual optimizer counters; the unchanged stopping rule may end before 202000.

| Step | MAE | DTR | R | S | Zero-repeat |
|---:|---:|---:|---:|---:|---:|
| 44100 | 2.12542300e-04 | 3.11386581e-03 | 2.52188501e-04 | 8.10249740e-02 | 1.38989033e-04 |
| 79968 | 1.39723800e-04 | 2.84486949e-03 | 2.31109744e-04 | 8.12401578e-02 | 1.40356978e-04 |
| 119952 | 8.53002400e-05 | 2.78752847e-03 | 2.26229995e-04 | 8.11519300e-02 | 1.27304143e-04 |
| 159936 | 5.55925800e-05 | 2.59711957e-03 | 2.10741158e-04 | 8.11535564e-02 | 1.17012241e-04 |
| 198744 | 4.84611900e-05 | 2.77260662e-03 | 2.25029803e-04 | 8.11607606e-02 | 1.23309658e-04 |

MAE decreases while DTR increases in 1/4 sampled intervals. This describes the sampled points only; no extra mechanism or physical nonlinearity claim is made.
