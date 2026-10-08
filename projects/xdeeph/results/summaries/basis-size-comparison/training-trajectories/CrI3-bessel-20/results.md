# CrI3-bessel-20 training trajectory

Five checkpoints from one run; unchanged se-taylor-v1 and eight-point arithmetic mean. MAE is the validation loss at that exact checkpoint. Raw values are retained in CSV. The horizontal axis uses actual optimizer counters; the unchanged stopping rule may end before 202000.

| Step | MAE | DTR | R | S | Zero-repeat |
|---:|---:|---:|---:|---:|---:|
| 44100 | 2.28550100e-04 | 3.70213863e-03 | 3.00208045e-04 | 8.10931319e-02 | 1.76221074e-04 |
| 79968 | 1.46799200e-04 | 3.70171956e-03 | 3.00475173e-04 | 8.11806315e-02 | 1.67934648e-04 |
| 119952 | 8.85152500e-05 | 3.79623697e-03 | 3.07824238e-04 | 8.11068161e-02 | 1.85968147e-04 |
| 159936 | 5.66152100e-05 | 3.05322881e-03 | 2.47684013e-04 | 8.11465313e-02 | 1.46385816e-04 |
| 198744 | 4.80409900e-05 | 3.17768765e-03 | 2.57917148e-04 | 8.11572557e-02 | 1.53034588e-04 |

MAE decreases while DTR increases in 2/4 sampled intervals. This describes the sampled points only; no extra mechanism or physical nonlinearity claim is made.
