# Prediction for coPapersDBLP (L=8), made BEFORE running it
Machine: 4 vCPU AMD EPYC 7763 (2 cores x 2 threads), 16 GB. Basis: measured com-Amazon, L=8, sequential.
Scaling rule: P and attraction ~ nnz (x16.5), build ~ n (x1.61), walk ~ n log n (x1.7).
Computed with AI assistance (Claude) from my Amazon timings; I reviewed the numbers.

| phase      | sequential, s | 4 threads, s (rough) |
|------------|---------------|----------------------|
| P          | 1.5           | 0.5                  |
| attraction | 0.13          | 0.07                 |
| build      | 0.011         | 0.005                |
| centers    | 0.001         | 0.001                |
| walk       | 2.8           | 1.2                  |
| total      | 4.4           | 1.9                  |

Not modelled: longer rows (median degree larger than Amazon), Y no longer fits in cache.
