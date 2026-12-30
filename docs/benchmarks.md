# Benchmarks & Numerical Parity

All benchmarks run on identical binary datasets exported via `scripts/export_datasets.py`.

- **CPU:** Intel Core i5-9500 (6 cores, AVX2/FMA)
- **GPU:** NVIDIA GeForce GTX 1050 Ti (4 GB VRAM, `sm_61`)
- **Python Baseline:** Python `3.14.10`, `scikit-learn 1.9.1`, `scipy-openblas 0.3.34` (`n_jobs=-1`, all 6 cores)
- **Blood:** `blood 0.0.28`, `BLOOD_CPU=native --release` (CPU binary `~868 KB`, GPU binary `~609 KB`)

![blood_sklearn vs scikit-learn 1.9.1 Head-to-Head Speedup (Log Scale)](assets/speedup_benchmark.png)

Pure Blood CPU wins **14 / 15** benchmarks decisively against 6-thread `scikit-learn 1.9.1` + OpenBLAS (zero C/FFI). `PCA` ranges `0.67×–1.79×` depending on OpenBLAS 6T run variance (`12.6–33.6 ms` vs Blood's `18.8 ms` median). Blood + `blood_cuda` GPU wins **6 / 6** large-scale workloads over `sklearn` CPU.

![Effect of Pure-Blood Multi-Threaded BLAS on Formerly Slower Workloads](assets/blas_par_before_after.png)

## Exact Sequential-Split Parity
| Dataset & Estimator | Metric / Parameter | `blood_sklearn` | `scikit-learn 1.9.1` |
|---|---|---:|---:|
| `breast_cancer` LogisticRegression | acc / `w[0]` / `b[0]` | `0.982456` / `-0.299640` / `-0.296543` | `0.982456` / `-0.299640` / `-0.296543` |
| `diabetes` Ridge (`alpha=0.1`) | R² / `w[0]` / `b` | `0.529472` / `1.661923` / `152.090109` | `0.529472` / `1.661923` / `152.090109` |
| `digits` PCA(10) | sum EVR / `EVR[0]` | `0.738227` / `0.148906` | `0.7382` / `0.1489` |
| `bench_kmeans` (40k×32, K=16) | global inertia / ARI | `1,845,238.42` / `1.0000` | `1,845,238.42` / `1.0000` |

*Caveat: `gpu_kmeans` uses random init (`25` iters) rather than greedy `k-means++`, so its local-minimum inertia (`2.40M`) differs from `sklearn`'s (`1.80M`) even though runtime is `1.92×` faster (`45.7 ms` vs `87.8 ms`).*

## Reproduce
```bash
python3 scripts/export_datasets.py
BLOOD_CPU=native blood build examples.main --release -o ./blood_sklearn_cpu
./blood_sklearn_cpu
python3 scripts/compare_sklearn.py
```
