<div align="center">

# `blood_sklearn`

**High-performance, pure-Blood machine learning inspired by `scikit-learn`.**  
Zero C · Zero OpenBLAS · Zero OpenMP · Zero FFI — with an optional CUDA GPU backend.

[![Blood](https://img.shields.io/badge/Blood-0.0.28%2B-dc2626?style=flat-square)](https://blood-lang.org/)
[![License](https://img.shields.io/badge/License-MIT-111111?style=flat-square)](LICENSE)
[![Pure Blood](https://img.shields.io/badge/CPU_Backend-Pure_Blood_%7C_Zero_FFI-0a0a0a?style=flat-square)](#why-blood_sklearn)
[![CUDA](https://img.shields.io/badge/GPU_Backend-Optional_CUDA-76b900?style=flat-square)](#build--verify-from-source)
[![Docs](https://img.shields.io/badge/Docs-mdBook-0070f3?style=flat-square)](docs/README.md)

[Install](#install) · [Quickstart](#quickstart) · [Benchmarks](#benchmarks-vs-scikit-learn-191) · [Modules](#module-breakdown) · [Docs](docs/README.md)

</div>

---

`blood_sklearn` implements **~70+ flagship estimators, transformers, decompositions, metrics, dataset loaders, and GPU-accelerated algorithms** across the core scikit-learn module hierarchy — verified for 6-decimal numerical parity and benchmarked against `scikit-learn 1.9.1` (`n_jobs=-1`, `scipy-openblas 0.3.34`).

> **Scope note:** `scikit-learn` spans hundreds of estimators built over decades of C/Cython/Python work. `blood_sklearn` targets the flagship algorithms across major modules rather than every specialized variant or option.

## Why `blood_sklearn`

| | |
|---|---|
| **Pure-Blood Parallel BLAS** | L2-blocked `4×12`/`4×8` `f64x4` `dsyrk`, fused zero-copy centering (`X^T X - n μ μ^T`) for `Ridge`/`PCA`, cache-packed `6×16` `f32x8` `sgemm`, and a vectorized `4×8` remainder tile (`blood_sklearn/blas_par.blood`). |
| **Scoped Multi-Core Execution** | Work-stealing `std.tasks.PoolTasks` (`par_map_dynamic`) across trees, parallel Cholesky, feature-parallel HistGBT histograms, KNN, and K-Means. |
| **Zero-FFI CPU Library** | No `main()`, no `provide`, no `--allow-ffi`, and no C toolchain needed. Wrap your calls in `provide { std.tasks.PoolTasks } { ... }`. |
| **v0.2 Ergonomics** | `.default()` + fluent `.with_*()` builders, `.score()`, zero-dep RFC-4180 CSV loaders, `ClfPipeline`/`RegPipeline`, `cross_val_score_clf`, and `classification_report`. |
| **Optional CUDA Backend** | Clone-and-build `gpu_sklearn/` uses runtime `dlopen` for NVRTC + cuBLAS (`cuda/csrc/blood_cuda_shim.c`) — no CUDA headers or `nvcc` required. |

## Install

```bash
blood new my_ml_app && cd my_ml_app
blood pkg add github:Sourodip-1/blood-sklearn@v0.1.0 --path blood_sklearn
```

Or add it to `package.blood` and run `blood pkg lock`:

```blood
Package {
    name: "my_ml_app"
    entry: "my_ml_app.main"
    deps: [
        Dep {
            name: "blood_sklearn"
            source: .Git {
                url: "https://github.com/Sourodip-1/blood-sklearn.git"
                tag: "v0.1.0"
                path: "blood_sklearn"
            }
        }
    ]
}
```

> Pass `--path blood_sklearn` because it is a workspace member subdirectory. For immutable pinning, swap `@v0.1.0` for a 40-char commit SHA.  
> `gpu_sklearn/` is currently clone-and-build only (its `main()` provides `PoolTasks` and `CudaFfi`).

## Quickstart

Replace `main.blood` with:

```blood
namespace my_ml_app

pub fn main() needs { std.sys.Stdio } fails { std.sys.IoError } {
    provide { std.tasks.PoolTasks } {
        let (tr, te) = blood_sklearn.make_classification_data(600u64, 16u64, 3u64, 42u64).split(0.25f64, 42u64)
        let pipe = blood_sklearn.ClfPipeline.new().scale().pca(8u64).logreg(1.0f64)
        pipe.fit(tr.x, tr.y.view_of())
        let acc = pipe.score(te.x, te.y.view_of())
        std.sys.Stdio.write_out("test accuracy = $acc\n")?
    }
}
```

Run with native AVX2/FMA vectorization:

```bash
BLOOD_CPU=native blood run --release
```

<details>
<summary><b>Troubleshooting</b></summary>

- **Missing `std.tasks.Tasks` handler:** wrap calls in `provide { std.tasks.PoolTasks } { ... }` (leave `std.tasks.Tasks` off `main()`'s `needs`).
- **`package.blood` not found:** include `--path blood_sklearn`.
- **Inspect / update / remove:** `blood map 'blood_sklearn.*'`, `blood pkg update blood_sklearn`, `blood pkg remove blood_sklearn`.

</details>

## Benchmarks vs `scikit-learn 1.9.1`

Intel Core i5-9500 (6C, AVX2/FMA) · GTX 1050 Ti (4 GB, `sm_61`) · Blood `0.0.28` (`BLOOD_CPU=native --release`) · Python `3.14.10` / `scikit-learn 1.9.1` / `scipy-openblas 0.3.34` (`n_jobs=-1`). Identical binary datasets exported via `scripts/export_datasets.py`.

![blood_sklearn vs scikit-learn 1.9.1 head-to-head speedup (log scale)](assets/speedup_benchmark.png)

Pure Blood wins **14 / 15** CPU benchmarks decisively — up to **213×** on `IsolationForest`, **7.6×** on `KNN`, **4.7×** on `SVC`, **4.1×** on `Lasso`, **1.68–1.73×** on `Ridge`, **1.53–1.61×** on `MLP-CPU`, and **1.05–1.22×** on `RandomForest`. `PCA` spans `0.67×–1.79×` depending on OpenBLAS 6T run variance (`12.6–33.6 ms` vs Blood's `18.8 ms` median). Blood + `blood_cuda` GPU wins **6 / 6** large-scale workloads over `sklearn` CPU (up to **10.7×** on `MLPClassifier` and **4.74×** on `Ridge`).

![Effect of pure-Blood multi-threaded BLAS on formerly slower workloads](assets/blas_par_before_after.png)

### Numerical Parity (Identical Sequential Splits)

| Dataset & Estimator | Metric / Parameter | `blood_sklearn` | `scikit-learn 1.9.1` |
|---|---|---:|---:|
| `breast_cancer` · `LogisticRegression` | Accuracy / `w[0]` / `b[0]` | `0.982456` / `-0.299640` / `-0.296543` | `0.982456` / `-0.299640` / `-0.296543` |
| `diabetes` · `Ridge (alpha=0.1)` | Test R² / `w[0]` / `b` | `0.529472` / `1.661923` / `152.090109` | `0.529472` / `1.661923` / `152.090109` |
| `digits` · `PCA (n_components=10)` | Sum EVR / `EVR[0]` | `0.738227` / `0.148906` | `0.7382` / `0.1489` |
| `bench_kmeans` · 40k×32, K=16 | Inertia / ARI | `1,845,238.42` / `1.0000` | `1,845,238.42` / `1.0000` |

*Caveat: `gpu_kmeans` uses random init (`25` iters) rather than greedy `k-means++`, so its local-minimum inertia (`2.40M`) differs from `sklearn` (`1.80M`) while running `1.92×` faster (`45.7 ms` vs `87.8 ms`).*

## Module Breakdown

<details>
<summary><b>View all modules in <code>blood_sklearn/</code> and workspace packages</b></summary>

| File / Folder | Highlights |
|---|---|
| `blood_sklearn/blas_par.blood` | Parallel L2-blocked `dsyrk`, fused centering (`Ridge`/`PCA`), packed `6×16` `f32x8` `sgemm` |
| `blood_sklearn/core.blood` | `Matrix`, `MatrixF32`, AVX2/FMA GEMM, `cholesky_par`, `qr_thin`, `eigh_jacobi`, `svd_randomized`, `svd_truncated` |
| `blood_sklearn/preprocessing.blood` | `StandardScaler`, `MinMaxScaler`, `RobustScaler`, `MaxAbsScaler`, encoders, `PolynomialFeatures`, `SimpleImputer`, `SelectKBest`, `TfidfVectorizer` |
| `blood_sklearn/data_eval.blood` | Synthetic datasets, binary loader, train/test & stratified K-fold splits, classification/regression/clustering metrics |
| `blood_sklearn/linear_model.blood` | `LinearRegression`, `Ridge`, `RidgeCV`, `ElasticNet`, `Lasso`, `LogisticRegression` (L-BFGS), `SGD*`, `HuberRegressor`, `BayesianRidge`, `OMP` |
| `blood_sklearn/tree.blood` | `DecisionTreeClassifier` (Gini/Entropy/extra-trees), `DecisionTreeRegressor` (MSE) on flat `Vec<TreeNode>` arena |
| `blood_sklearn/ensemble.blood` | `RandomForest*`, `ExtraTrees`, `HistGradientBoosting*` (255-bin `u8`), `GradientBoostingRegressor`, `AdaBoostClassifier`, `IsolationForest` |
| `blood_sklearn/cluster.blood` | `KMeans` (`k-means++`), `MiniBatchKMeans`, `dbscan_fit_predict`, `agglomerative_fit_predict`, `spectral_clustering` |
| `blood_sklearn/mixture.blood` | `GaussianMixture` (Full/Diag EM, BIC) |
| `blood_sklearn/neighbors.blood` | `KNeighbors*`, `KDTree`, `NearestCentroid`, `RadiusNeighborsClassifier`, `KernelDensity`, `LocalOutlierFactor` |
| `blood_sklearn/svm_kernel.blood` | `SVC` (SMO + kernel cache, OvO), `SVR`, `LinearSVC`, `KernelRidge`, `RBFSampler`, `Nystroem` |
| `blood_sklearn/decomp_manifold.blood` | `PCA`, `TruncatedSVD`, `NMF`, `FastICA`, `LDA`, `QDA`, `tsne_fit_transform` |
| `blood_sklearn/naive_bayes.blood` | `GaussianNB`, `MultinomialNB`, `BernoulliNB`, `ComplementNB` |
| `blood_sklearn/gp.blood` | `GaussianProcessRegressor`, `GaussianProcessClassifier` (Laplace) |
| `blood_sklearn/neural_net.blood` | `MLPClassifier`, `MLPRegressor` (`f32` AVX2/FMA + AdamW + packed `sgemm`) |
| `blood_sklearn/pipeline.blood` | `ScalerPcaLogReg`, `ImputeScalePolyRidge`, `cross_val_logreg` |
| `blood_sklearn/extras.blood` | `Dummy*`, `GradientBoostingClassifier`, `mean_shift`, `FactorAnalysis`, `isomap`, `BernoulliRBM`, `cosine_similarity` |
| `blood_sklearn/ergonomics.blood` | `ClassifData`/`RegData`, CSV loaders, `.default()` / `.with_*()`, `.score()`, `ClfPipeline`/`RegPipeline`, `cross_val_score_clf`, `classification_report` |
| `blood_sklearn/*tests.blood` | Unit test suites covering every module and v0.2 ergonomics |
| `notebooks/` | 5 runnable `.bbook` tutorials using `blood_sklearn` + `blood_viz` |
| `docs/` · `book.toml` | Minimal Markdown docs built and deployed via `.github/workflows/mdbook.yml` |
| `cuda/` · `gpu_sklearn/` | Optional runtime-`dlopen` CUDA Driver + NVRTC + cuBLAS backend (`allow_ffi: true`) |
| `examples/` · `scripts/` | Real-dataset verifier, 15-workload CPU suite, `export_datasets.py`, `compare_sklearn.py` |

</details>

## Documentation

- **GitHub Docs:** [docs/README.md](docs/README.md) · [Getting Started](docs/getting-started.md) · [API Cheat Sheet](docs/api.md) · [Benchmarks](docs/benchmarks.md)
- **Website (mdBook):** auto-deployed from [.github/workflows/mdbook.yml](.github/workflows/mdbook.yml) (local preview: `mdbook serve --open`)
- **Interactive Notebooks:** run `notebooks/*.bbook` with `Blood-Book` and `blood_viz` inline SVG plots

## Build & Verify from Source

Requires [Blood](https://blood-lang.org/) (`0.0.28+`). Python 3 (`scikit-learn`, `numpy`, `scipy`) is only needed for dataset export and Python baseline comparison.

```bash
# 1. Pure-Blood unit tests (no Python or GPU needed)
blood test blood_sklearn

# 2. Export shared benchmark datasets (writes to scripts/data/)
python3 scripts/export_datasets.py

# 3. Build native AVX2/FMA release binaries (CPU ~868 KB, GPU ~609 KB)
BLOOD_CPU=native blood build examples.main --release -o ./blood_sklearn_cpu
BLOOD_CPU=native blood build gpu_sklearn.main --release -o ./blood_sklearn_gpu

# 4. Run CPU verification & 15-workload benchmark suite
./blood_sklearn_cpu

# 5. Run optional GPU suite (NVIDIA GPU + libnvrtc/libcublas at runtime)
NVRTC=$(ls ~/.local/lib/python*/site-packages/nvidia/cuda_nvrtc/lib/libnvrtc.so.* | head -n 1)
CUBLAS=$(ls ~/.local/lib/python*/site-packages/nvidia/cublas/lib/libcublas.so.* | head -n 1)
BLOOD_NVRTC_PATH="$NVRTC" BLOOD_CUBLAS_PATH="$CUBLAS" ./blood_sklearn_gpu

# 6. Run scikit-learn 1.9.1 baseline & parity comparison
python3 scripts/compare_sklearn.py
```

## License

[MIT](LICENSE) © 2026 Sourodip Roy
