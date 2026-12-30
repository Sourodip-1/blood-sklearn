# `blood_sklearn`

A high-performance, **pure-Blood** machine learning library inspired by **scikit-learn**, paired with an optional **NVIDIA CUDA / cuBLAS / NVRTC** GPU backend (`gpu_sklearn`).

It implements **~70+ flagship estimators, transformers, decompositions, metrics, dataset loaders, and GPU-accelerated algorithms** across the core scikit-learn module hierarchy — verified for 6-decimal numerical parity and benchmarked head-to-head against `scikit-learn 1.9.1` (`n_jobs=-1`, `scipy-openblas 0.3.34`).

> **Scope note:** `scikit-learn` spans hundreds of estimators across decades of Cython/C/Python development. `blood_sklearn` focuses on the flagship algorithms across all major modules rather than every specialized option or estimator.

## Install (`blood_sklearn` — Pure Blood CPU Library)

Add `blood_sklearn` to any Blood project directly from GitHub — no C compiler, no OpenBLAS, no OpenMP, no `--allow-ffi`, and no extra host capabilities required:

```bash
# Inside your Blood project (or start one with: blood new my_ml_app && cd my_ml_app)
blood pkg add github:Sourodip-1/blood-sklearn@v0.1.0 --path blood_sklearn
```

Or declare it manually in your `package.blood` (then run `blood pkg lock`):

```blood
Package {
    name: "my_ml_app"
    entry: "my_ml_app.main"
    deps: [
        Dep {
            name: "blood_sklearn"
            source: .Git {
                url: "https://github.com/Sourodip-1/blood-blood_sklearn.git"
                tag: "v0.1.0"
                path: "blood_sklearn"
            }
        }
    ]
}
```

**Other ways to add it:**
- **Pin to a commit SHA** (immutable): replace `@v0.1.0` with `@<40-char-sha>` (or `rev: "<40-char-sha>"` in `package.blood`).
- **Use a local checkout** inside a workspace: `blood pkg add ../blood-sklearn/blood_sklearn`.
- **Inspect the API after installing:** run `blood map 'blood_sklearn.*'` or `blood show blood_sklearn`.
- **Build for full AVX2/FMA speed:** set `BLOOD_CPU=native` when building or running release binaries (`BLOOD_CPU=native blood build --release` / `BLOOD_CPU=native blood run --release`).

> **Why no `--caps` or `--allow-ffi`?** `blood_sklearn/` has no `main()`, no `provide { ... }`, and zero FFI. Estimators only take caller-passed `std.tasks.Tasks` (and the two binary loaders take caller-passed `std.sys.Fs`), so you simply wrap your app's calls in `provide { std.tasks.PoolTasks } { ... }`.
>
> **Note on `gpu_sklearn/`:** The optional CUDA backend is currently clone-and-build from this workspace (see [Setup & Usage](#setup--usage) below), not yet installable via `blood pkg add`, because `gpu_sklearn/gpu_ml.blood` includes a `main()` that provides `PoolTasks` and `CudaFfi`.

## Working Example

Replace your app's `main.blood` with:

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

Then run:

```bash
BLOOD_CPU=native blood run --release
```

### Troubleshooting
- **`needs std.tasks.Tasks` / missing handler:** wrap your training/prediction calls inside `provide { std.tasks.PoolTasks } { ... }` (note `main` itself should not list `std.tasks.Tasks` in `needs`).
- **`package.blood` not found when adding:** include `--path blood_sklearn` (because `blood_sklearn/` is a workspace member subdirectory rather than the repo root).
- **Update or remove:** `blood pkg update blood_sklearn` / `blood pkg remove blood_sklearn`.

## How It Uses Blood

- **Pure-Blood Parallel BLAS (`sklearn/blas_par.blood`):** L2-blocked `4×12`/`4×8` `f64x4` `dsyrk`, single-pass zero-copy fused centering (`X^T X - n μ μ^T`) for `Ridge` and `PCA`, cache-packed `6×16` `f32x8` `sgemm`, and a vectorized `4×8` `f32x8` remainder tile — **zero C, zero OpenBLAS, zero OpenMP**.
- **Explicit SIMD & Memory Layout (`std.simd`):** AVX2/FMA `f64x4`/`f32x8` kernels, zero-alloc training hot loops, and flat `Vec<TreeNode>` arenas for trees and ensembles.
- **Scoped Multi-Core Parallelism (`std.tasks.PoolTasks`):** Dynamic work-stealing (`par_map_dynamic`) across variable-depth trees, parallel Cholesky, feature-parallel HistGBT histograms, and parallel SIMD KNN / K-Means.
- **Typed Effects & Clean Capabilities:** `blood_sklearn/` is **zero-FFI pure Blood**; only the optional `gpu_sklearn/` package enables `allow_ffi: true` via `cuda/` (`csrc/blood_cuda_shim.c`, runtime `dlopen` of NVRTC + cuBLAS with zero CUDA headers or `nvcc` required).
- **Built-in Testing (`blood test`):** Multi-module unit test suites verifying scalers, linear models, trees, ensembles, clustering, SVMs, neural nets, decompositions, and pipelines.

## Benchmarks vs `scikit-learn 1.9.1`

Measured on Intel Core i5-9500 (6C, AVX2/FMA) + GTX 1050 Ti (4 GB, `sm_61`), Blood `0.0.28` (`BLOOD_CPU=native --release`), against Python `3.14.10` / `scikit-learn 1.9.1` / `scipy-openblas 0.3.34` with `n_jobs=-1`, using identical exported binary datasets from `scripts/export_datasets.py`.

![blood_sklearn vs scikit-learn 1.9.1 Head-to-Head Speedup (Log Scale)](assets/speedup_benchmark.png)

Pure Blood wins **14 / 15** CPU benchmarks decisively (up to **213×** on `IsolationForest`, **7.6×** on `KNN`, **4.7×** on `SVC`, **4.1×** on `Lasso`, **1.68–1.73×** on `Ridge`, **1.53–1.61×** on `MLP-CPU`, and **1.05–1.22×** on `RandomForest`), with `PCA` spanning `0.67×–1.79×` depending on OpenBLAS 6T run variance (`12.6–33.6 ms` vs Blood's `18.8 ms` median). Blood + `blood_cuda` GPU wins **6 / 6** large-scale workloads over `sklearn` CPU (up to **10.7×** on `MLPClassifier` and **4.74×** on `Ridge`).

![Effect of Pure-Blood Multi-Threaded BLAS on Formerly Slower Workloads](assets/blas_par_before_after.png)

### Exact Numerical Parity Highlights (Identical Sequential Splits)
| Dataset & Estimator | Metric / Parameter | `blood_sklearn` | `scikit-learn 1.9.1` |
|---|---|---:|---:|
| `breast_cancer` LogisticRegression | Test Accuracy / `w[0]` / `b[0]` | `0.982456` / `-0.299640` / `-0.296543` | `0.982456` / `-0.299640` / `-0.296543` |
| `diabetes` Ridge (`alpha=0.1`) | Test R² / `w[0]` / `b` | `0.529472` / `1.661923` / `152.090109` | `0.529472` / `1.661923` / `152.090109` |
| `digits` PCA (`n_components=10`) | Sum EVR / `EVR[0]` | `0.738227` / `0.148906` | `0.7382` / `0.1489` |
| `bench_kmeans` (40k×32, K=16) | Global Inertia / ARI | `1,845,238.42` / `1.0000` | `1,845,238.42` / `1.0000` |

*Caveat: `gpu_kmeans` uses random init (`25` iters) rather than greedy `k-means++`, so its local-minimum inertia (`2.40M`) differs from `sklearn`'s (`1.80M`) even though runtime is `1.92×` faster (`45.7 ms` vs `87.8 ms`).*

## Repository Layout
- `blood_sklearn/` — **Pure Blood package** (zero C dependencies, zero FFI)
  - `blas_par.blood` — Parallel L2-blocked `dsyrk`, fused zero-copy centering (`Ridge`/`PCA`), cache-packed `6×16` `f32x8` `sgemm`, `4×8` remainder tile
  - `core.blood` — `Matrix` (`f64`), `MatrixF32`, AVX2/FMA `f64x4`/`f32x8` GEMM, pairwise distances, `cholesky`, `cholesky_par`, `solve_linear`, `qr_thin`, `eigh_jacobi`, `svd_randomized`, `svd_truncated`, iterative quicksort
  - `preprocessing.blood` — `StandardScaler`, `MinMaxScaler`, `RobustScaler`, `MaxAbsScaler`, `normalize_rows`, `binarize`, `LabelEncoder`, `OneHotEncoder`, `one_hot_encode_u64`, `ordinal_encode`, `PolynomialFeatures`, `SimpleImputer`, `VarianceThreshold`, `SelectKBest`, `KBinsDiscretizer`, `TfidfVectorizer`
  - `data_eval.blood` — `make_blobs`, `make_classification`, `make_regression`, `make_moons`, `make_circles`, binary dataset loader, `train_test_split_*`, `kfold_splits`, `stratified_kfold_splits`, classification/regression/clustering metrics
  - `linear_model.blood` — `LinearRegression`, `Ridge` (primal/Woodbury dual), `RidgeCV`, `RidgeClassifier`, `ElasticNet`, `Lasso`, `LogisticRegression` (binary + multinomial L-BFGS), `SGDClassifier`, `Perceptron_fit`, `SGDRegressor`, `PassiveAggressiveClassifier`, `HuberRegressor`, `BayesianRidge`, `OrthogonalMatchingPursuit`
  - `tree.blood` — `DecisionTreeClassifier` (Gini/Entropy, extra-trees mode), `DecisionTreeRegressor` (MSE) with flat `Vec<TreeNode>` arena
  - `ensemble.blood` — `RandomForestClassifier`/`Regressor` (`par_map_dynamic`), `ExtraTrees` mode, `HistGradientBoostingClassifier`/`Regressor` (255-bin `u8` + Newton weights + histogram subtraction + feature-parallel hist builds), `GradientBoostingRegressor`, `AdaBoostClassifier`, `IsolationForest`, `soft_vote_predict`
  - `cluster.blood` — `KMeans` (greedy `k-means++`, `n_local_trials = 2 + floor(ln(k))`), `MiniBatchKMeans`, `dbscan_fit_predict`, `agglomerative_fit_predict`, `spectral_clustering`
  - `mixture.blood` — `GaussianMixture` (Full/Diag EM, k-means++ init, BIC)
  - `neighbors.blood` — `KNeighborsClassifier`/`Regressor`, `KDTree`, `NearestCentroid`, `RadiusNeighborsClassifier`, `KernelDensity`, `LocalOutlierFactor`
  - `svm_kernel.blood` — `SVC` (SMO + kernel cache, OvO multi-class), `SVR`, `LinearSVC`, `KernelRidge` (`cholesky_par`), `RBFSampler`, `Nystroem`
  - `decomp_manifold.blood` — `PCA`, `TruncatedSVD`, `NMF`, `FastICA`, `LinearDiscriminantAnalysis`, `QuadraticDiscriminantAnalysis`, `tsne_fit_transform`
  - `naive_bayes.blood` — `GaussianNB`, `MultinomialNB`, `BernoulliNB`, `ComplementNB`
  - `gp.blood` — `GaussianProcessRegressor`, `GaussianProcessClassifier` (Laplace)
  - `neural_net.blood` — `MLPClassifier`, `MLPRegressor` (`f32` AVX2/FMA + AdamW + packed `sgemm`)
  - `pipeline.blood` — `ScalerPcaLogReg`, `ImputeScalePolyRidge`, `cross_val_logreg`
  - `extras.blood` — `DummyClassifier`, `DummyRegressor`, `GradientBoostingClassifier`, `mean_shift_fit_predict`, `FactorAnalysis`, `isomap_fit_transform`, `BernoulliRBM`, `cosine_similarity`, `quantile_transform_uniform`, `average_predictions`
  - `ergonomics.blood` — v0.2 Python-simple API: `ClassifData`/`RegData`, zero-dep CSV loaders (`load_csv_classif`/`load_csv_reg`), `.default()` + fluent `.with_*()` builders, `.score()`, `ClfPipeline`/`RegPipeline`, `cross_val_score_clf`, `classification_report`
  - `tests.blood` — Comprehensive unit test suites covering every module
  - `ergonomics_tests.blood` — Tests for v0.2 ergonomic APIs and CSV loading
- `notebooks/` — 5 runnable `Blood-Book` (`.bbook`) tutorials using `blood_sklearn` v0.2 + `blood_viz`
- `docs/` — Minimal Markdown docs (readable on GitHub and built into a website via `book.toml` + `mdbook`)
- `.github/workflows/mdbook.yml` — GitHub Actions workflow deploying mdBook to GitHub Pages
- `cuda/` — Vendored zero-header CUDA Driver + NVRTC + cuBLAS shim (`allow_ffi: true`)
- `gpu_sklearn/` — Optional GPU estimators (`gpu_kmeans_fit`, `gpu_mlp_train`, `gpu_ridge_fit`, `gpu_logreg_fit`, `gpu_kernel_ridge_fit`, `gpu_pca_fit`, `gpu_knn_predict`)
- `examples/` — Real dataset verification (`breast_cancer`, `wine`, `digits`, `diabetes`) + 15-workload CPU benchmark suite
- `scripts/` — `export_datasets.py`, `compare_sklearn.py`, and `build_docs_site.py`
- `assets/` — Benchmark visualizations

## Documentation
- Browse on GitHub: [docs/README.md](docs/README.md)
- mdBook website: built and deployed automatically via [.github/workflows/mdbook.yml](.github/workflows/mdbook.yml); add a `PAGES_TOKEN` repository secret with Pages write and repository administration permissions so the workflow can enable Pages on its first run.
- Local preview: `mdbook serve --open` (uses [book.toml](book.toml) and [docs/SUMMARY.md](docs/SUMMARY.md))
- Interactive tutorials: run with [`blood_book`](../blood_book/) (`./blood-book serve notebooks/01_classification.bbook`) and [`blood_viz`](../blood_viz/) inline SVG plots.

## Setup & Usage

Requires [Blood](https://blood-lang.org/) (`0.0.28+` tested). Python 3 with `scikit-learn`, `numpy`, and `scipy` is only needed to export shared benchmark datasets and run the Python comparison baseline.

```bash
# 1. Run pure-Blood unit tests (no Python or GPU needed)
blood test blood_sklearn

# 2. Export shared binary datasets from scikit-learn (written to scripts/data/)
python3 scripts/export_datasets.py

# 3. Build native AVX2/FMA release binaries (CPU: ~868 KB, GPU: ~609 KB)
BLOOD_CPU=native blood build examples.main --release -o ./blood_sklearn_cpu
BLOOD_CPU=native blood build gpu_sklearn.main --release -o ./blood_sklearn_gpu

# 4. Run the pure-Blood CPU verification & 15-workload benchmark suite
./blood_sklearn_cpu

# 5. Run the GPU suite (requires an NVIDIA GPU + libnvrtc/libcublas at runtime)
NVRTC=$(ls ~/.local/lib/python*/site-packages/nvidia/cuda_nvrtc/lib/libnvrtc.so.* | head -n 1)
CUBLAS=$(ls ~/.local/lib/python*/site-packages/nvidia/cublas/lib/libcublas.so.* | head -n 1)
BLOOD_NVRTC_PATH="$NVRTC" BLOOD_CUBLAS_PATH="$CUBLAS" ./blood_sklearn_gpu

# 6. Run the scikit-learn 1.9.1 baseline & parity comparator
python3 scripts/compare_sklearn.py
```

## License

[MIT](LICENSE) © 2026 Sourodip Roy
