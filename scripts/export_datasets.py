#!/usr/bin/env python3
"""Export real sklearn datasets & shared large-scale ML benchmark datasets
to compact little-endian binary files for exact parity & fair speed comparisons
between blood_sklearn and scikit-learn 1.9.1."""
import os
import struct
import numpy as np
from sklearn import datasets

OUT_DIR = "/home/souro/Documents/Codes/webdev/blood_sklearn/scripts/data"
os.makedirs(OUT_DIR, exist_ok=True)
MAGIC = 0x42534B4C44415441  # "BSKLDATA"


def save_bin(name, X, y, is_reg=False):
    X = np.ascontiguousarray(X, dtype=np.float64)
    n_rows, n_cols = X.shape
    kind = 1 if is_reg else 0
    path = os.path.join(OUT_DIR, f"{name}.bin")
    with open(path, "wb") as f:
        f.write(struct.pack("<QQQQ", MAGIC, n_rows, n_cols, kind))
        f.write(X.tobytes())
        if is_reg:
            f.write(np.ascontiguousarray(y, dtype=np.float64).tobytes())
        else:
            f.write(np.ascontiguousarray(y, dtype=np.uint64).tobytes())
    print(f"wrote {path}: shape=({n_rows}, {n_cols}) kind={'reg' if is_reg else 'cls'}")


# 1. Real scikit-learn datasets (parity verification!)
bc = datasets.load_breast_cancer()
save_bin("breast_cancer", bc.data, bc.target, is_reg=False)

wine = datasets.load_wine()
save_bin("wine", wine.data, wine.target, is_reg=False)

digits = datasets.load_digits()
save_bin("digits", digits.data, digits.target, is_reg=False)

diab = datasets.load_diabetes()
save_bin("diabetes", diab.data, diab.target, is_reg=True)

# 2. Complex ML Benchmark datasets (exact same bytes for Blood & Python!)
X_hgb_c, y_hgb_c = datasets.make_classification(
    n_samples=20000, n_features=32, n_informative=18, n_redundant=6,
    n_classes=2, class_sep=1.1, random_state=42,
)
save_bin("bench_histgbt_cls", X_hgb_c, y_hgb_c, is_reg=False)

X_hgb_r, y_hgb_r = datasets.make_friedman1(n_samples=25000, n_features=20, noise=0.5, random_state=42)
save_bin("bench_histgbt_reg", X_hgb_r, y_hgb_r, is_reg=True)

X_rf, y_rf = datasets.make_classification(
    n_samples=10000, n_features=24, n_informative=14, n_redundant=4,
    n_classes=3, class_sep=1.2, random_state=42,
)
save_bin("bench_rf_cls", X_rf, y_rf, is_reg=False)

X_lr, y_lr = datasets.make_classification(
    n_samples=50000, n_features=64, n_informative=32, n_redundant=8,
    n_classes=2, class_sep=1.5, random_state=42,
)
save_bin("bench_logreg", X_lr, y_lr, is_reg=False)

X_ridge, y_ridge = datasets.make_regression(
    n_samples=80000, n_features=128, n_informative=64, noise=2.0, random_state=42,
)
save_bin("bench_ridge", X_ridge, y_ridge, is_reg=True)

X_km, y_km = datasets.make_blobs(
    n_samples=40000, n_features=32, centers=16, cluster_std=1.2, random_state=42,
)
save_bin("bench_kmeans", X_km, y_km, is_reg=False)

X_pca = np.random.default_rng(42).standard_normal((50000, 64))
save_bin("bench_pca", X_pca, np.zeros(50000, dtype=np.uint64), is_reg=False)

X_knn, y_knn = datasets.make_classification(
    n_samples=5000, n_features=32, n_informative=16, n_classes=5, class_sep=1.5, random_state=42,
)
save_bin("bench_knn", X_knn, y_knn, is_reg=False)

X_gmm, y_gmm = datasets.make_blobs(
    n_samples=10000, n_features=16, centers=8, cluster_std=1.0, random_state=42,
)
save_bin("bench_gmm", X_gmm, y_gmm, is_reg=False)

X_mlp, y_mlp = datasets.make_classification(
    n_samples=16384, n_features=64, n_informative=32, n_classes=10, n_clusters_per_class=1,
    class_sep=2.0, random_state=42,
)
save_bin("bench_mlp", X_mlp, y_mlp, is_reg=False)

X_kr, y_kr = datasets.make_friedman1(n_samples=1500, n_features=20, noise=0.2, random_state=42)
save_bin("bench_krr", X_kr, y_kr, is_reg=True)

X_svc, y_svc = datasets.make_moons(n_samples=600, noise=0.15, random_state=42)
save_bin("bench_svc", X_svc, y_svc, is_reg=False)

X_lasso, y_lasso = datasets.make_regression(
    n_samples=8000, n_features=100, n_informative=20, noise=0.5, random_state=42,
)
save_bin("bench_lasso", X_lasso, y_lasso, is_reg=True)
