#!/usr/bin/env python3
"""Fair, honest head-to-head comparison: scikit-learn 1.9.1 (Python 3.14 + OpenBLAS + Cython/OpenMP)
vs blood_sklearn (pure Blood AVX2/FMA + PoolTasks) and blood_sklearn GPU (GTX 1050 Ti via blood_cuda)."""
import os
import struct
import time
import numpy as np
from sklearn import (
    cluster,
    decomposition,
    discriminant_analysis,
    ensemble,
    kernel_ridge,
    linear_model,
    metrics,
    mixture,
    model_selection,
    naive_bayes,
    neighbors,
    neural_network,
    pipeline,
    preprocessing,
    svm,
)

DATA_DIR = "/home/souro/Documents/Codes/webdev/blood_sklearn/scripts/data"


def load_bin(name):
    path = os.path.join(DATA_DIR, f"{name}.bin")
    with open(path, "rb") as f:
        magic, n_rows, n_cols, kind = struct.unpack("<QQQQ", f.read(32))
        X = np.frombuffer(f.read(n_rows * n_cols * 8), dtype=np.float64).reshape(n_rows, n_cols).copy()
        if kind == 1:
            y = np.frombuffer(f.read(n_rows * 8), dtype=np.float64).copy()
        else:
            y = np.frombuffer(f.read(n_rows * 8), dtype=np.uint64).astype(np.int64).copy()
    return X, y


def ms(t0, t1):
    return (t1 - t0) * 1000.0


def verify_real():
    print("=== REAL DATASET VERIFICATION (scikit-learn 1.9.1) ===")
    bc_x, bc_y = load_bin("breast_cancer")
    xtr, xte, ytr, yte = model_selection.train_test_split(bc_x, bc_y, test_size=0.2, random_state=42)
    sc = preprocessing.StandardScaler()
    trs, tes = sc.fit_transform(xtr), sc.transform(xte)

    lr = linear_model.LogisticRegression(C=1.0, max_iter=200).fit(trs, ytr)
    print(f"VERIFY breast_cancer logreg acc={metrics.accuracy_score(yte, lr.predict(tes)):.4f} auc={metrics.roc_auc_score(yte, lr.predict_proba(tes)[:,1]):.4f}")
    rf = ensemble.RandomForestClassifier(n_estimators=100, max_depth=12, random_state=42, n_jobs=-1).fit(xtr, ytr)
    print(f"VERIFY breast_cancer rf acc={metrics.accuracy_score(yte, rf.predict(xte)):.4f}")
    hgb = ensemble.HistGradientBoostingClassifier(max_iter=100, learning_rate=0.1, max_depth=6, max_leaf_nodes=15, min_samples_leaf=10, random_state=42).fit(xtr, ytr)
    print(f"VERIFY breast_cancer histgbt acc={metrics.accuracy_score(yte, hgb.predict(xte)):.4f}")
    sv = svm.SVC(C=1.0, kernel="rbf", gamma="scale").fit(trs, ytr)
    print(f"VERIFY breast_cancer svc_rbf acc={metrics.accuracy_score(yte, sv.predict(tes)):.4f}")
    gnb = naive_bayes.GaussianNB().fit(xtr, ytr)
    print(f"VERIFY breast_cancer gnb acc={metrics.accuracy_score(yte, gnb.predict(xte)):.4f}")
    lda = discriminant_analysis.LinearDiscriminantAnalysis(solver="lsqr", shrinkage=0.05).fit(trs, ytr)
    print(f"VERIFY breast_cancer lda acc={metrics.accuracy_score(yte, lda.predict(tes)):.4f}")
    cvs = model_selection.cross_val_score(pipeline.make_pipeline(preprocessing.StandardScaler(), linear_model.LogisticRegression(C=1.0, max_iter=200)), bc_x, bc_y, cv=5)
    print(f"VERIFY breast_cancer cv5_logreg mean_acc={cvs.mean():.4f}")

    wx, wy = load_bin("wine")
    xtr, xte, ytr, yte = model_selection.train_test_split(wx, wy, test_size=0.25, random_state=42)
    p = pipeline.make_pipeline(preprocessing.StandardScaler(), decomposition.PCA(n_components=6), linear_model.LogisticRegression(C=1.0, max_iter=200)).fit(xtr, ytr)
    print(f"VERIFY wine pipe_scaler_pca_lr acc={metrics.accuracy_score(yte, p.predict(xte)):.4f}")
    scw = preprocessing.StandardScaler()
    kn = neighbors.KNeighborsClassifier(n_neighbors=5, weights="distance").fit(scw.fit_transform(xtr), ytr)
    print(f"VERIFY wine knn acc={metrics.accuracy_score(yte, kn.predict(scw.transform(xte))):.4f}")
    km = cluster.KMeans(n_clusters=3, n_init=10, random_state=42).fit(preprocessing.StandardScaler().fit_transform(wx))
    print(f"VERIFY wine kmeans ari={metrics.adjusted_rand_score(wy, km.labels_):.4f}")

    dx, dy = load_bin("digits")
    xtr, xte, ytr, yte = model_selection.train_test_split(dx, dy, test_size=0.2, random_state=42)
    scd = preprocessing.StandardScaler()
    trs, tes = scd.fit_transform(xtr), scd.transform(xte)
    lr = linear_model.LogisticRegression(C=1.0, max_iter=200).fit(trs, ytr)
    print(f"VERIFY digits logreg acc={metrics.accuracy_score(yte, lr.predict(tes)):.4f}")
    rf = ensemble.RandomForestClassifier(n_estimators=100, max_depth=16, random_state=42, n_jobs=-1).fit(xtr, ytr)
    print(f"VERIFY digits rf acc={metrics.accuracy_score(yte, rf.predict(xte)):.4f}")
    mlp = neural_network.MLPClassifier(hidden_layer_sizes=(128,), batch_size=64, max_iter=40, learning_rate_init=0.003, random_state=42).fit(trs, ytr)
    print(f"VERIFY digits mlp acc={metrics.accuracy_score(yte, mlp.predict(tes)):.4f}")
    kn = neighbors.KNeighborsClassifier(n_neighbors=5, weights="distance").fit(xtr, ytr)
    print(f"VERIFY digits knn acc={metrics.accuracy_score(yte, kn.predict(xte)):.4f}")
    pca = decomposition.PCA(n_components=10).fit(dx)
    print(f"VERIFY digits pca10 evr_sum={pca.explained_variance_ratio_.sum():.4f} evr0={pca.explained_variance_ratio_[0]:.4f}")

    dbx, dby = load_bin("diabetes")
    xtr, xte, ytr, yte = model_selection.train_test_split(dbx, dby, test_size=0.2, random_state=42)
    rg = linear_model.Ridge(alpha=0.1).fit(xtr, ytr)
    pr = rg.predict(xte)
    print(f"VERIFY diabetes ridge r2={metrics.r2_score(yte, pr):.4f} rmse={metrics.root_mean_squared_error(yte, pr):.4f}")
    br = linear_model.BayesianRidge().fit(xtr, ytr)
    print(f"VERIFY diabetes bayesian_ridge r2={metrics.r2_score(yte, br.predict(xte)):.4f}")


def run_benchmarks():
    print("\n=== COMPLEX ML BENCHMARKS (scikit-learn 1.9.1, n_jobs=-1 / OpenMP / OpenBLAS 6-thread) ===")

    # 1. HistGBT Classifier
    x, y = load_bin("bench_histgbt_cls")
    xtr, xte, ytr, yte = model_selection.train_test_split(x, y, test_size=0.2, random_state=42)
    t0 = time.perf_counter()
    m = ensemble.HistGradientBoostingClassifier(max_iter=100, learning_rate=0.1, max_depth=6, max_leaf_nodes=31, random_state=42).fit(xtr, ytr)
    t1 = time.perf_counter()
    p = m.predict(xte)
    t2 = time.perf_counter()
    print(f"BENCH histgbt_cls fit_ms={ms(t0,t1):.2f} pred_ms={ms(t1,t2):.2f} acc={metrics.accuracy_score(yte, p):.4f}")

    # 2. HistGBT Regressor
    x, y = load_bin("bench_histgbt_reg")
    xtr, xte, ytr, yte = model_selection.train_test_split(x, y, test_size=0.2, random_state=42)
    t0 = time.perf_counter()
    m = ensemble.HistGradientBoostingRegressor(max_iter=100, learning_rate=0.1, max_depth=6, max_leaf_nodes=31, random_state=42).fit(xtr, ytr)
    t1 = time.perf_counter()
    p = m.predict(xte)
    t2 = time.perf_counter()
    print(f"BENCH histgbt_reg fit_ms={ms(t0,t1):.2f} pred_ms={ms(t1,t2):.2f} r2={metrics.r2_score(yte, p):.4f}")

    # 3. RandomForest Classifier (n_jobs=-1 -> all 6 cores!)
    x, y = load_bin("bench_rf_cls")
    xtr, xte, ytr, yte = model_selection.train_test_split(x, y, test_size=0.2, random_state=42)
    t0 = time.perf_counter()
    m = ensemble.RandomForestClassifier(n_estimators=60, max_depth=12, random_state=42, n_jobs=-1).fit(xtr, ytr)
    t1 = time.perf_counter()
    p = m.predict(xte)
    t2 = time.perf_counter()
    print(f"BENCH random_forest fit_ms={ms(t0,t1):.2f} pred_ms={ms(t1,t2):.2f} acc={metrics.accuracy_score(yte, p):.4f}")

    # 4. ExtraTrees Classifier (n_jobs=-1)
    t0 = time.perf_counter()
    m = ensemble.ExtraTreesClassifier(n_estimators=60, max_depth=14, random_state=42, n_jobs=-1).fit(xtr, ytr)
    t1 = time.perf_counter()
    p = m.predict(xte)
    t2 = time.perf_counter()
    print(f"BENCH extra_trees fit_ms={ms(t0,t1):.2f} pred_ms={ms(t1,t2):.2f} acc={metrics.accuracy_score(yte, p):.4f}")

    # 5. LogisticRegression L-BFGS (50k x 64)
    x, y = load_bin("bench_logreg")
    xtr, xte, ytr, yte = model_selection.train_test_split(x, y, test_size=0.2, random_state=42)
    sc = preprocessing.StandardScaler()
    trs, tes = sc.fit_transform(xtr), sc.transform(xte)
    t0 = time.perf_counter()
    m = linear_model.LogisticRegression(C=1.0, max_iter=100, tol=1e-4, solver="lbfgs").fit(trs, ytr)
    t1 = time.perf_counter()
    print(f"BENCH logreg_lbfgs fit_ms={ms(t0,t1):.2f} acc={metrics.accuracy_score(yte, m.predict(tes)):.4f}")

    # 6. Ridge (80k x 128)
    x, y = load_bin("bench_ridge")
    xtr, xte, ytr, yte = model_selection.train_test_split(x, y, test_size=0.2, random_state=42)
    t0 = time.perf_counter()
    m = linear_model.Ridge(alpha=1.0, solver="cholesky").fit(xtr, ytr)
    t1 = time.perf_counter()
    print(f"BENCH ridge fit_ms={ms(t0,t1):.2f} r2={metrics.r2_score(yte, m.predict(xte)):.4f}")

    # 7. KMeans (40k x 32, K=16)
    x, y = load_bin("bench_kmeans")
    t0 = time.perf_counter()
    m = cluster.KMeans(n_clusters=16, max_iter=30, n_init=1, random_state=42).fit(x)
    t1 = time.perf_counter()
    print(f"BENCH kmeans fit_ms={ms(t0,t1):.2f} inertia={m.inertia_:.2f} ari={metrics.adjusted_rand_score(y, m.labels_):.4f}")

    # 8. PCA (50k x 64, K=16)
    x, _ = load_bin("bench_pca")
    t0 = time.perf_counter()
    m = decomposition.PCA(n_components=16, random_state=42)
    _ = m.fit_transform(x)
    t1 = time.perf_counter()
    print(f"BENCH pca fit_ms={ms(t0,t1):.2f} ev0={m.explained_variance_[0]:.4f}")

    # 9. KNN (4k train, 1k query, D=32, K=7)
    x, y = load_bin("bench_knn")
    xtr, xte, ytr, yte = model_selection.train_test_split(x, y, test_size=0.2, random_state=42)
    m = neighbors.KNeighborsClassifier(n_neighbors=7, n_jobs=-1).fit(xtr, ytr)
    t0 = time.perf_counter()
    p = m.predict(xte)
    t1 = time.perf_counter()
    print(f"BENCH knn pred_ms={ms(t0,t1):.2f} acc={metrics.accuracy_score(yte, p):.4f}")

    # 10. GaussianMixture Diag (10k x 16, K=8)
    x, y = load_bin("bench_gmm")
    t0 = time.perf_counter()
    m = mixture.GaussianMixture(n_components=8, covariance_type="diag", max_iter=30, random_state=42).fit(x)
    p = m.predict(x)
    t1 = time.perf_counter()
    print(f"BENCH gmm_diag fit_ms={ms(t0,t1):.2f} ari={metrics.adjusted_rand_score(y, p):.4f}")

    # 11. MLPClassifier (16k x 64, H=128, C=10, batch=128, 12 epochs)
    x, y = load_bin("bench_mlp")
    xtr, xte, ytr, yte = model_selection.train_test_split(x, y, test_size=0.2, random_state=42)
    t0 = time.perf_counter()
    m = neural_network.MLPClassifier(hidden_layer_sizes=(128,), batch_size=128, max_iter=12, learning_rate_init=0.003, random_state=42, early_stopping=False).fit(xtr, ytr)
    t1 = time.perf_counter()
    print(f"BENCH mlp_cpu fit_ms={ms(t0,t1):.2f} acc={metrics.accuracy_score(yte, m.predict(xte)):.4f}")

    # 12. KernelRidge RBF (1500 x 20)
    x, y = load_bin("bench_krr")
    xtr, xte, ytr, yte = model_selection.train_test_split(x, y, test_size=0.2, random_state=42)
    t0 = time.perf_counter()
    m = kernel_ridge.KernelRidge(alpha=0.1, kernel="rbf", gamma=0.05).fit(xtr, ytr)
    t1 = time.perf_counter()
    print(f"BENCH kernel_ridge fit_ms={ms(t0,t1):.2f} r2={metrics.r2_score(yte, m.predict(xte)):.4f}")

    # 13. SVC RBF (600 moons)
    x, y = load_bin("bench_svc")
    xtr, xte, ytr, yte = model_selection.train_test_split(x, y, test_size=0.2, random_state=42)
    t0 = time.perf_counter()
    m = svm.SVC(C=2.0, kernel="rbf", gamma=2.0).fit(xtr, ytr)
    t1 = time.perf_counter()
    print(f"BENCH svc_rbf fit_ms={ms(t0,t1):.2f} acc={metrics.accuracy_score(yte, m.predict(xte)):.4f}")

    # 14. Lasso (8k x 100)
    x, y = load_bin("bench_lasso")
    xtr, xte, ytr, yte = model_selection.train_test_split(x, y, test_size=0.2, random_state=42)
    t0 = time.perf_counter()
    m = linear_model.Lasso(alpha=0.5, max_iter=100, tol=1e-4).fit(xtr, ytr)
    t1 = time.perf_counter()
    print(f"BENCH lasso fit_ms={ms(t0,t1):.2f} r2={metrics.r2_score(yte, m.predict(xte)):.4f}")

    # 15. IsolationForest (10k x 24, 100 trees, max_samples=256)
    x, _ = load_bin("bench_rf_cls")
    t0 = time.perf_counter()
    m = ensemble.IsolationForest(n_estimators=100, max_samples=256, random_state=42, n_jobs=-1).fit(x)
    t1 = time.perf_counter()
    print(f"BENCH isolation_forest fit_ms={ms(t0,t1):.2f}")

    # === LARGE-SCALE BENCHMARKS matching gpu_sklearn (sklearn CPU!) ===
    print("\n=== LARGE-SCALE SKLEARN CPU BASELINES (vs blood_sklearn GPU GTX 1050 Ti) ===")
    rng = np.random.default_rng(42)

    # KMeans 50k x 64, K=32, 25 iters
    N, D, K = 50000, 64, 32
    y_k = np.arange(N) % K
    x_k = (y_k[:, None] * 2.0 + rng.standard_normal((N, D)) * 0.5).astype(np.float32)
    t0 = time.perf_counter()
    km = cluster.KMeans(n_clusters=K, init="random", max_iter=25, n_init=1, tol=0.0, random_state=42).fit(x_k)
    t1 = time.perf_counter()
    print(f"BENCH large_kmeans_sklearn N={N} D={D} K={K} iters=25 ms={ms(t0,t1):.2f} inertia={km.inertia_:.1f}")

    # MLP 32768 x 128 -> 256 -> 10, batch=256, epochs=15
    N, D, C = 32768, 128, 10
    y_m = np.arange(N) % C
    x_m = rng.standard_normal((N, D)).astype(np.float32)
    cols = np.arange(D) % C
    x_m += (cols[None, :] == y_m[:, None]).astype(np.float32) * 2.0
    t0 = time.perf_counter()
    mlp = neural_network.MLPClassifier(hidden_layer_sizes=(256,), batch_size=256, max_iter=15, learning_rate_init=0.002, random_state=42, early_stopping=False).fit(x_m, y_m)
    t1 = time.perf_counter()
    print(f"BENCH large_mlp_sklearn N={N} D={D} H=256 C={C} epochs=15 ms={ms(t0,t1):.2f} acc={metrics.accuracy_score(y_m[:1000], mlp.predict(x_m[:1000])):.4f}")

    # Ridge 100k x 256
    N, D = 100000, 256
    x_r = rng.standard_normal((N, D)).astype(np.float32)
    w_t = rng.standard_normal(D).astype(np.float32)
    y_r = x_r @ w_t + rng.standard_normal(N).astype(np.float32) * 0.5
    y_b = (x_r @ w_t >= 0).astype(np.int64)
    t0 = time.perf_counter()
    rg = linear_model.Ridge(alpha=1.0, solver="cholesky").fit(x_r, y_r)
    t1 = time.perf_counter()
    print(f"BENCH large_ridge_sklearn N={N} D={D} ms={ms(t0,t1):.2f} max_w_err={np.max(np.abs(rg.coef_ - w_t)):.5f}")

    # LogReg 100k x 256
    t0 = time.perf_counter()
    lr = linear_model.LogisticRegression(C=1.0, max_iter=200, solver="lbfgs").fit(x_r, y_b)
    t1 = time.perf_counter()
    print(f"BENCH large_logreg_sklearn N={N} D={D} ms={ms(t0,t1):.2f} acc={metrics.accuracy_score(y_b[:2000], lr.predict(x_r[:2000])):.4f}")

    # KernelRidge 2048 x 64
    N, D = 2048, 64
    x_kr = rng.standard_normal((N, D)).astype(np.float32)
    y_kr = np.sum(np.sin(x_kr[:, :5]), axis=1).astype(np.float64)
    t0 = time.perf_counter()
    krr = kernel_ridge.KernelRidge(alpha=0.1, kernel="rbf", gamma=0.05).fit(x_kr, y_kr)
    t1 = time.perf_counter()
    print(f"BENCH large_krr_sklearn N={N} D={D} ms={ms(t0,t1):.2f}")

    # PCA 100k x 128, K=16
    x_p = x_r[:, :128].copy()
    t0 = time.perf_counter()
    pca = decomposition.PCA(n_components=16, random_state=42).fit(x_p)
    t1 = time.perf_counter()
    print(f"BENCH large_pca_sklearn N=100000 D=128 K=16 ms={ms(t0,t1):.2f} ev0={pca.explained_variance_[0]:.4f}")


if __name__ == "__main__":
    verify_real()
    run_benchmarks()
