# API Cheat Sheet

Compact overview of the flagship `blood_sklearn` API (v0.2 ergonomics + v0.1 core).

## Data & Splits
- `make_classification_data(n, d, classes, seed) -> ClassifData`
- `make_regression_data(n, d, noise, seed) -> RegData`
- `make_moons_data(n, noise, seed) -> ClassifData`
- `make_blobs_data(n, d, centers, seed) -> ClassifData`
- `ClassifData.split(test_size, seed) -> (ClassifData, ClassifData)`
- `RegData.split(test_size, seed) -> (RegData, RegData)`
- `load_csv_classif(path, target_col, has_header) -> ClassifData`
- `load_csv_reg(path, target_col, has_header) -> RegData`
- `load_classif_bin(path)` / `load_reg_bin(path)`

## Preprocessing & Feature Engineering
- `StandardScaler`, `MinMaxScaler`, `RobustScaler`, `MaxAbsScaler`
- `normalize_rows`, `binarize`, `LabelEncoder`, `OneHotEncoder`, `ordinal_encode`
- `PolynomialFeatures`, `SimpleImputer`, `VarianceThreshold`, `SelectKBest`, `KBinsDiscretizer`, `TfidfVectorizer`

## Pipelines & Cross-Validation
- `ClfPipeline.new()` + `.impute()` `.impute_median()` `.scale()` `.minmax()` `.robust()` `.pca(k)` + `.logreg(c)` `.rf(n)` `.histgbt(n)` `.knn(k)` `.svc(c)` `.gnb()`
- `RegPipeline.new()` + `.impute()` `.scale()` `.minmax()` `.pca(k)` + `.linreg()` `.ridge(a)` `.lasso(a)` `.rf(n)` `.histgbt(n)`
- `cross_val_score_clf(head, scale_features, x, y, n_splits, seed)`
- `classification_report(y_true, y_pred) -> str`

## Linear Models (`.default()`, `.with_*()`, `.fit()`, `.predict()`, `.score()`)
- `LinearRegression.default()`
- `Ridge.default().with_alpha(a).with_intercept(bool)` (fused zero-copy `dsyrk` / Woodbury dual)
- `Lasso.default().with_alpha(a).with_max_iter(n)`
- `LogisticRegression.default().with_c(c).with_max_iter(n).with_tol(t)` (L-BFGS)
- `RidgeCV`, `RidgeClassifier`, `ElasticNet`, `SGDClassifier`, `SGDRegressor`, `Perceptron_fit`, `PassiveAggressiveClassifier`, `HuberRegressor`, `BayesianRidge`, `OrthogonalMatchingPursuit`

## Trees & Ensembles
- `DecisionTreeClassifier.default().with_max_depth(d).with_criterion(.Gini|.Entropy)`
- `DecisionTreeRegressor.default().with_max_depth(d)`
- `RandomForestClassifier.default().with_trees(n).with_max_depth(d).with_extra_trees(bool)`
- `RandomForestRegressor.default().with_trees(n).with_max_depth(d)`
- `HistGradientBoostingClassifier.default().with_max_iter(n).with_lr(lr).with_max_depth(d)`
- `HistGradientBoostingRegressor.default().with_max_iter(n).with_lr(lr).with_max_depth(d)`
- `GradientBoostingRegressor`, `GradientBoostingClassifier`, `AdaBoostClassifier`, `IsolationForest`

## Clustering, Mixtures, Decomposition & Neighbors
- `KMeans.default(k).with_n_init(n).fit_predict(x)` (greedy `k-means++`)
- `MiniBatchKMeans`, `dbscan_fit_predict`, `agglomerative_fit_predict`, `spectral_clustering`
- `GaussianMixture` (Full/Diag EM, BIC)
- `PCA.default(k)` (fused zero-copy centering + `eigh_jacobi`)
- `TruncatedSVD`, `NMF`, `FastICA`, `LinearDiscriminantAnalysis`, `QuadraticDiscriminantAnalysis`, `tsne_fit_transform`
- `KNeighborsClassifier.default().with_k(k).with_distance_weights(bool)`, `KNeighborsRegressor`, `KDTree`, `KernelDensity`, `LocalOutlierFactor`

## SVM, Kernel, Bayes, GP & Neural Nets
- `SVC.default().with_c(c).with_kernel(.Rbf|.Linear|.Poly).with_gamma(g)`
- `SVR`, `LinearSVC`, `KernelRidge` (`cholesky_par`), `RBFSampler`, `Nystroem`
- `GaussianNB.default()`, `MultinomialNB`, `BernoulliNB`, `ComplementNB`
- `GaussianProcessRegressor`, `GaussianProcessClassifier`
- `MLPClassifier.default().with_hidden(h).with_epochs(e).with_lr(lr)`, `MLPRegressor`

## Metrics
- Classification: `accuracy_score`, `f1_macro_score`, `precision_binary`, `recall_binary`, `f1_binary`, `roc_auc_score`, `log_loss_score`, `confusion_matrix`, `classification_report`
- Regression: `mean_squared_error`, `root_mean_squared_error`, `mean_absolute_error`, `r2_score`, `explained_variance_score`
- Clustering: `adjusted_rand_score`, `silhouette_score`
