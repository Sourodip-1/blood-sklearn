# 04 — Model Comparison & Cross-Validation

Benchmark 4 models with 5-fold stratified cross-validation using `cross_val_score_clf` and plot mean accuracies as a bar chart.

```blood
let data = blood_sklearn.make_classification_data(360u64, 12u64, 3u64, 99u64)
let s_lr = blood_sklearn.mean_f64(blood_sklearn.cross_val_score_clf(.LogReg { c_reg: 1.0f64, max_iter: 150u64 }, true, data.x, data.y.view_of(), 5u64, 42u64).view_of())
let s_rf = blood_sklearn.mean_f64(blood_sklearn.cross_val_score_clf(.RF { n_estimators: 40u64, max_depth: 10u64, seed: 42u64 }, false, data.x, data.y.view_of(), 5u64, 42u64).view_of())
let s_hgb = blood_sklearn.mean_f64(blood_sklearn.cross_val_score_clf(.HistGBT { max_iter: 40u64, lr: 0.1f64, max_depth: 5u64 }, false, data.x, data.y.view_of(), 5u64, 42u64).view_of())
let s_gnb = blood_sklearn.mean_f64(blood_sklearn.cross_val_score_clf(.GNB, false, data.x, data.y.view_of(), 5u64, 42u64).view_of())
let names: Vec<str> = ["LogReg", "RandomForest", "HistGBT", "GaussianNB"]
let vals: Vec<f64> = [s_lr, s_rf, s_hgb, s_gnb]
book_svg(viz.bar_chart("5-Fold Stratified CV Accuracy", "mean accuracy", names.view_of(), vals.view_of()))?
```

<svg xmlns="http://www.w3.org/2000/svg" width="640" height="216" viewBox="0 0 640 216" role="img"><rect width="640" height="216" rx="10" fill="#0f172a" stroke="#1e293b" stroke-width="1"/><text x="24" y="30" fill="#f1f5f9" font-family="system-ui,-apple-system,sans-serif" font-size="15" font-weight="700">5-Fold Stratified CV Accuracy</text><text x="146.00" y="64.00" text-anchor="end" fill="#cbd5e1" font-family="ui-monospace,monospace" font-size="11.5">LogReg</text><rect x="156.00" y="52.00" width="403.47" height="18" rx="4" fill="#f43f5e"/><text x="567.47" y="64.50" fill="#e2e8f0" font-family="ui-monospace,monospace" font-size="11">0.99</text><text x="146.00" y="94.00" text-anchor="end" fill="#cbd5e1" font-family="ui-monospace,monospace" font-size="11.5">RandomForest</text><rect x="156.00" y="82.00" width="401.20" height="18" rx="4" fill="#14b8a6"/><text x="565.20" y="94.50" fill="#e2e8f0" font-family="ui-monospace,monospace" font-size="11">0.98</text><text x="146.00" y="124.00" text-anchor="end" fill="#cbd5e1" font-family="ui-monospace,monospace" font-size="11.5">HistGBT</text><rect x="156.00" y="112.00" width="398.93" height="18" rx="4" fill="#3b82f6"/><text x="562.93" y="124.50" fill="#e2e8f0" font-family="ui-monospace,monospace" font-size="11">0.98</text><text x="146.00" y="154.00" text-anchor="end" fill="#cbd5e1" font-family="ui-monospace,monospace" font-size="11.5">GaussianNB</text><rect x="156.00" y="142.00" width="401.20" height="18" rx="4" fill="#f59e0b"/><text x="565.20" y="154.50" fill="#e2e8f0" font-family="ui-monospace,monospace" font-size="11">0.98</text><text x="360.00" y="202.00" text-anchor="middle" fill="#94a3b8" font-family="system-ui,sans-serif" font-size="11.5">mean accuracy</text></svg>

