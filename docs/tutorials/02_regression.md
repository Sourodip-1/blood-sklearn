# 02 — Regression & Regularization

Compare `Ridge.default().with_alpha(...)` and `Lasso.default().with_alpha(...)` on synthetic regression data and visualize the residual distribution.

```blood
let (tr, te) = blood_sklearn.make_regression_data(500u64, 12u64, 1.5f64, 7u64).split(0.2f64, 7u64)
let ridge = blood_sklearn.Ridge.default().with_alpha(0.5f64)
ridge.fit(tr.x, tr.y.view_of())?
let lasso = blood_sklearn.Lasso.default().with_alpha(0.2f64)
lasso.fit(tr.x, tr.y.view_of())
std.sys.Stdio.write_out("Ridge R2 = ${ridge.score(te.x, te.y.view_of())}\n")?
std.sys.Stdio.write_out("Lasso R2 = ${lasso.score(te.x, te.y.view_of())}\n")?
```

```text
Ridge R2 = 0.9999367321110387
Lasso R2 = 0.9999214947961099
```

```blood
let preds = ridge.predict(te.x)
let resid: Vec<f64> = Vec.with_capacity<f64>(preds.len())
for i in 0u64..preds.len() { resid.push(te.y[i] - preds[i]) }
book_svg(viz.histogram("Ridge Residual Distribution", "y - y_hat", resid.view_of(), 12u64))?
```

<svg xmlns="http://www.w3.org/2000/svg" width="640" height="340" viewBox="0 0 640 340" role="img"><rect width="640" height="340" rx="10" fill="#0f172a" stroke="#1e293b" stroke-width="1"/><text x="24" y="30" fill="#f1f5f9" font-family="system-ui,-apple-system,sans-serif" font-size="15" font-weight="700">Ridge Residual Distribution</text><line x1="60.00" y1="288.00" x2="612.00" y2="288.00" stroke="#1e293b" stroke-width="1"/><line x1="60.00" y1="48.00" x2="60.00" y2="288.00" stroke="#1e293b" stroke-width="1"/><text x="52.00" y="292.00" text-anchor="end" fill="#94a3b8" font-family="ui-monospace,monospace" font-size="10.5">0.00</text><text x="60.00" y="304.00" text-anchor="middle" fill="#94a3b8" font-family="ui-monospace,monospace" font-size="10.5">-5.57</text><line x1="60.00" y1="228.00" x2="612.00" y2="228.00" stroke="#1e293b" stroke-width="1"/><line x1="198.00" y1="48.00" x2="198.00" y2="288.00" stroke="#1e293b" stroke-width="1"/><text x="52.00" y="232.00" text-anchor="end" fill="#94a3b8" font-family="ui-monospace,monospace" font-size="10.5">5.25</text><text x="198.00" y="304.00" text-anchor="middle" fill="#94a3b8" font-family="ui-monospace,monospace" font-size="10.5">-3.07</text><line x1="60.00" y1="168.00" x2="612.00" y2="168.00" stroke="#1e293b" stroke-width="1"/><line x1="336.00" y1="48.00" x2="336.00" y2="288.00" stroke="#1e293b" stroke-width="1"/><text x="52.00" y="172.00" text-anchor="end" fill="#94a3b8" font-family="ui-monospace,monospace" font-size="10.5">10.50</text><text x="336.00" y="304.00" text-anchor="middle" fill="#94a3b8" font-family="ui-monospace,monospace" font-size="10.5">-0.56</text><line x1="60.00" y1="108.00" x2="612.00" y2="108.00" stroke="#1e293b" stroke-width="1"/><line x1="474.00" y1="48.00" x2="474.00" y2="288.00" stroke="#1e293b" stroke-width="1"/><text x="52.00" y="112.00" text-anchor="end" fill="#94a3b8" font-family="ui-monospace,monospace" font-size="10.5">15.75</text><text x="474.00" y="304.00" text-anchor="middle" fill="#94a3b8" font-family="ui-monospace,monospace" font-size="10.5">1.94</text><line x1="60.00" y1="48.00" x2="612.00" y2="48.00" stroke="#1e293b" stroke-width="1"/><line x1="612.00" y1="48.00" x2="612.00" y2="288.00" stroke="#1e293b" stroke-width="1"/><text x="52.00" y="52.00" text-anchor="end" fill="#94a3b8" font-family="ui-monospace,monospace" font-size="10.5">21.00</text><text x="612.00" y="304.00" text-anchor="middle" fill="#94a3b8" font-family="ui-monospace,monospace" font-size="10.5">4.44</text><rect x="60.00" y="48.00" width="552.00" height="240.00" fill="none" stroke="#334155" stroke-width="1.2"/><text x="336.00" y="324.00" text-anchor="middle" fill="#cbd5e1" font-family="system-ui,sans-serif" font-size="12">y - y_hat</text><text x="16" y="168.00" text-anchor="middle" fill="#cbd5e1" font-family="system-ui,sans-serif" font-size="12" transform="rotate(-90 16 168.00)">count</text><rect x="61.00" y="276.57" width="44.00" height="11.43" rx="2" fill="#14b8a6" fill-opacity="0.88"/><rect x="107.00" y="276.57" width="44.00" height="11.43" rx="2" fill="#14b8a6" fill-opacity="0.88"/><rect x="153.00" y="288.00" width="44.00" height="0.00" rx="2" fill="#14b8a6" fill-opacity="0.88"/><rect x="199.00" y="253.71" width="44.00" height="34.29" rx="2" fill="#14b8a6" fill-opacity="0.88"/><rect x="245.00" y="150.86" width="44.00" height="137.14" rx="2" fill="#14b8a6" fill-opacity="0.88"/><rect x="291.00" y="48.00" width="44.00" height="240.00" rx="2" fill="#14b8a6" fill-opacity="0.88"/><rect x="337.00" y="93.71" width="44.00" height="194.29" rx="2" fill="#14b8a6" fill-opacity="0.88"/><rect x="383.00" y="48.00" width="44.00" height="240.00" rx="2" fill="#14b8a6" fill-opacity="0.88"/><rect x="429.00" y="116.57" width="44.00" height="171.43" rx="2" fill="#14b8a6" fill-opacity="0.88"/><rect x="475.00" y="208.00" width="44.00" height="80.00" rx="2" fill="#14b8a6" fill-opacity="0.88"/><rect x="521.00" y="276.57" width="44.00" height="11.43" rx="2" fill="#14b8a6" fill-opacity="0.88"/><rect x="567.00" y="276.57" width="44.00" height="11.43" rx="2" fill="#14b8a6" fill-opacity="0.88"/></svg>

