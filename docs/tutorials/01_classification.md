# 01 — Classification & Confusion Matrix

Train a `StandardScaler -> PCA -> LogisticRegression` pipeline in **6 lines** using `blood_sklearn` v0.2 and render the confusion matrix purely in Blood with `blood_viz`.

```blood
let (tr, te) = blood_sklearn.make_classification_data(600u64, 16u64, 3u64, 42u64).split(0.25f64, 42u64)
let pipe = blood_sklearn.ClfPipeline.new().scale().pca(8u64).logreg(1.0f64)
pipe.fit(tr.x, tr.y.view_of())
let preds = pipe.predict(te.x)
let acc = pipe.score(te.x, te.y.view_of())
std.sys.Stdio.write_out(blood_sklearn.classification_report(te.y.view_of(), preds.view_of()))?
std.sys.Stdio.write_out("score() = $acc\n")?
```

```text
class | precision | recall   | f1       | support
------+-----------+----------+----------+--------
  0   | 1.0 | 1.0 | 1.0 | 44
  1   | 1.0 | 1.0 | 1.0 | 55
  2   | 1.0 | 1.0 | 1.0 | 51
------+-----------+----------+----------+--------
macro | 1.0 | 1.0 | 1.0 | 150
accuracy = 1.0
score() = 1.0
```

```blood
let cm = blood_sklearn.confusion_matrix(te.y.view_of(), preds.view_of(), 3u64)
book_svg(viz.confusion_matrix_svg("Confusion Matrix (3-Class)", cm.view_of(), 3u64))?
```

<svg xmlns="http://www.w3.org/2000/svg" width="272" height="272" viewBox="0 0 272 272" role="img"><rect width="272" height="272" rx="10" fill="#0f172a" stroke="#1e293b" stroke-width="1"/><text x="24" y="30" fill="#f1f5f9" font-family="system-ui,-apple-system,sans-serif" font-size="15" font-weight="700">Confusion Matrix (3-Class)</text><text x="62" y="88" text-anchor="end" fill="#94a3b8" font-family="ui-monospace,monospace" font-size="11">T0</text><text x="100" y="242" text-anchor="middle" fill="#94a3b8" font-family="ui-monospace,monospace" font-size="11">P0</text><rect x="72" y="56" width="52" height="52" rx="6" fill="#14b8a6" fill-opacity="0.80"/><text x="98" y="86" text-anchor="middle" fill="#f8fafc" font-family="ui-monospace,monospace" font-size="13" font-weight="700">44</text><rect x="128" y="56" width="52" height="52" rx="6" fill="#f43f5e" fill-opacity="0.12"/><text x="154" y="86" text-anchor="middle" fill="#f8fafc" font-family="ui-monospace,monospace" font-size="13" font-weight="700">0</text><rect x="184" y="56" width="52" height="52" rx="6" fill="#f43f5e" fill-opacity="0.12"/><text x="210" y="86" text-anchor="middle" fill="#f8fafc" font-family="ui-monospace,monospace" font-size="13" font-weight="700">0</text><text x="62" y="144" text-anchor="end" fill="#94a3b8" font-family="ui-monospace,monospace" font-size="11">T1</text><text x="156" y="242" text-anchor="middle" fill="#94a3b8" font-family="ui-monospace,monospace" font-size="11">P1</text><rect x="72" y="112" width="52" height="52" rx="6" fill="#f43f5e" fill-opacity="0.12"/><text x="98" y="142" text-anchor="middle" fill="#f8fafc" font-family="ui-monospace,monospace" font-size="13" font-weight="700">0</text><rect x="128" y="112" width="52" height="52" rx="6" fill="#14b8a6" fill-opacity="0.97"/><text x="154" y="142" text-anchor="middle" fill="#f8fafc" font-family="ui-monospace,monospace" font-size="13" font-weight="700">55</text><rect x="184" y="112" width="52" height="52" rx="6" fill="#f43f5e" fill-opacity="0.12"/><text x="210" y="142" text-anchor="middle" fill="#f8fafc" font-family="ui-monospace,monospace" font-size="13" font-weight="700">0</text><text x="62" y="200" text-anchor="end" fill="#94a3b8" font-family="ui-monospace,monospace" font-size="11">T2</text><text x="212" y="242" text-anchor="middle" fill="#94a3b8" font-family="ui-monospace,monospace" font-size="11">P2</text><rect x="72" y="168" width="52" height="52" rx="6" fill="#f43f5e" fill-opacity="0.12"/><text x="98" y="198" text-anchor="middle" fill="#f8fafc" font-family="ui-monospace,monospace" font-size="13" font-weight="700">0</text><rect x="128" y="168" width="52" height="52" rx="6" fill="#f43f5e" fill-opacity="0.12"/><text x="154" y="198" text-anchor="middle" fill="#f8fafc" font-family="ui-monospace,monospace" font-size="13" font-weight="700">0</text><rect x="184" y="168" width="52" height="52" rx="6" fill="#14b8a6" fill-opacity="0.91"/><text x="210" y="198" text-anchor="middle" fill="#f8fafc" font-family="ui-monospace,monospace" font-size="13" font-weight="700">51</text><text x="156" y="262" text-anchor="middle" fill="#cbd5e1" font-family="system-ui,sans-serif" font-size="11.5">Predicted class</text></svg>

