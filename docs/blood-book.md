# `Blood-Book` & `blood_viz`

**`Blood-Book`** (`../blood_book/`) is a compiled, Jupyter-style `.bbook` notebook with zero Python, Node, or Electron dependencies. **`blood_viz`** (`../blood_viz/`) renders crisp inline SVG charts directly inside notebook cells.

## Key Features
- **`.bbook` format:** Pretty JSON storing Markdown & Blood cells, timings, prefix hashes, and rich outputs.
- **Prefix-hash caching:** Unchanged upstream cells return cached outputs instantly.
- **Line-accurate errors:** Remaps compiler diagnostics back to `[Cell N, line M]`.
- **Rich outputs:** `book_md`, `book_table`, `book_svg`, `book_png`, `book_html`, `book_json`.
- **Checkpoints:** `book_ckpt_save_f64` / `book_ckpt_load_f64` and `book_ckpt_save_u64` / `book_ckpt_load_u64`.
- **One-click export:** Convert notebooks to standalone `.blood`, GitHub `.md`, or static `.html`.

## Run the Tutorials
```bash
cd ../blood_book
BLOOD_CPU=native blood build book.main --release -o ./blood-book

# Interactive localhost web UI (token-protected)
./blood-book serve ../blood_sklearn/notebooks/01_classification.bbook --port 8888

# Headless verification (CI)
./blood-book run ../blood_sklearn/notebooks/01_classification.bbook
```

## Available `blood_viz` Charts
- `viz.scatter_plot(title, x_label, y_label, xs, ys, labels)`
- `viz.line_plot(title, x_label, y_label, xs, ys)`
- `viz.bar_chart(title, x_label, names, values)`
- `viz.histogram(title, x_label, values, n_bins)`
- `viz.confusion_matrix_svg(title, cm, n_classes)`
- `viz.roc_curve_svg(title, fpr, tpr, auc)`
- `viz.save_svg(path, svg)`
