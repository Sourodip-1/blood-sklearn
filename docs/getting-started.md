# Getting Started

`blood_sklearn` (`blood_sklearn/` package) is pure Blood — zero C, zero OpenBLAS, zero OpenMP, zero FFI.

## 1. Add to Your Project

```bash
blood new my_ml_app && cd my_ml_app
blood pkg add github:Sourodip-1/blood-sklearn@v0.1.0 --path blood_sklearn
```

Or add it directly in `package.blood`:

```blood
Dep {
    name: "blood_sklearn"
    source: .Git {
        url: "https://github.com/Sourodip-1/blood-blood_sklearn.git"
        tag: "v0.1.0"
        path: "blood_sklearn"
    }
}
```

## 2. First Pipeline (10 Lines)

Put this in `main.blood`:

```blood
namespace my_ml_app

pub fn main() needs { std.sys.Stdio } fails { std.sys.IoError } {
    provide { std.tasks.PoolTasks } {
        let (tr, te) = blood_sklearn.make_classification_data(600u64, 16u64, 3u64, 42u64).split(0.25f64, 42u64)
        let pipe = blood_sklearn.ClfPipeline.new().scale().pca(8u64).logreg(1.0f64)
        pipe.fit(tr.x, tr.y.view_of())
        std.sys.Stdio.write_out("accuracy = ${pipe.score(te.x, te.y.view_of())}\n")?
    }
}
```

Run with native AVX2/FMA SIMD enabled:

```bash
BLOOD_CPU=native blood run --release
```

## 3. Load Your Own CSV (Zero Dependencies)

```blood
let data = blood_sklearn.load_csv_classif("iris.csv", 4u64, true)?
let (tr, te) = data.split(0.2f64, 42u64)
```

Empty cells and `NaN`/`NA`/`null` become `std.f64.NAN`, ready for `.impute()` in `ClfPipeline` or `RegPipeline`.

## Common Blood Gotchas
- **`test` and `self` are keywords:** name splits `(tr, te)` instead of `(train, test)`.
- **Wrap calls in `provide { std.tasks.PoolTasks } { ... }`:** keep `std.tasks.Tasks` off `main()`'s `needs` list.
- **Always pass `BLOOD_CPU=native` for benchmarks:** unlocks AVX2/FMA vector codegen in `blas_par.blood` and `core.blood`.
