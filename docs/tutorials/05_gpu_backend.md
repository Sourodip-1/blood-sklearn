# 05 — Optional CUDA GPU Backend (`gpu_sklearn`)

`blood_sklearn` keeps `blood_sklearn/` 100% pure Blood (zero FFI). When you have an NVIDIA GPU, `gpu_sklearn/` uses runtime `dlopen` of NVRTC + cuBLAS (`blood_cuda`) with zero CUDA headers or `nvcc` required.

## Run the GPU Benchmark Suite
```bash
BLOOD_CPU=native blood build gpu_sklearn.main --release -o ./blood_sklearn_gpu
NVRTC=$(ls ~/.local/lib/python*/site-packages/nvidia/cuda_nvrtc/lib/libnvrtc.so.* | head -n 1)
CUBLAS=$(ls ~/.local/lib/python*/site-packages/nvidia/cublas/lib/libcublas.so.* | head -n 1)
BLOOD_NVRTC_PATH="$NVRTC" BLOOD_CUBLAS_PATH="$CUBLAS" ./blood_sklearn_gpu
```

## Available GPU Estimators
- `gpu_mlp_train` — 10.70× faster than `scikit-learn` CPU on 32.8k×128→256→10 (GTX 1050 Ti)
- `gpu_ridge_fit` — 4.74× faster on 100k×256
- `gpu_logreg_fit` — 2.50× faster on 100k×256
- `gpu_kmeans_fit` — 1.92× faster on 50k×64, K=32 (random init)
- `gpu_kernel_ridge_fit` — 1.58× faster on 2048×64 (GPU RBF + `cholesky_par`)
- `gpu_pca_fit` — 1.27× faster on 100k×128, K=16

