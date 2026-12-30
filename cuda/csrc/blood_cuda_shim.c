#define _GNU_SOURCE
#include <dlfcn.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* --------------------------------------------------------------------------
 * Minimal stable CUDA Driver API declarations (no cuda.h required)
 * -------------------------------------------------------------------------- */
typedef int CUresult;
typedef int CUdevice;
typedef void *CUcontext;
typedef void *CUmodule;
typedef void *CUfunction;
typedef void *CUstream;
typedef unsigned long long CUdeviceptr;

#define CUDA_SUCCESS 0
#define CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT 16
#define CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR 75
#define CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR 76

extern CUresult cuInit(unsigned int flags);
extern CUresult cuDeviceGetCount(int *count);
extern CUresult cuDeviceGet(CUdevice *device, int ordinal);
extern CUresult cuDeviceGetName(char *name, int len, CUdevice dev);
extern CUresult cuDeviceGetAttribute(int *pi, int attrib, CUdevice dev);
extern CUresult cuDeviceTotalMem_v2(size_t *bytes, CUdevice dev);
extern CUresult cuDevicePrimaryCtxRetain(CUcontext *pctx, CUdevice dev);
extern CUresult cuDevicePrimaryCtxRelease(CUdevice dev);
extern CUresult cuCtxSetCurrent(CUcontext ctx);
extern CUresult cuCtxSynchronize(void);
extern CUresult cuMemGetInfo_v2(size_t *free_bytes, size_t *total_bytes);
extern CUresult cuMemAlloc_v2(CUdeviceptr *dptr, size_t bytesize);
extern CUresult cuMemFree_v2(CUdeviceptr dptr);
extern CUresult cuMemcpyHtoD_v2(CUdeviceptr dst, const void *src, size_t bytes);
extern CUresult cuMemcpyDtoH_v2(void *dst, CUdeviceptr src, size_t bytes);
extern CUresult cuMemcpyDtoD_v2(CUdeviceptr dst, CUdeviceptr src, size_t bytes);
extern CUresult cuMemsetD32_v2(CUdeviceptr dst, unsigned int ui, size_t n);
extern CUresult cuModuleLoadData(CUmodule *module, const void *image);
extern CUresult cuModuleUnload(CUmodule hmod);
extern CUresult cuModuleGetFunction(CUfunction *hfunc, CUmodule hmod, const char *name);
extern CUresult cuLaunchKernel(
    CUfunction f,
    unsigned int gridX, unsigned int gridY, unsigned int gridZ,
    unsigned int blockX, unsigned int blockY, unsigned int blockZ,
    unsigned int sharedMemBytes,
    CUstream hStream,
    void **kernelParams,
    void **extra
);
extern CUresult cuGetErrorString(CUresult error, const char **pStr);

/* --------------------------------------------------------------------------
 * Optional runtime-loaded NVRTC (no nvrtc.h / nvcc required)
 * -------------------------------------------------------------------------- */
typedef void *nvrtcProgram;
typedef int nvrtcResult;
#define NVRTC_SUCCESS 0

typedef nvrtcResult (*fn_nvrtcCreateProgram)(
    nvrtcProgram *prog, const char *src, const char *name,
    int numHeaders, const char *const *headers, const char *const *includeNames);
typedef nvrtcResult (*fn_nvrtcCompileProgram)(
    nvrtcProgram prog, int numOptions, const char *const *options);
typedef nvrtcResult (*fn_nvrtcGetPTXSize)(nvrtcProgram prog, size_t *ptxSizeRet);
typedef nvrtcResult (*fn_nvrtcGetPTX)(nvrtcProgram prog, char *ptx);
typedef nvrtcResult (*fn_nvrtcGetProgramLogSize)(nvrtcProgram prog, size_t *logSizeRet);
typedef nvrtcResult (*fn_nvrtcGetProgramLog)(nvrtcProgram prog, char *log);
typedef nvrtcResult (*fn_nvrtcDestroyProgram)(nvrtcProgram *prog);

static struct {
    int tried;
    void *handle;
    fn_nvrtcCreateProgram create;
    fn_nvrtcCompileProgram compile;
    fn_nvrtcGetPTXSize get_ptx_size;
    fn_nvrtcGetPTX get_ptx;
    fn_nvrtcGetProgramLogSize get_log_size;
    fn_nvrtcGetProgramLog get_log;
    fn_nvrtcDestroyProgram destroy;
} g_nvrtc;

/* --------------------------------------------------------------------------
 * Optional runtime-loaded cuBLAS (no cublas_v2.h required)
 * -------------------------------------------------------------------------- */
typedef void *cublasHandle_t;
typedef int cublasStatus_t;
#define CUBLAS_STATUS_SUCCESS 0
#define CUBLAS_OP_N 0
#define CUBLAS_OP_T 1

typedef cublasStatus_t (*fn_cublasCreate_v2)(cublasHandle_t *handle);
typedef cublasStatus_t (*fn_cublasDestroy_v2)(cublasHandle_t handle);
typedef cublasStatus_t (*fn_cublasSgemm_v2)(
    cublasHandle_t handle, int transa, int transb,
    int m, int n, int k,
    const float *alpha,
    const float *A, int lda,
    const float *B, int ldb,
    const float *beta,
    float *C, int ldc);
typedef cublasStatus_t (*fn_cublasSgemmStridedBatched)(
    cublasHandle_t handle, int transa, int transb,
    int m, int n, int k,
    const float *alpha,
    const float *A, int lda, long long strideA,
    const float *B, int ldb, long long strideB,
    const float *beta,
    float *C, int ldc, long long strideC,
    int batchCount);

static struct {
    int tried;
    void *handle;
    fn_cublasCreate_v2 create;
    fn_cublasDestroy_v2 destroy;
    fn_cublasSgemm_v2 sgemm;
    fn_cublasSgemmStridedBatched sgemm_strided_batched;
} g_cublas;

static char g_last_err[4096];

static void set_err(const char *msg) {
    if (!msg) {
        g_last_err[0] = '\0';
        return;
    }
    size_t n = strlen(msg);
    if (n >= sizeof(g_last_err)) n = sizeof(g_last_err) - 1;
    memcpy(g_last_err, msg, n);
    g_last_err[n] = '\0';
}

static void set_cu_err(const char *op, CUresult rc) {
    const char *s = NULL;
    if (cuGetErrorString(rc, &s) != CUDA_SUCCESS || !s) {
        s = "unknown CUDA error";
    }
    snprintf(g_last_err, sizeof(g_last_err), "%s failed (%d): %s", op, rc, s);
}

static char *dup_slice(const uint8_t *ptr, size_t len) {
    char *buf = (char *)malloc(len + 1);
    if (!buf) return NULL;
    if (len > 0 && ptr) memcpy(buf, ptr, len);
    buf[len] = '\0';
    return buf;
}

static void *try_dlopen_candidates(const char *env_exact, const char *sonames[], size_t n_sonames) {
    const char *exact = getenv(env_exact);
    if (exact && exact[0] != '\0') {
        void *h = dlopen(exact, RTLD_NOW | RTLD_LOCAL);
        if (h) return h;
    }
    const char *dir_envs[] = {"BLOOD_CUDA_LIB_DIR", "CUDA_HOME", "CUDA_PATH"};
    for (size_t e = 0; e < 3; e++) {
        const char *d = getenv(dir_envs[e]);
        if (!d || d[0] == '\0') continue;
        for (size_t i = 0; i < n_sonames; i++) {
            char path[1024];
            if (e == 0) {
                snprintf(path, sizeof(path), "%s/%s", d, sonames[i]);
            } else {
                snprintf(path, sizeof(path), "%s/lib64/%s", d, sonames[i]);
            }
            void *h = dlopen(path, RTLD_NOW | RTLD_LOCAL);
            if (h) return h;
        }
    }
    for (size_t i = 0; i < n_sonames; i++) {
        void *h = dlopen(sonames[i], RTLD_NOW | RTLD_LOCAL);
        if (h) return h;
    }
    for (size_t i = 0; i < n_sonames; i++) {
        char path[1024];
        snprintf(path, sizeof(path), "/usr/local/cuda/lib64/%s", sonames[i]);
        void *h = dlopen(path, RTLD_NOW | RTLD_LOCAL);
        if (h) return h;
    }
    return NULL;
}

static int ensure_nvrtc(void) {
    if (g_nvrtc.tried) return g_nvrtc.handle != NULL;
    g_nvrtc.tried = 1;
    const char *names[] = {"libnvrtc.so.12", "libnvrtc.so.13", "libnvrtc.so.11.2", "libnvrtc.so"};
    void *h = try_dlopen_candidates("BLOOD_NVRTC_PATH", names, 4);
    if (!h) {
        set_err("libnvrtc not found; set BLOOD_NVRTC_PATH or BLOOD_CUDA_LIB_DIR or CUDA_HOME");
        return 0;
    }
    g_nvrtc.create = (fn_nvrtcCreateProgram)dlsym(h, "nvrtcCreateProgram");
    g_nvrtc.compile = (fn_nvrtcCompileProgram)dlsym(h, "nvrtcCompileProgram");
    g_nvrtc.get_ptx_size = (fn_nvrtcGetPTXSize)dlsym(h, "nvrtcGetPTXSize");
    g_nvrtc.get_ptx = (fn_nvrtcGetPTX)dlsym(h, "nvrtcGetPTX");
    g_nvrtc.get_log_size = (fn_nvrtcGetProgramLogSize)dlsym(h, "nvrtcGetProgramLogSize");
    g_nvrtc.get_log = (fn_nvrtcGetProgramLog)dlsym(h, "nvrtcGetProgramLog");
    g_nvrtc.destroy = (fn_nvrtcDestroyProgram)dlsym(h, "nvrtcDestroyProgram");
    if (!g_nvrtc.create || !g_nvrtc.compile || !g_nvrtc.get_ptx_size || !g_nvrtc.get_ptx ||
        !g_nvrtc.get_log_size || !g_nvrtc.get_log || !g_nvrtc.destroy) {
        dlclose(h);
        set_err("libnvrtc loaded but required symbols are missing");
        return 0;
    }
    g_nvrtc.handle = h;
    return 1;
}

static int ensure_cublas(void) {
    if (g_cublas.tried) return g_cublas.handle != NULL;
    g_cublas.tried = 1;
    const char *names[] = {"libcublas.so.12", "libcublas.so.13", "libcublas.so.11", "libcublas.so"};
    void *h = try_dlopen_candidates("BLOOD_CUBLAS_PATH", names, 4);
    if (!h) {
        set_err("libcublas not found; set BLOOD_CUBLAS_PATH or BLOOD_CUDA_LIB_DIR or CUDA_HOME");
        return 0;
    }
    g_cublas.create = (fn_cublasCreate_v2)dlsym(h, "cublasCreate_v2");
    g_cublas.destroy = (fn_cublasDestroy_v2)dlsym(h, "cublasDestroy_v2");
    g_cublas.sgemm = (fn_cublasSgemm_v2)dlsym(h, "cublasSgemm_v2");
    g_cublas.sgemm_strided_batched = (fn_cublasSgemmStridedBatched)dlsym(h, "cublasSgemmStridedBatched");
    if (!g_cublas.create || !g_cublas.destroy || !g_cublas.sgemm) {
        dlclose(h);
        set_err("libcublas loaded but required symbols are missing");
        return 0;
    }
    g_cublas.handle = h;
    return 1;
}

/* --------------------------------------------------------------------------
 * Exported bcuda_* API for Blood extern service
 * -------------------------------------------------------------------------- */
uint64_t bcuda_last_error(uint8_t *dst, size_t dst_len) {
    size_t n = strlen(g_last_err);
    if (n > dst_len) n = dst_len;
    if (n > 0 && dst) memcpy(dst, g_last_err, n);
    return (uint64_t)n;
}

int32_t bcuda_init(void) {
    CUresult rc = cuInit(0);
    if (rc != CUDA_SUCCESS) {
        set_cu_err("cuInit", rc);
        return (int32_t)rc;
    }
    return 0;
}

int32_t bcuda_device_count(int32_t *out_count) {
    int c = 0;
    CUresult rc = cuDeviceGetCount(&c);
    if (rc != CUDA_SUCCESS) {
        set_cu_err("cuDeviceGetCount", rc);
        return (int32_t)rc;
    }
    *out_count = (int32_t)c;
    return 0;
}

int32_t bcuda_device_name(int32_t ordinal, uint8_t *dst, size_t dst_len, uint64_t *out_len) {
    CUdevice dev = 0;
    CUresult rc = cuDeviceGet(&dev, ordinal);
    if (rc != CUDA_SUCCESS) {
        set_cu_err("cuDeviceGet", rc);
        return (int32_t)rc;
    }
    char buf[256];
    memset(buf, 0, sizeof(buf));
    rc = cuDeviceGetName(buf, (int)sizeof(buf) - 1, dev);
    if (rc != CUDA_SUCCESS) {
        set_cu_err("cuDeviceGetName", rc);
        return (int32_t)rc;
    }
    size_t n = strlen(buf);
    if (n > dst_len) n = dst_len;
    if (n > 0 && dst) memcpy(dst, buf, n);
    *out_len = (uint64_t)n;
    return 0;
}

int32_t bcuda_device_info(int32_t ordinal, int32_t *major, int32_t *minor, int32_t *sms, uint64_t *total_bytes) {
    CUdevice dev = 0;
    CUresult rc = cuDeviceGet(&dev, ordinal);
    if (rc != CUDA_SUCCESS) {
        set_cu_err("cuDeviceGet", rc);
        return (int32_t)rc;
    }
    int mj = 0, mn = 0, mp = 0;
    size_t tot = 0;
    cuDeviceGetAttribute(&mj, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, dev);
    cuDeviceGetAttribute(&mn, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, dev);
    cuDeviceGetAttribute(&mp, CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, dev);
    cuDeviceTotalMem_v2(&tot, dev);
    *major = (int32_t)mj;
    *minor = (int32_t)mn;
    *sms = (int32_t)mp;
    *total_bytes = (uint64_t)tot;
    return 0;
}

int32_t bcuda_ctx_create(int32_t ordinal, uint64_t *out_ctx) {
    CUdevice dev = 0;
    CUresult rc = cuDeviceGet(&dev, ordinal);
    if (rc != CUDA_SUCCESS) {
        set_cu_err("cuDeviceGet", rc);
        return (int32_t)rc;
    }
    CUcontext ctx = NULL;
    rc = cuDevicePrimaryCtxRetain(&ctx, dev);
    if (rc != CUDA_SUCCESS) {
        set_cu_err("cuDevicePrimaryCtxRetain", rc);
        return (int32_t)rc;
    }
    rc = cuCtxSetCurrent(ctx);
    if (rc != CUDA_SUCCESS) {
        cuDevicePrimaryCtxRelease(dev);
        set_cu_err("cuCtxSetCurrent", rc);
        return (int32_t)rc;
    }
    *out_ctx = (uint64_t)(uintptr_t)ctx;
    return 0;
}

int32_t bcuda_ctx_release(int32_t ordinal) {
    CUdevice dev = 0;
    CUresult rc = cuDeviceGet(&dev, ordinal);
    if (rc != CUDA_SUCCESS) return (int32_t)rc;
    return (int32_t)cuDevicePrimaryCtxRelease(dev);
}

int32_t bcuda_ctx_sync(void) {
    CUresult rc = cuCtxSynchronize();
    if (rc != CUDA_SUCCESS) {
        set_cu_err("cuCtxSynchronize", rc);
        return (int32_t)rc;
    }
    return 0;
}

int32_t bcuda_mem_info(uint64_t *out_free, uint64_t *out_total) {
    size_t f = 0, t = 0;
    CUresult rc = cuMemGetInfo_v2(&f, &t);
    if (rc != CUDA_SUCCESS) {
        set_cu_err("cuMemGetInfo_v2", rc);
        return (int32_t)rc;
    }
    *out_free = (uint64_t)f;
    *out_total = (uint64_t)t;
    return 0;
}

int32_t bcuda_alloc(uint64_t bytes, uint64_t *out_ptr) {
    CUdeviceptr dp = 0;
    CUresult rc = cuMemAlloc_v2(&dp, (size_t)bytes);
    if (rc != CUDA_SUCCESS) {
        set_cu_err("cuMemAlloc_v2", rc);
        return (int32_t)rc;
    }
    *out_ptr = (uint64_t)dp;
    return 0;
}

int32_t bcuda_free(uint64_t ptr) {
    if (ptr == 0) return 0;
    CUresult rc = cuMemFree_v2((CUdeviceptr)ptr);
    if (rc != CUDA_SUCCESS) {
        set_cu_err("cuMemFree_v2", rc);
        return (int32_t)rc;
    }
    return 0;
}

int32_t bcuda_zero_u32(uint64_t ptr, uint64_t count) {
    if (count == 0) return 0;
    CUresult rc = cuMemsetD32_v2((CUdeviceptr)ptr, 0u, (size_t)count);
    if (rc != CUDA_SUCCESS) {
        set_cu_err("cuMemsetD32_v2", rc);
        return (int32_t)rc;
    }
    return 0;
}

int32_t bcuda_copy_h2d_f32(uint64_t dst, const float *src, size_t count) {
    if (count == 0) return 0;
    CUresult rc = cuMemcpyHtoD_v2((CUdeviceptr)dst, src, count * sizeof(float));
    if (rc != CUDA_SUCCESS) {
        set_cu_err("cuMemcpyHtoD_v2", rc);
        return (int32_t)rc;
    }
    return 0;
}

int32_t bcuda_copy_d2h_f32(float *dst, size_t count, uint64_t src) {
    if (count == 0) return 0;
    CUresult rc = cuMemcpyDtoH_v2(dst, (CUdeviceptr)src, count * sizeof(float));
    if (rc != CUDA_SUCCESS) {
        set_cu_err("cuMemcpyDtoH_v2", rc);
        return (int32_t)rc;
    }
    return 0;
}

int32_t bcuda_copy_h2d_u32(uint64_t dst, const uint32_t *src, size_t count) {
    if (count == 0) return 0;
    CUresult rc = cuMemcpyHtoD_v2((CUdeviceptr)dst, src, count * sizeof(uint32_t));
    if (rc != CUDA_SUCCESS) {
        set_cu_err("cuMemcpyHtoD_v2", rc);
        return (int32_t)rc;
    }
    return 0;
}

int32_t bcuda_copy_d2d_bytes(uint64_t dst, uint64_t src, uint64_t bytes) {
    if (bytes == 0) return 0;
    CUresult rc = cuMemcpyDtoD_v2((CUdeviceptr)dst, (CUdeviceptr)src, (size_t)bytes);
    if (rc != CUDA_SUCCESS) {
        set_cu_err("cuMemcpyDtoD_v2", rc);
        return (int32_t)rc;
    }
    return 0;
}

int32_t bcuda_has_nvrtc(void) {
    return ensure_nvrtc() ? 1 : 0;
}

int32_t bcuda_has_cublas(void) {
    return ensure_cublas() ? 1 : 0;
}

int32_t bcuda_module_load_ptx(const uint8_t *ptx_ptr, size_t ptx_len, uint64_t *out_mod) {
    char *ptx = dup_slice(ptx_ptr, ptx_len);
    if (!ptx) {
        set_err("out of memory");
        return -1;
    }
    CUmodule mod = NULL;
    CUresult rc = cuModuleLoadData(&mod, ptx);
    free(ptx);
    if (rc != CUDA_SUCCESS) {
        set_cu_err("cuModuleLoadData", rc);
        return (int32_t)rc;
    }
    *out_mod = (uint64_t)(uintptr_t)mod;
    return 0;
}

int32_t bcuda_module_compile_cuda(
    const uint8_t *src_ptr, size_t src_len,
    const uint8_t *name_ptr, size_t name_len,
    int32_t major, int32_t minor,
    uint64_t *out_mod
) {
    if (!ensure_nvrtc()) return -100;
    char *src = dup_slice(src_ptr, src_len);
    char *name = dup_slice(name_ptr, name_len);
    if (!src || !name) {
        free(src);
        free(name);
        set_err("out of memory");
        return -1;
    }
    nvrtcProgram prog = NULL;
    nvrtcResult nrc = g_nvrtc.create(&prog, src, name, 0, NULL, NULL);
    free(src);
    free(name);
    if (nrc != NVRTC_SUCCESS) {
        snprintf(g_last_err, sizeof(g_last_err), "nvrtcCreateProgram failed (%d)", nrc);
        return -101;
    }
    char arch_opt[64];
    snprintf(arch_opt, sizeof(arch_opt), "--gpu-architecture=compute_%d%d", major, minor);
    const char *opts[] = {arch_opt, "--use_fast_math"};
    nrc = g_nvrtc.compile(prog, 2, opts);
    if (nrc != NVRTC_SUCCESS) {
        size_t log_sz = 0;
        g_nvrtc.get_log_size(prog, &log_sz);
        if (log_sz > 0) {
            char *log = (char *)malloc(log_sz + 1);
            if (log) {
                g_nvrtc.get_log(prog, log);
                log[log_sz] = '\0';
                set_err(log);
                free(log);
            }
        } else {
            snprintf(g_last_err, sizeof(g_last_err), "nvrtcCompileProgram failed (%d)", nrc);
        }
        g_nvrtc.destroy(&prog);
        return -102;
    }
    size_t ptx_sz = 0;
    g_nvrtc.get_ptx_size(prog, &ptx_sz);
    char *ptx = (char *)malloc(ptx_sz + 1);
    if (!ptx) {
        g_nvrtc.destroy(&prog);
        set_err("out of memory allocating PTX");
        return -1;
    }
    g_nvrtc.get_ptx(prog, ptx);
    ptx[ptx_sz] = '\0';
    g_nvrtc.destroy(&prog);

    CUmodule mod = NULL;
    CUresult rc = cuModuleLoadData(&mod, ptx);
    free(ptx);
    if (rc != CUDA_SUCCESS) {
        set_cu_err("cuModuleLoadData (from NVRTC PTX)", rc);
        return (int32_t)rc;
    }
    *out_mod = (uint64_t)(uintptr_t)mod;
    return 0;
}

int32_t bcuda_module_unload(uint64_t mod) {
    if (mod == 0) return 0;
    CUresult rc = cuModuleUnload((CUmodule)(uintptr_t)mod);
    if (rc != CUDA_SUCCESS) {
        set_cu_err("cuModuleUnload", rc);
        return (int32_t)rc;
    }
    return 0;
}

int32_t bcuda_module_get_fn(uint64_t mod, const uint8_t *name_ptr, size_t name_len, uint64_t *out_fn) {
    char *name = dup_slice(name_ptr, name_len);
    if (!name) {
        set_err("out of memory");
        return -1;
    }
    CUfunction fn = NULL;
    CUresult rc = cuModuleGetFunction(&fn, (CUmodule)(uintptr_t)mod, name);
    free(name);
    if (rc != CUDA_SUCCESS) {
        set_cu_err("cuModuleGetFunction", rc);
        return (int32_t)rc;
    }
    *out_fn = (uint64_t)(uintptr_t)fn;
    return 0;
}

/* Packed kernel argument descriptor: tag 0 = u64/deviceptr, 1 = u32/i32, 2 = f32 (bits). */
int32_t bcuda_launch_packed(
    uint64_t fn,
    uint32_t gx, uint32_t gy, uint32_t gz,
    uint32_t bx, uint32_t by, uint32_t bz,
    uint32_t shared_mem,
    const uint64_t *arg_vals, size_t n_vals,
    const uint32_t *arg_tags, size_t n_tags
) {
    size_t nargs = n_vals < n_tags ? n_vals : n_tags;
    if (nargs > 32) {
        set_err("too many kernel args (max 32)");
        return -1;
    }
    uint64_t u64_slots[32];
    uint32_t u32_slots[32];
    void *params[32];
    for (size_t i = 0; i < nargs; i++) {
        if (arg_tags[i] == 0) {
            u64_slots[i] = arg_vals[i];
            params[i] = &u64_slots[i];
        } else {
            u32_slots[i] = (uint32_t)(arg_vals[i] & 0xFFFFFFFFull);
            params[i] = &u32_slots[i];
        }
    }
    CUresult rc = cuLaunchKernel(
        (CUfunction)(uintptr_t)fn,
        gx, gy, gz,
        bx, by, bz,
        shared_mem,
        NULL,
        nargs > 0 ? params : NULL,
        NULL
    );
    if (rc != CUDA_SUCCESS) {
        set_cu_err("cuLaunchKernel", rc);
        return (int32_t)rc;
    }
    return 0;
}

/* Convenience cuBLAS handle & row-major SGEMM */
int32_t bcuda_cublas_create(uint64_t *out_handle) {
    if (!ensure_cublas()) return -200;
    cublasHandle_t h = NULL;
    cublasStatus_t st = g_cublas.create(&h);
    if (st != CUBLAS_STATUS_SUCCESS) {
        snprintf(g_last_err, sizeof(g_last_err), "cublasCreate_v2 failed (%d)", st);
        return (int32_t)st;
    }
    *out_handle = (uint64_t)(uintptr_t)h;
    return 0;
}

int32_t bcuda_cublas_destroy(uint64_t handle) {
    if (handle == 0 || !g_cublas.destroy) return 0;
    return (int32_t)g_cublas.destroy((cublasHandle_t)(uintptr_t)handle);
}

/* Row-major C[m,n] = alpha * opA(A) @ opB(B) + beta * C */
int32_t bcuda_cublas_sgemm_rm(
    uint64_t handle,
    int32_t trans_a, int32_t trans_b,
    int32_t m, int32_t n, int32_t k,
    float alpha,
    uint64_t a_ptr, int32_t lda,
    uint64_t b_ptr, int32_t ldb,
    float beta,
    uint64_t c_ptr, int32_t ldc
) {
    if (!ensure_cublas()) return -200;
    int op_b = trans_b ? CUBLAS_OP_T : CUBLAS_OP_N;
    int op_a = trans_a ? CUBLAS_OP_T : CUBLAS_OP_N;
    cublasStatus_t st = g_cublas.sgemm(
        (cublasHandle_t)(uintptr_t)handle,
        op_b, op_a,
        n, m, k,
        &alpha,
        (const float *)(uintptr_t)b_ptr, ldb,
        (const float *)(uintptr_t)a_ptr, lda,
        &beta,
        (float *)(uintptr_t)c_ptr, ldc
    );
    if (st != CUBLAS_STATUS_SUCCESS) {
        snprintf(g_last_err, sizeof(g_last_err), "cublasSgemm_v2 failed (%d)", st);
        return (int32_t)st;
    }
    return 0;
}

/* Row-major batched strided SGEMM */
int32_t bcuda_cublas_sgemm_batched_rm(
    uint64_t handle,
    int32_t trans_a, int32_t trans_b,
    int32_t m, int32_t n, int32_t k,
    float alpha,
    uint64_t a_ptr, int32_t lda, int64_t stride_a,
    uint64_t b_ptr, int32_t ldb, int64_t stride_b,
    float beta,
    uint64_t c_ptr, int32_t ldc, int64_t stride_c,
    int32_t batch_count
) {
    if (!ensure_cublas() || !g_cublas.sgemm_strided_batched) return -200;
    int op_b = trans_b ? CUBLAS_OP_T : CUBLAS_OP_N;
    int op_a = trans_a ? CUBLAS_OP_T : CUBLAS_OP_N;
    cublasStatus_t st = g_cublas.sgemm_strided_batched(
        (cublasHandle_t)(uintptr_t)handle,
        op_b, op_a,
        n, m, k,
        &alpha,
        (const float *)(uintptr_t)b_ptr, ldb, (long long)stride_b,
        (const float *)(uintptr_t)a_ptr, lda, (long long)stride_a,
        &beta,
        (float *)(uintptr_t)c_ptr, ldc, (long long)stride_c,
        batch_count
    );
    if (st != CUBLAS_STATUS_SUCCESS) {
        snprintf(g_last_err, sizeof(g_last_err), "cublasSgemmStridedBatched failed (%d)", st);
        return (int32_t)st;
    }
    return 0;
}
