/* cublas_v2.h for macOS. Part of cuda2metal (MIT License).
 * The common cuBLAS calls on Apple's Accelerate. They run on the CPU: it shares memory with the GPU, so nothing is
 * copied, and double precision is native there. Each call first waits for the GPU. Link with -framework Accelerate. */
#pragma once
#include <vector>
#include "cuComplex.h"
#include "cuda_bf16.h"
#include "cuda_fp16.h"
#include "cuda_runtime.h"

typedef enum { CUBLAS_STATUS_SUCCESS = 0, CUBLAS_STATUS_NOT_INITIALIZED = 1, CUBLAS_STATUS_ALLOC_FAILED = 3, CUBLAS_STATUS_INVALID_VALUE = 7, CUBLAS_STATUS_ARCH_MISMATCH = 8, CUBLAS_STATUS_MAPPING_ERROR = 11, CUBLAS_STATUS_EXECUTION_FAILED = 13, CUBLAS_STATUS_INTERNAL_ERROR = 14, CUBLAS_STATUS_NOT_SUPPORTED = 16 } cublasStatus_t;
typedef enum { CUBLAS_OP_N = 0, CUBLAS_OP_T = 1, CUBLAS_OP_C = 2 } cublasOperation_t;
typedef enum { CUBLAS_FILL_MODE_LOWER = 0, CUBLAS_FILL_MODE_UPPER = 1 } cublasFillMode_t;
typedef enum { CUBLAS_DIAG_NON_UNIT = 0, CUBLAS_DIAG_UNIT = 1 } cublasDiagType_t;
typedef enum { CUBLAS_SIDE_LEFT = 0, CUBLAS_SIDE_RIGHT = 1 } cublasSideMode_t;
typedef enum { CUBLAS_POINTER_MODE_HOST = 0, CUBLAS_POINTER_MODE_DEVICE = 1 } cublasPointerMode_t;
typedef enum { CUBLAS_ATOMICS_NOT_ALLOWED = 0, CUBLAS_ATOMICS_ALLOWED = 1 } cublasAtomicsMode_t;
typedef enum { CUBLAS_DEFAULT_MATH = 0, CUBLAS_PEDANTIC_MATH = 8, CUBLAS_TF32_TENSOR_OP_MATH = 1 } cublasMath_t;
typedef enum { CUBLAS_GEMM_DEFAULT = 0, CUBLAS_GEMM_DEFAULT_TENSOR_OP = 0 } cublasGemmAlgo_t;
typedef enum { CUBLAS_COMPUTE_16F = 73, CUBLAS_COMPUTE_32F = 77, CUBLAS_COMPUTE_32F_FAST_16F = 74, CUBLAS_COMPUTE_32F_FAST_16BF = 75, CUBLAS_COMPUTE_32F_FAST_TF32 = 76, CUBLAS_COMPUTE_64F = 80, CUBLAS_COMPUTE_32I = 82 } cublasComputeType_t;
typedef enum { CUDA_R_32F = 0, CUDA_R_64F = 1, CUDA_R_16F = 2, CUDA_R_8I = 3, CUDA_R_32I = 10, CUDA_R_16BF = 14 } cudaDataType;
typedef cudaDataType cudaDataType_t;
typedef struct c2mBlas* cublasHandle_t;
struct c2mBlas { cublasPointerMode_t mode; cudaStream_t stream; };

extern "C" {
#define C2M_CBLAS(P, T, S)                                                                                                                            \
    void cblas_##P##scal(int, S, T*, int); void cblas_##P##axpy(int, S, const T*, int, T*, int); void cblas_##P##copy(int, const T*, int, T*, int); void cblas_##P##swap(int, T*, int, T*, int); \
    int cblas_i##P##amax(int, const T*, int);                                                                                                         \
    void cblas_##P##gemv(int, int, int, int, S, const T*, int, const T*, int, S, T*, int); void cblas_##P##trsv(int, int, int, int, int, const T*, int, T*, int); void cblas_##P##trmv(int, int, int, int, int, const T*, int, T*, int); \
    void cblas_##P##gemm(int, int, int, int, int, int, S, const T*, int, const T*, int, S, T*, int); void cblas_##P##symm(int, int, int, int, int, S, const T*, int, const T*, int, S, T*, int);                                      \
    void cblas_##P##syrk(int, int, int, int, int, S, const T*, int, S, T*, int); void cblas_##P##trmm(int, int, int, int, int, int, int, S, const T*, int, T*, int); void cblas_##P##trsm(int, int, int, int, int, int, int, S, const T*, int, T*, int);
C2M_CBLAS(s, float, float) C2M_CBLAS(d, double, double) C2M_CBLAS(c, float2, const float2*) C2M_CBLAS(z, double2, const double2*)
#undef C2M_CBLAS
float cblas_sdot(int, const float*, int, const float*, int); double cblas_ddot(int, const double*, int, const double*, int);
void cblas_cdotu_sub(int, const float2*, int, const float2*, int, float2*); void cblas_cdotc_sub(int, const float2*, int, const float2*, int, float2*); void cblas_zdotu_sub(int, const double2*, int, const double2*, int, double2*); void cblas_zdotc_sub(int, const double2*, int, const double2*, int, double2*);
float cblas_snrm2(int, const float*, int); double cblas_dnrm2(int, const double*, int); float cblas_scnrm2(int, const float2*, int); double cblas_dznrm2(int, const double2*, int);
float cblas_sasum(int, const float*, int); double cblas_dasum(int, const double*, int); float cblas_scasum(int, const float2*, int); double cblas_dzasum(int, const double2*, int);
void cblas_sger(int, int, int, float, const float*, int, const float*, int, float*, int); void cblas_dger(int, int, int, double, const double*, int, const double*, int, double*, int);
void cblas_ssymv(int, int, int, float, const float*, int, const float*, int, float, float*, int); void cblas_dsymv(int, int, int, double, const double*, int, const double*, int, double, double*, int);
void cblas_srot(int, float*, int, float*, int, float, float); void cblas_drot(int, double*, int, double*, int, double, double);
}
namespace c2m { namespace blas {
inline int op(cublasOperation_t t) { return t == CUBLAS_OP_N ? 111 : t == CUBLAS_OP_T ? 112 : 113; }
inline int uplo(cublasFillMode_t u) { return u == CUBLAS_FILL_MODE_UPPER ? 121 : 122; }
inline int diag(cublasDiagType_t d) { return d == CUBLAS_DIAG_UNIT ? 132 : 131; }
inline int side(cublasSideMode_t s) { return s == CUBLAS_SIDE_LEFT ? 141 : 142; }
inline cublasStatus_t ready() { return cudaDeviceSynchronize() == cudaSuccess ? CUBLAS_STATUS_SUCCESS : CUBLAS_STATUS_EXECUTION_FAILED; }
inline float scalar(const float* p) { return *p; }
inline double scalar(const double* p) { return *p; }
inline const float2* scalar(const float2* p) { return p; }
inline const double2* scalar(const double2* p) { return p; }
inline float widen(float x) { return x; }
inline float widen(__half x) { return (float)x; }
inline float widen(__nv_bfloat16 x) { return (float)x; }
inline size_t bytes(cudaDataType t) { return t == CUDA_R_64F ? 8 : t == CUDA_R_16F || t == CUDA_R_16BF ? 2 : t == CUDA_R_8I ? 1 : 4; }
inline float load(const void* p, cudaDataType t, size_t i) { return t == CUDA_R_32F ? ((const float*)p)[i] : t == CUDA_R_16F ? widen(((const __half*)p)[i]) : widen(((const __nv_bfloat16*)p)[i]); }
inline void store(void* p, cudaDataType t, size_t i, float v) { if (t == CUDA_R_32F) ((float*)p)[i] = v; else if (t == CUDA_R_16F) ((__half*)p)[i] = __half(v); else ((__nv_bfloat16*)p)[i] = __nv_bfloat16(v); }
}}
#define C2M_READY if (cublasStatus_t e_ = c2m::blas::ready()) return e_
#define C2M_BLAS inline cublasStatus_t
C2M_BLAS cublasCreate(cublasHandle_t* h) { *h = new c2mBlas{CUBLAS_POINTER_MODE_HOST, 0}; return CUBLAS_STATUS_SUCCESS; }
C2M_BLAS cublasDestroy(cublasHandle_t h) { delete h; return CUBLAS_STATUS_SUCCESS; }
C2M_BLAS cublasSetStream(cublasHandle_t h, cudaStream_t s) { h->stream = s; return CUBLAS_STATUS_SUCCESS; }
C2M_BLAS cublasGetStream(cublasHandle_t h, cudaStream_t* s) { *s = h->stream; return CUBLAS_STATUS_SUCCESS; }
C2M_BLAS cublasSetPointerMode(cublasHandle_t h, cublasPointerMode_t m) { h->mode = m; return CUBLAS_STATUS_SUCCESS; }
C2M_BLAS cublasGetPointerMode(cublasHandle_t h, cublasPointerMode_t* m) { *m = h->mode; return CUBLAS_STATUS_SUCCESS; }
C2M_BLAS cublasSetAtomicsMode(cublasHandle_t, cublasAtomicsMode_t) { return CUBLAS_STATUS_SUCCESS; }
C2M_BLAS cublasSetMathMode(cublasHandle_t, cublasMath_t) { return CUBLAS_STATUS_SUCCESS; }
C2M_BLAS cublasGetVersion(cublasHandle_t, int* v) { *v = 12000; return CUBLAS_STATUS_SUCCESS; }
inline const char* cublasGetStatusString(cublasStatus_t s) { return s == CUBLAS_STATUS_SUCCESS ? "success" : s == CUBLAS_STATUS_INVALID_VALUE ? "invalid value" : s == CUBLAS_STATUS_NOT_SUPPORTED ? "the operation is not supported" : "execution failed"; }
template <class T> C2M_BLAS cublasSetVector(int n, int size, const T* h, int ih, T* d, int id) { C2M_READY; for (int i = 0; i < n; ++i) memcpy((char*)d + (long)i * id * size, (const char*)h + (long)i * ih * size, size); return CUBLAS_STATUS_SUCCESS; }
template <class T> C2M_BLAS cublasGetVector(int n, int size, const T* d, int id, T* h, int ih) { return cublasSetVector(n, size, d, id, h, ih); }
C2M_BLAS cublasSetMatrix(int m, int n, int size, const void* a, int la, void* b, int lb) { C2M_READY; for (int j = 0; j < n; ++j) memcpy((char*)b + (long)j * lb * size, (const char*)a + (long)j * la * size, (size_t)m * size); return CUBLAS_STATUS_SUCCESS; }
C2M_BLAS cublasGetMatrix(int m, int n, int size, const void* a, int la, void* b, int lb) { return cublasSetMatrix(m, n, size, a, la, b, lb); }

#define C2M_BLAS_ALL(P, p, T)                                                                                                                                            \
    C2M_BLAS cublas##P##scal(cublasHandle_t, int n, const T* a, T* x, int ix) { C2M_READY; cblas_##p##scal(n, c2m::blas::scalar(a), x, ix); return CUBLAS_STATUS_SUCCESS; }   \
    C2M_BLAS cublas##P##axpy(cublasHandle_t, int n, const T* a, const T* x, int ix, T* y, int iy) { C2M_READY; cblas_##p##axpy(n, c2m::blas::scalar(a), x, ix, y, iy); return CUBLAS_STATUS_SUCCESS; } \
    C2M_BLAS cublas##P##copy(cublasHandle_t, int n, const T* x, int ix, T* y, int iy) { C2M_READY; cblas_##p##copy(n, x, ix, y, iy); return CUBLAS_STATUS_SUCCESS; }      \
    C2M_BLAS cublas##P##swap(cublasHandle_t, int n, T* x, int ix, T* y, int iy) { C2M_READY; cblas_##p##swap(n, x, ix, y, iy); return CUBLAS_STATUS_SUCCESS; }            \
    C2M_BLAS cublasI##p##amax(cublasHandle_t, int n, const T* x, int ix, int* r) { C2M_READY; *r = n > 0 ? cblas_i##p##amax(n, x, ix) + 1 : 0; return CUBLAS_STATUS_SUCCESS; } \
    C2M_BLAS cublas##P##gemv(cublasHandle_t, cublasOperation_t t, int m, int n, const T* a, const T* A, int lda, const T* x, int ix, const T* b, T* y, int iy) { C2M_READY; cblas_##p##gemv(102, c2m::blas::op(t), m, n, c2m::blas::scalar(a), A, lda, x, ix, c2m::blas::scalar(b), y, iy); return CUBLAS_STATUS_SUCCESS; } \
    C2M_BLAS cublas##P##trsv(cublasHandle_t, cublasFillMode_t u, cublasOperation_t t, cublasDiagType_t d, int n, const T* A, int lda, T* x, int ix) { C2M_READY; cblas_##p##trsv(102, c2m::blas::uplo(u), c2m::blas::op(t), c2m::blas::diag(d), n, A, lda, x, ix); return CUBLAS_STATUS_SUCCESS; } \
    C2M_BLAS cublas##P##trmv(cublasHandle_t, cublasFillMode_t u, cublasOperation_t t, cublasDiagType_t d, int n, const T* A, int lda, T* x, int ix) { C2M_READY; cblas_##p##trmv(102, c2m::blas::uplo(u), c2m::blas::op(t), c2m::blas::diag(d), n, A, lda, x, ix); return CUBLAS_STATUS_SUCCESS; } \
    C2M_BLAS cublas##P##gemm(cublasHandle_t, cublasOperation_t ta, cublasOperation_t tb, int m, int n, int k, const T* a, const T* A, int lda, const T* B, int ldb, const T* b, T* C, int ldc) { C2M_READY; cblas_##p##gemm(102, c2m::blas::op(ta), c2m::blas::op(tb), m, n, k, c2m::blas::scalar(a), A, lda, B, ldb, c2m::blas::scalar(b), C, ldc); return CUBLAS_STATUS_SUCCESS; } \
    C2M_BLAS cublas##P##gemmBatched(cublasHandle_t, cublasOperation_t ta, cublasOperation_t tb, int m, int n, int k, const T* a, const T* const A[], int lda, const T* const B[], int ldb, const T* b, T* const C[], int ldc, int count) { C2M_READY; for (int i = 0; i < count; ++i) cblas_##p##gemm(102, c2m::blas::op(ta), c2m::blas::op(tb), m, n, k, c2m::blas::scalar(a), A[i], lda, B[i], ldb, c2m::blas::scalar(b), C[i], ldc); return CUBLAS_STATUS_SUCCESS; } \
    C2M_BLAS cublas##P##gemmStridedBatched(cublasHandle_t, cublasOperation_t ta, cublasOperation_t tb, int m, int n, int k, const T* a, const T* A, int lda, long long sa, const T* B, int ldb, long long sb, const T* b, T* C, int ldc, long long sc, int count) { C2M_READY; for (int i = 0; i < count; ++i) cblas_##p##gemm(102, c2m::blas::op(ta), c2m::blas::op(tb), m, n, k, c2m::blas::scalar(a), A + i * sa, lda, B + i * sb, ldb, c2m::blas::scalar(b), C + i * sc, ldc); return CUBLAS_STATUS_SUCCESS; } \
    C2M_BLAS cublas##P##symm(cublasHandle_t, cublasSideMode_t s, cublasFillMode_t u, int m, int n, const T* a, const T* A, int lda, const T* B, int ldb, const T* b, T* C, int ldc) { C2M_READY; cblas_##p##symm(102, c2m::blas::side(s), c2m::blas::uplo(u), m, n, c2m::blas::scalar(a), A, lda, B, ldb, c2m::blas::scalar(b), C, ldc); return CUBLAS_STATUS_SUCCESS; } \
    C2M_BLAS cublas##P##syrk(cublasHandle_t, cublasFillMode_t u, cublasOperation_t t, int n, int k, const T* a, const T* A, int lda, const T* b, T* C, int ldc) { C2M_READY; cblas_##p##syrk(102, c2m::blas::uplo(u), c2m::blas::op(t), n, k, c2m::blas::scalar(a), A, lda, c2m::blas::scalar(b), C, ldc); return CUBLAS_STATUS_SUCCESS; } \
    C2M_BLAS cublas##P##trsm(cublasHandle_t, cublasSideMode_t s, cublasFillMode_t u, cublasOperation_t t, cublasDiagType_t d, int m, int n, const T* a, const T* A, int lda, T* B, int ldb) { C2M_READY; cblas_##p##trsm(102, c2m::blas::side(s), c2m::blas::uplo(u), c2m::blas::op(t), c2m::blas::diag(d), m, n, c2m::blas::scalar(a), A, lda, B, ldb); return CUBLAS_STATUS_SUCCESS; } \
    C2M_BLAS cublas##P##trsmBatched(cublasHandle_t, cublasSideMode_t s, cublasFillMode_t u, cublasOperation_t t, cublasDiagType_t d, int m, int n, const T* a, const T* const A[], int lda, T* const B[], int ldb, int count) { C2M_READY; for (int i = 0; i < count; ++i) cblas_##p##trsm(102, c2m::blas::side(s), c2m::blas::uplo(u), c2m::blas::op(t), c2m::blas::diag(d), m, n, c2m::blas::scalar(a), A[i], lda, B[i], ldb); return CUBLAS_STATUS_SUCCESS; } \
    /* cuBLAS writes the product to C and leaves B alone */                                                                                                               \
    C2M_BLAS cublas##P##trmm(cublasHandle_t, cublasSideMode_t s, cublasFillMode_t u, cublasOperation_t t, cublasDiagType_t d, int m, int n, const T* a, const T* A, int lda, const T* B, int ldb, T* C, int ldc) { C2M_READY; if (B != C) for (int j = 0; j < n; ++j) memmove(C + (long)j * ldc, B + (long)j * ldb, m * sizeof(T)); cblas_##p##trmm(102, c2m::blas::side(s), c2m::blas::uplo(u), c2m::blas::op(t), c2m::blas::diag(d), m, n, c2m::blas::scalar(a), A, lda, C, ldc); return CUBLAS_STATUS_SUCCESS; } \
    C2M_BLAS cublas##P##dgmm(cublasHandle_t, cublasSideMode_t s, int m, int n, const T* A, int lda, const T* x, int ix, T* C, int ldc) { C2M_READY; for (int j = 0; j < n; ++j) for (int i = 0; i < m; ++i) C[(long)j * ldc + i] = c2m::blas::times(A[(long)j * lda + i], x[(long)(s == CUBLAS_SIDE_LEFT ? i : j) * ix]); return CUBLAS_STATUS_SUCCESS; }
namespace c2m { namespace blas {
inline float times(float a, float b) { return a * b; }
inline double times(double a, double b) { return a * b; }
inline float2 times(float2 a, float2 b) { return cuCmulf(a, b); }
inline double2 times(double2 a, double2 b) { return cuCmul(a, b); }
}}
C2M_BLAS_ALL(S, s, float) C2M_BLAS_ALL(D, d, double) C2M_BLAS_ALL(C, c, cuFloatComplex) C2M_BLAS_ALL(Z, z, cuDoubleComplex)
#undef C2M_BLAS_ALL
#define C2M_BLAS_REAL(P, p, T)                                                                                                                                           \
    C2M_BLAS cublas##P##dot(cublasHandle_t, int n, const T* x, int ix, const T* y, int iy, T* r) { C2M_READY; *r = cblas_##p##dot(n, x, ix, y, iy); return CUBLAS_STATUS_SUCCESS; } \
    C2M_BLAS cublas##P##nrm2(cublasHandle_t, int n, const T* x, int ix, T* r) { C2M_READY; *r = cblas_##p##nrm2(n, x, ix); return CUBLAS_STATUS_SUCCESS; }                  \
    C2M_BLAS cublas##P##asum(cublasHandle_t, int n, const T* x, int ix, T* r) { C2M_READY; *r = cblas_##p##asum(n, x, ix); return CUBLAS_STATUS_SUCCESS; }                  \
    C2M_BLAS cublas##P##ger(cublasHandle_t, int m, int n, const T* a, const T* x, int ix, const T* y, int iy, T* A, int lda) { C2M_READY; cblas_##p##ger(102, m, n, *a, x, ix, y, iy, A, lda); return CUBLAS_STATUS_SUCCESS; } \
    C2M_BLAS cublas##P##symv(cublasHandle_t, cublasFillMode_t u, int n, const T* a, const T* A, int lda, const T* x, int ix, const T* b, T* y, int iy) { C2M_READY; cblas_##p##symv(102, c2m::blas::uplo(u), n, *a, A, lda, x, ix, *b, y, iy); return CUBLAS_STATUS_SUCCESS; } \
    C2M_BLAS cublas##P##rot(cublasHandle_t, int n, T* x, int ix, T* y, int iy, const T* c, const T* s) { C2M_READY; cblas_##p##rot(n, x, ix, y, iy, *c, *s); return CUBLAS_STATUS_SUCCESS; } \
    C2M_BLAS cublasI##p##amin(cublasHandle_t, int n, const T* x, int ix, int* r) { C2M_READY; *r = n > 0; for (int i = 1; i < n; ++i) if (fabs(x[(long)i * ix]) < fabs(x[(long)(*r - 1) * ix])) *r = i + 1; return CUBLAS_STATUS_SUCCESS; } \
    C2M_BLAS cublas##P##geam(cublasHandle_t, cublasOperation_t ta, cublasOperation_t tb, int m, int n, const T* a, const T* A, int lda, const T* b, const T* B, int ldb, T* C, int ldc) { C2M_READY; for (int j = 0; j < n; ++j) for (int i = 0; i < m; ++i) C[(long)j * ldc + i] = *a * (ta == CUBLAS_OP_N ? A[(long)j * lda + i] : A[(long)i * lda + j]) + *b * (tb == CUBLAS_OP_N ? B[(long)j * ldb + i] : B[(long)i * ldb + j]); return CUBLAS_STATUS_SUCCESS; }
C2M_BLAS_REAL(S, s, float) C2M_BLAS_REAL(D, d, double)
#undef C2M_BLAS_REAL
C2M_BLAS cublasCdotu(cublasHandle_t, int n, const float2* x, int ix, const float2* y, int iy, float2* r) { C2M_READY; cblas_cdotu_sub(n, x, ix, y, iy, r); return CUBLAS_STATUS_SUCCESS; }
C2M_BLAS cublasCdotc(cublasHandle_t, int n, const float2* x, int ix, const float2* y, int iy, float2* r) { C2M_READY; cblas_cdotc_sub(n, x, ix, y, iy, r); return CUBLAS_STATUS_SUCCESS; }
C2M_BLAS cublasZdotu(cublasHandle_t, int n, const double2* x, int ix, const double2* y, int iy, double2* r) { C2M_READY; cblas_zdotu_sub(n, x, ix, y, iy, r); return CUBLAS_STATUS_SUCCESS; }
C2M_BLAS cublasZdotc(cublasHandle_t, int n, const double2* x, int ix, const double2* y, int iy, double2* r) { C2M_READY; cblas_zdotc_sub(n, x, ix, y, iy, r); return CUBLAS_STATUS_SUCCESS; }
C2M_BLAS cublasScnrm2(cublasHandle_t, int n, const float2* x, int ix, float* r) { C2M_READY; *r = cblas_scnrm2(n, x, ix); return CUBLAS_STATUS_SUCCESS; }
C2M_BLAS cublasDznrm2(cublasHandle_t, int n, const double2* x, int ix, double* r) { C2M_READY; *r = cblas_dznrm2(n, x, ix); return CUBLAS_STATUS_SUCCESS; }
/* mixed types: half and bfloat16 are widened to float, multiplied, and rounded once */
C2M_BLAS cublasGemmEx(cublasHandle_t h, cublasOperation_t ta, cublasOperation_t tb, int m, int n, int k, const void* alpha, const void* A, cudaDataType at, int lda, const void* B, cudaDataType bt, int ldb, const void* beta, void* C, cudaDataType ct, int ldc, cublasComputeType_t compute, cublasGemmAlgo_t) {
    if (at == CUDA_R_64F && bt == CUDA_R_64F && ct == CUDA_R_64F) return cublasDgemm(h, ta, tb, m, n, k, (const double*)alpha, (const double*)A, lda, (const double*)B, ldb, (const double*)beta, (double*)C, ldc);
    if (at == CUDA_R_32F && bt == CUDA_R_32F && ct == CUDA_R_32F) return cublasSgemm(h, ta, tb, m, n, k, (const float*)alpha, (const float*)A, lda, (const float*)B, ldb, (const float*)beta, (float*)C, ldc);
    for (cudaDataType t : {at, bt, ct}) if (t != CUDA_R_32F && t != CUDA_R_16F && t != CUDA_R_16BF) return CUBLAS_STATUS_NOT_SUPPORTED;
    C2M_READY;
    const float a = compute == CUBLAS_COMPUTE_16F ? (float)*(const __half*)alpha : *(const float*)alpha, b = compute == CUBLAS_COMPUTE_16F ? (float)*(const __half*)beta : *(const float*)beta;
    const size_t na = (size_t)lda * (ta == CUBLAS_OP_N ? k : m), nb = (size_t)ldb * (tb == CUBLAS_OP_N ? n : k), nc = (size_t)ldc * n;
    std::vector<float> fa(na), fb(nb), fc(nc);
    for (size_t i = 0; i < na; ++i) fa[i] = c2m::blas::load(A, at, i);
    for (size_t i = 0; i < nb; ++i) fb[i] = c2m::blas::load(B, bt, i);
    if (b != 0) for (size_t i = 0; i < nc; ++i) fc[i] = c2m::blas::load(C, ct, i);
    cblas_sgemm(102, c2m::blas::op(ta), c2m::blas::op(tb), m, n, k, a, fa.data(), lda, fb.data(), ldb, b, fc.data(), ldc);
    for (int j = 0; j < n; ++j) for (int i = 0; i < m; ++i) c2m::blas::store(C, ct, (size_t)j * ldc + i, fc[(size_t)j * ldc + i]);
    return CUBLAS_STATUS_SUCCESS;
}
C2M_BLAS cublasGemmStridedBatchedEx(cublasHandle_t h, cublasOperation_t ta, cublasOperation_t tb, int m, int n, int k, const void* a, const void* A, cudaDataType at, int lda, long long sa, const void* B, cudaDataType bt, int ldb, long long sb, const void* b, void* C, cudaDataType ct, int ldc, long long sc, int count, cublasComputeType_t compute, cublasGemmAlgo_t algo) {
    for (int i = 0; i < count; ++i) if (cublasStatus_t e = cublasGemmEx(h, ta, tb, m, n, k, a, (const char*)A + i * sa * c2m::blas::bytes(at), at, lda, (const char*)B + i * sb * c2m::blas::bytes(bt), bt, ldb, b, (char*)C + i * sc * c2m::blas::bytes(ct), ct, ldc, compute, algo)) return e;
    return CUBLAS_STATUS_SUCCESS;
}
#undef C2M_BLAS
inline cublasStatus_t cublasHgemm(cublasHandle_t h, cublasOperation_t ta, cublasOperation_t tb, int m, int n, int k, const __half* a, const __half* A, int lda, const __half* B, int ldb, const __half* b, __half* C, int ldc) { return cublasGemmEx(h, ta, tb, m, n, k, a, A, CUDA_R_16F, lda, B, CUDA_R_16F, ldb, b, C, CUDA_R_16F, ldc, CUBLAS_COMPUTE_16F, CUBLAS_GEMM_DEFAULT); }
inline cublasStatus_t cublasHgemmStridedBatched(cublasHandle_t h, cublasOperation_t ta, cublasOperation_t tb, int m, int n, int k, const __half* a, const __half* A, int lda, long long sa, const __half* B, int ldb, long long sb, const __half* b, __half* C, int ldc, long long sc, int count) { for (int i = 0; i < count; ++i) if (cublasStatus_t e = cublasHgemm(h, ta, tb, m, n, k, a, A + i * sa, lda, B + i * sb, ldb, b, C + i * sc, ldc)) return e; return CUBLAS_STATUS_SUCCESS; }
inline cublasStatus_t cublasHgemmBatched(cublasHandle_t h, cublasOperation_t ta, cublasOperation_t tb, int m, int n, int k, const __half* a, const __half* const A[], int lda, const __half* const B[], int ldb, const __half* b, __half* const C[], int ldc, int count) { if (cublasStatus_t e = c2m::blas::ready()) return e; for (int i = 0; i < count; ++i) if (cublasStatus_t e = cublasHgemm(h, ta, tb, m, n, k, a, A[i], lda, B[i], ldb, b, C[i], ldc)) return e; return CUBLAS_STATUS_SUCCESS; }
