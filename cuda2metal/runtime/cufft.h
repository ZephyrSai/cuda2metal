/* cufft.h for macOS. Part of cuda2metal (MIT License).
 * Fourier transforms of any size in 1, 2 and 3 dimensions, single and double precision, with cuFFT's conventions (no
 * scaling, batches, strides). They run on the CPU, computed in double, and wait for the GPU first. */
#pragma once
#include <complex>
#include <thread>
#include <vector>
#include "cuComplex.h"
#include "cuda_runtime.h"

typedef enum { CUFFT_SUCCESS = 0, CUFFT_INVALID_PLAN = 1, CUFFT_ALLOC_FAILED = 2, CUFFT_INVALID_TYPE = 3, CUFFT_INVALID_VALUE = 4, CUFFT_INTERNAL_ERROR = 5, CUFFT_EXEC_FAILED = 6, CUFFT_INVALID_SIZE = 8 } cufftResult;
typedef enum { CUFFT_R2C = 0x2a, CUFFT_C2R = 0x2c, CUFFT_C2C = 0x29, CUFFT_D2Z = 0x6a, CUFFT_Z2D = 0x6c, CUFFT_Z2Z = 0x69 } cufftType;
#define CUFFT_FORWARD -1
#define CUFFT_INVERSE 1
typedef float cufftReal;
typedef double cufftDoubleReal;
typedef cuFloatComplex cufftComplex;
typedef cuDoubleComplex cufftDoubleComplex;
typedef int cufftHandle;

namespace c2m { namespace fft {
typedef std::complex<double> C;
struct Plan { int rank, n[3], istride, idist, ostride, odist, iembed[3], oembed[3], batch; cufftType type; bool used; };
inline std::vector<Plan>& plans() { static std::vector<Plan> p; return p; }
/* size a power of two, in place */
inline void radix2(std::vector<C>& a, int sign) {
    const size_t n = a.size();
    for (size_t i = 1, j = 0; i < n; ++i) { size_t bit = n >> 1; for (; j & bit; bit >>= 1) j ^= bit; j ^= bit; if (i < j) std::swap(a[i], a[j]); }
    std::vector<C> w(n / 2);
    for (size_t i = 0; i < n / 2; ++i) w[i] = std::polar(1.0, sign * 2 * M_PI * (double)i / (double)n);
    for (size_t len = 2; len <= n; len <<= 1)
        for (size_t i = 0; i < n; i += len)
            for (size_t k = 0; k < len / 2; ++k) { const C u = a[i + k], v = a[i + k + len / 2] * w[k * (n / len)]; a[i + k] = u + v; a[i + k + len / 2] = u - v; }
}
inline void transform(std::vector<C>& a, int sign) {
    const size_t n = a.size();
    if (n < 2) return;
    if (!(n & (n - 1))) { radix2(a, sign); return; }
    size_t m = 1;                                    /* any other size: Bluestein's convolution */
    while (m < 2 * n) m <<= 1;
    std::vector<C> w(n), x(m), y(m);
    for (size_t i = 0; i < n; ++i) w[i] = std::polar(1.0, sign * M_PI * (double)((unsigned long long)i * i % (2 * n)) / (double)n);
    for (size_t i = 0; i < n; ++i) x[i] = a[i] * w[i];
    y[0] = std::conj(w[0]);
    for (size_t i = 1; i < n; ++i) y[i] = y[m - i] = std::conj(w[i]);
    radix2(x, 1);
    radix2(y, 1);
    for (size_t i = 0; i < m; ++i) x[i] *= y[i];
    radix2(x, -1);
    for (size_t i = 0; i < n; ++i) a[i] = x[i] * w[i] / (double)m;
}
inline void all_axes(std::vector<C>& a, const int n[3], int sign) {
    const size_t total = (size_t)n[0] * n[1] * n[2];
    size_t step = total;
    for (int d = 0; d < 3; ++d) {
        step /= n[d];
        if (n[d] == 1) continue;
        std::vector<C> line(n[d]);
        for (size_t s = 0; s < total; ++s) {
            if (s / step % n[d]) continue;
            for (int i = 0; i < n[d]; ++i) line[i] = a[s + i * step];
            transform(line, sign);
            for (int i = 0; i < n[d]; ++i) a[s + i * step] = line[i];
        }
    }
}
template <class In, class Out, class Get, class Put> cufftResult run(int h, cufftType type, const In* in, Out* out, int sign, bool half_in, bool half_out, Get get, Put put) {
    if (h < 1 || h > (int)plans().size() || !plans()[h - 1].used) return CUFFT_INVALID_PLAN;
    const Plan p = plans()[h - 1];
    if (p.type != type) return CUFFT_INVALID_TYPE;
    if (cudaDeviceSynchronize() != cudaSuccess) return CUFFT_EXEC_FAILED;
    int n[3] = {1, 1, 1}, ie[3] = {1, 1, 1}, oe[3] = {1, 1, 1};
    for (int i = 0; i < p.rank; ++i) { n[3 - p.rank + i] = p.n[i]; ie[3 - p.rank + i] = p.iembed[i]; oe[3 - p.rank + i] = p.oembed[i]; }
    auto one = [&](int b) {
        std::vector<C> a((size_t)n[0] * n[1] * n[2]);
        const int hn = n[2] / 2 + 1;
        const long ib = (long)b * p.idist, ob = (long)b * p.odist;
        for (int x = 0; x < n[0]; ++x) for (int y = 0; y < n[1]; ++y) for (int z = 0; z < n[2]; ++z) {
            const bool mirror = half_in && z >= hn;      /* the missing half is the complex conjugate of the other */
            const int X = mirror ? (n[0] - x) % n[0] : x, Y = mirror ? (n[1] - y) % n[1] : y, Z = mirror ? n[2] - z : z;
            const C v = get(in[ib + (((long)X * ie[1] + Y) * ie[2] + Z) * p.istride]);
            a[((size_t)x * n[1] + y) * n[2] + z] = mirror ? std::conj(v) : v;
        }
        all_axes(a, n, sign);
        for (int x = 0; x < n[0]; ++x) for (int y = 0; y < n[1]; ++y) for (int z = 0; z < (half_out ? hn : n[2]); ++z)
            put(out[ob + (((long)x * oe[1] + y) * oe[2] + z) * p.ostride], a[((size_t)x * n[1] + y) * n[2] + z]);
    };
    const int workers = std::min<int>(p.batch, std::max(1u, std::thread::hardware_concurrency() / 2));
    if ((void*)in == (void*)out || workers < 2) { for (int b = 0; b < p.batch; ++b) one(b); return CUFFT_SUCCESS; }
    std::vector<std::thread> t;
    for (int w = 0; w < workers; ++w) t.emplace_back([&, w] { for (int b = w; b < p.batch; b += workers) one(b); });
    for (auto& x : t) x.join();
    return CUFFT_SUCCESS;
}
}}
inline cufftResult cufftPlanMany(cufftHandle* h, int rank, int* n, int* inembed, int istride, int idist, int* onembed, int ostride, int odist, cufftType type, int batch) {
    if (rank < 1 || rank > 3 || batch < 1) return CUFFT_INVALID_VALUE;
    c2m::fft::Plan p = {};
    p.rank = rank; p.type = type; p.batch = batch; p.used = true;
    const bool half_in = type == CUFFT_C2R || type == CUFFT_Z2D, half_out = type == CUFFT_R2C || type == CUFFT_D2Z;
    long is = 1, os = 1;
    for (int i = 0; i < rank; ++i) {
        if (n[i] < 1) return CUFFT_INVALID_SIZE;
        p.n[i] = n[i];
        const int half = n[i] / 2 + 1, last = i == rank - 1;
        p.iembed[i] = inembed ? inembed[i] : last && half_in ? half : n[i];
        p.oembed[i] = onembed ? onembed[i] : last && half_out ? half : n[i];
        is *= p.iembed[i]; os *= p.oembed[i];
    }
    const bool plain = !inembed || !onembed;             /* cuFFT ignores strides and distances without embed arrays */
    p.istride = plain ? 1 : istride; p.ostride = plain ? 1 : ostride;
    p.idist = plain ? (int)is : idist; p.odist = plain ? (int)os : odist;
    c2m::fft::plans().push_back(p);
    *h = (int)c2m::fft::plans().size();
    return CUFFT_SUCCESS;
}
inline cufftResult cufftPlan1d(cufftHandle* h, int n, cufftType t, int batch) { return cufftPlanMany(h, 1, &n, nullptr, 1, 0, nullptr, 1, 0, t, batch); }
inline cufftResult cufftPlan2d(cufftHandle* h, int a, int b, cufftType t) { int n[2] = {a, b}; return cufftPlanMany(h, 2, n, nullptr, 1, 0, nullptr, 1, 0, t, 1); }
inline cufftResult cufftPlan3d(cufftHandle* h, int a, int b, int c, cufftType t) { int n[3] = {a, b, c}; return cufftPlanMany(h, 3, n, nullptr, 1, 0, nullptr, 1, 0, t, 1); }
inline cufftResult cufftDestroy(cufftHandle h) { if (h < 1 || h > (int)c2m::fft::plans().size()) return CUFFT_INVALID_PLAN; c2m::fft::plans()[h - 1].used = false; return CUFFT_SUCCESS; }
inline cufftResult cufftSetStream(cufftHandle, cudaStream_t) { return CUFFT_SUCCESS; }
#define C2M_FFT_IN(V) [](const V& v) { return c2m::fft::C(v.x, v.y); }
#define C2M_FFT_RE(V) [](const V& v) { return c2m::fft::C(v, 0); }
#define C2M_FFT_OUT(V, R) [](V& o, const c2m::fft::C& v) { o.x = (R)v.real(); o.y = (R)v.imag(); }
#define C2M_FFT_OUTR(V) [](V& o, const c2m::fft::C& v) { o = (V)v.real(); }
inline cufftResult cufftExecC2C(cufftHandle h, cufftComplex* i, cufftComplex* o, int dir) { return c2m::fft::run(h, CUFFT_C2C, i, o, dir, false, false, C2M_FFT_IN(cufftComplex), C2M_FFT_OUT(cufftComplex, float)); }
inline cufftResult cufftExecZ2Z(cufftHandle h, cufftDoubleComplex* i, cufftDoubleComplex* o, int dir) { return c2m::fft::run(h, CUFFT_Z2Z, i, o, dir, false, false, C2M_FFT_IN(cufftDoubleComplex), C2M_FFT_OUT(cufftDoubleComplex, double)); }
inline cufftResult cufftExecR2C(cufftHandle h, cufftReal* i, cufftComplex* o) { return c2m::fft::run(h, CUFFT_R2C, i, o, -1, false, true, C2M_FFT_RE(cufftReal), C2M_FFT_OUT(cufftComplex, float)); }
inline cufftResult cufftExecD2Z(cufftHandle h, cufftDoubleReal* i, cufftDoubleComplex* o) { return c2m::fft::run(h, CUFFT_D2Z, i, o, -1, false, true, C2M_FFT_RE(cufftDoubleReal), C2M_FFT_OUT(cufftDoubleComplex, double)); }
inline cufftResult cufftExecC2R(cufftHandle h, cufftComplex* i, cufftReal* o) { return c2m::fft::run(h, CUFFT_C2R, i, o, 1, true, false, C2M_FFT_IN(cufftComplex), C2M_FFT_OUTR(cufftReal)); }
inline cufftResult cufftExecZ2D(cufftHandle h, cufftDoubleComplex* i, cufftDoubleReal* o) { return c2m::fft::run(h, CUFFT_Z2D, i, o, 1, true, false, C2M_FFT_IN(cufftDoubleComplex), C2M_FFT_OUTR(cufftDoubleReal)); }
