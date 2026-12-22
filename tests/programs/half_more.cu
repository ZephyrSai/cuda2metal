// the rest of cuda_fp16.h and cuda_bf16.h: comparisons, pairs, saturation, conversions, maths. The GPU against the host, to the last bit where it is exact
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include "check.h"
enum { EXACT = 62, CLOSE = 24 };
template <class H> struct Kind;
template <> struct Kind<__half> { typedef __half2 pair; __host__ __device__ static __half make(float x) { return __float2half(x); } __host__ __device__ static __half2 two(__half a, __half b) { return __halves2half2(a, b); } __host__ __device__ static unsigned bits(__half h) { return __half_as_ushort(h); } };
template <> struct Kind<__nv_bfloat16> { typedef __nv_bfloat162 pair; __host__ __device__ static __nv_bfloat16 make(float x) { return __float2bfloat16(x); } __host__ __device__ static __nv_bfloat162 two(__nv_bfloat16 a, __nv_bfloat16 b) { return __halves2bfloat162(a, b); } __host__ __device__ static unsigned bits(__nv_bfloat16 h) { return __bfloat16_as_ushort(h); } };
template <class H> __host__ __device__ int exact(float x, float y, unsigned* o) {
    typedef Kind<H> K; const H a = K::make(x), b = K::make(y); const typename K::pair p = K::two(a, b), q = K::two(b, b); typename K::pair r; int n = 0;
    o[n++] = __heq(a, b); o[n++] = __hne(a, b); o[n++] = __hlt(a, b); o[n++] = __hle(a, b); o[n++] = __hgt(a, b); o[n++] = __hge(a, b);
    o[n++] = __hequ(a, b); o[n++] = __hneu(a, b); o[n++] = __hltu(a, b); o[n++] = __hleu(a, b); o[n++] = __hgtu(a, b); o[n++] = __hgeu(a, b);
    r = __heq2(p, q); o[n++] = K::bits(r.x); o[n++] = K::bits(r.y); r = __hne2(p, q); o[n++] = K::bits(r.x); r = __hlt2(p, q); o[n++] = K::bits(r.x); r = __hle2(p, q); o[n++] = K::bits(r.x); r = __hgt2(p, q); o[n++] = K::bits(r.x); r = __hge2(p, q); o[n++] = K::bits(r.x); o[n++] = K::bits(r.y);
    o[n++] = __hbeq2(p, q); o[n++] = __hbne2(p, q); o[n++] = __hblt2(p, q); o[n++] = __hble2(p, q); o[n++] = __hbgt2(p, q); o[n++] = __hbge2(p, q);
    o[n++] = K::bits(__hadd_sat(a, b)); o[n++] = K::bits(__hsub_sat(a, b)); o[n++] = K::bits(__hmul_sat(a, b)); o[n++] = K::bits(__hfma_sat(a, b, a)); o[n++] = K::bits(__hfma_relu(a, b, a));
    r = __hadd2_sat(p, q); o[n++] = K::bits(r.x); o[n++] = K::bits(r.y); r = __hmul2_sat(p, q); o[n++] = K::bits(r.y); r = __hfma2_sat(p, q, p); o[n++] = K::bits(r.x); r = __hfma2_relu(p, q, p); o[n++] = K::bits(r.x);
    r = __hcmadd(p, q, p); o[n++] = K::bits(r.x); o[n++] = K::bits(r.y); r = __habs2(p); o[n++] = K::bits(r.x); o[n++] = K::bits(__habs(a));
    r = __hneg2(p); o[n++] = K::bits(r.x); o[n++] = K::bits(__hneg(a)); r = __hmax2(p, q); o[n++] = K::bits(r.x); r = __hmin2(p, q); o[n++] = K::bits(r.x); o[n++] = K::bits(__hmax(a, b)); o[n++] = K::bits(__hmin(a, b));
    o[n++] = K::bits(hfloor(a)); o[n++] = K::bits(hceil(a)); o[n++] = K::bits(htrunc(a)); o[n++] = K::bits(hrint(a)); r = h2floor(p); o[n++] = K::bits(r.x); r = h2ceil(p); o[n++] = K::bits(r.y); r = h2trunc(p); o[n++] = K::bits(r.x); r = h2rint(p); o[n++] = K::bits(r.x);
    o[n++] = K::bits(__hsub(a, b)); o[n++] = K::bits(__hfma(a, b, a)); r = __hfma2(p, q, p); o[n++] = K::bits(r.x); o[n++] = __hisnan(a);
    return n;
}
__host__ __device__ int casts(float x, float y, unsigned* o) {
    int n = 0; const __half a = __float2half(x); const __nv_bfloat16 b = __float2bfloat16(x); const int k = (int)x;
    o[n++] = __half2int_rn(a); o[n++] = __half2int_rz(a); o[n++] = __half2int_ru(a); o[n++] = __half2int_rd(a); o[n++] = __half2short_rn(a); o[n++] = (unsigned)__half2ll_rn(a); o[n++] = __half2uint_rz(__habs(a));
    o[n++] = __half_as_ushort(__int2half_rn(k)); o[n++] = __half_as_ushort(__short2half_rn((short)k)); o[n++] = __half_as_ushort(__uint2half_rn((unsigned)(k < 0 ? -k : k))); o[n++] = __half_as_ushort(__ll2half_rn(k));
    o[n++] = __bfloat162int_rn(b); o[n++] = __bfloat162int_rz(b); o[n++] = __bfloat162int_ru(b); o[n++] = __bfloat162int_rd(b); o[n++] = __bfloat162short_rn(b); o[n++] = __bfloat162uint_rz(__habs(b)); o[n++] = __bfloat16_as_ushort(__int2bfloat16_rn(k));
    const __nv_bfloat162 p = make_bfloat162(b, __float2bfloat16(y)); o[n++] = __bfloat16_as_ushort(__low2bfloat16(p)); o[n++] = __bfloat16_as_ushort(__high2bfloat16(p));
    const __half2 h = make_half2(a, __float2half(y)), l = __lowlow2half2(h, h), g = __highhigh2half2(h, h), m = __lowhigh2highlow(h); o[n++] = __half_as_ushort(l.y); o[n++] = __half_as_ushort(g.x); o[n++] = __half_as_ushort(m.x);
    return n;
}
template <class H> __host__ __device__ int close(float x, float* o) {
    typedef Kind<H> K; const H a = K::make(fabsf(x) + 0.25f), c = K::make(x); typename K::pair r; int n = 0;
    o[n++] = (float)hexp2(c); o[n++] = (float)hexp10(K::make(x * 0.25f)); o[n++] = (float)hlog2(a); o[n++] = (float)hlog10(a); o[n++] = (float)hsqrt(a); o[n++] = (float)hrcp(a); o[n++] = (float)hrsqrt(a); o[n++] = (float)hexp(c); o[n++] = (float)hlog(a); o[n++] = (float)hsin(c); o[n++] = (float)hcos(c); o[n++] = (float)htanh(c);
    r = h2sqrt(K::two(a, a)); o[n++] = (float)r.y; r = h2rcp(K::two(a, a)); o[n++] = (float)r.x; r = h2rsqrt(K::two(a, a)); o[n++] = (float)r.x; r = h2exp(K::two(c, a)); o[n++] = (float)r.x; r = h2exp2(K::two(c, a)); o[n++] = (float)r.x; r = h2log(K::two(a, a)); o[n++] = (float)r.x; r = h2log2(K::two(a, a)); o[n++] = (float)r.x;
    r = h2sin(K::two(c, a)); o[n++] = (float)r.x; r = h2cos(K::two(c, a)); o[n++] = (float)r.y; r = h2tanh(K::two(c, a)); o[n++] = (float)r.x;
    return n;
}
__global__ void work(const float* x, const float* y, unsigned* e, unsigned* eb, unsigned* k, float* c, float* cb) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x; unsigned u[EXACT]; float f[CLOSE]; int n;
    n = exact<__half>(x[i], y[i], u); for (int j = 0; j < n; ++j) e[i * EXACT + j] = u[j];
    n = exact<__nv_bfloat16>(x[i], y[i], u); for (int j = 0; j < n; ++j) eb[i * EXACT + j] = u[j];
    n = casts(x[i], y[i], u); for (int j = 0; j < n; ++j) k[i * EXACT + j] = u[j];
    n = close<__half>(x[i], f); for (int j = 0; j < n; ++j) c[i * CLOSE + j] = f[j];
    n = close<__nv_bfloat16>(x[i], f); for (int j = 0; j < n; ++j) cb[i * CLOSE + j] = f[j];
}
int main() {
    const int n = 512; std::vector<float> x(n), y(n);
    for (int i = 0; i < n; ++i) { x[i] = (i * 37 % 257 - 128) / 32.0f; y[i] = i % 5 ? (i * 91 % 263 - 131) / 64.0f : x[i]; } x[7] = NAN; y[9] = NAN; x[11] = INFINITY; y[13] = -INFINITY;
    unsigned *e = gpu<unsigned>(n * EXACT), *eb = gpu<unsigned>(n * EXACT), *k = gpu<unsigned>(n * EXACT); float *c = gpu<float>(n * CLOSE), *cb = gpu<float>(n * CLOSE);
    work<<<n / 64, 64>>>(to_gpu(x), to_gpu(y), e, eb, k, c, cb);
    std::vector<unsigned> he = to_cpu(e, n * EXACT), hb = to_cpu(eb, n * EXACT), hk = to_cpu(k, n * EXACT); std::vector<float> hc = to_cpu(c, n * CLOSE), hcb = to_cpu(cb, n * CLOSE);
    for (int i = 0; i < n; ++i) {
        const bool odd = !(fabsf(x[i]) < 1000 && fabsf(y[i]) < 1000);        // NaNs may differ in their bits, and casts of them have no meaning
        unsigned u[EXACT]; float f[CLOSE]; int m = exact<__half>(x[i], y[i], u);
        for (int j = 0; j < m; ++j) if (!odd || j < 12) CHECK(he[i * EXACT + j] == u[j], "half %d of (%g, %g): %x, expected %x", j, x[i], y[i], he[i * EXACT + j], u[j]);
        m = exact<__nv_bfloat16>(x[i], y[i], u); for (int j = 0; j < m; ++j) if (!odd || j < 12) CHECK(hb[i * EXACT + j] == u[j], "bfloat16 %d of (%g, %g): %x, expected %x", j, x[i], y[i], hb[i * EXACT + j], u[j]);
        if (odd) continue;
        m = casts(x[i], y[i], u); for (int j = 0; j < m; ++j) CHECK(hk[i * EXACT + j] == u[j], "cast %d of %g: %x, expected %x", j, x[i], hk[i * EXACT + j], u[j]);
        m = close<__half>(x[i], f); for (int j = 0; j < m; ++j) CHECK(fabsf(hc[i * CLOSE + j] - f[j]) <= 0.002f * fmaxf(fabsf(f[j]), 0.5f), "half maths %d of %g: %g, expected %g", j, x[i], hc[i * CLOSE + j], f[j]);
        m = close<__nv_bfloat16>(x[i], f); for (int j = 0; j < m; ++j) CHECK(fabsf(hcb[i * CLOSE + j] - f[j]) <= 0.016f * fmaxf(fabsf(f[j]), 0.5f), "bfloat16 maths %d of %g: %g, expected %g", j, x[i], hcb[i * CLOSE + j], f[j]);
    }
    return finish();
}
