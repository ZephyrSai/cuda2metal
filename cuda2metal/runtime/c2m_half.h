/* __half and __nv_bfloat16: comparisons, saturation, conversions, maths and pairs. Part of cuda2metal (MIT License).
 * One text for three compilers: Metal, clang while translating, and the CPU checker. Everything is worked out in float and
 * rounded once at the end. cuda_fp16.h, cuda_bf16.h and cuda2metal_device.h say for which type, where it is known. */
#pragma once
#ifdef __METAL_VERSION__
#define C2M_HFN inline
#else
#define C2M_HFN __host__ __device__ inline
#endif
namespace c2m {
C2M_HFN float unit(float x) { return x > 0.0f ? (x < 1.0f ? x : 1.0f) : 0.0f; }          /* NaN becomes 0, as in CUDA */
C2M_HFN float positive(float x) { return x < 0.0f ? 0.0f : x; }
}
/* H: the type, H2: a pair, TWO: puts two together */
#define C2M_HALF_COMPARE(H, H2, TWO, N, OP)                                                                                       \
    C2M_HFN bool __h##N(H a, H b) { return (float)a OP (float)b; }                                                                \
    C2M_HFN bool __h##N##u(H a, H b) { return (float)a OP (float)b || !((float)a == (float)a) || !((float)b == (float)b); }       \
    C2M_HFN H2 __h##N##2(H2 a, H2 b) { return TWO(H(__h##N(a.x, b.x) ? 1.0f : 0.0f), H(__h##N(a.y, b.y) ? 1.0f : 0.0f)); }        \
    C2M_HFN H2 __h##N##u2(H2 a, H2 b) { return TWO(H(__h##N##u(a.x, b.x) ? 1.0f : 0.0f), H(__h##N##u(a.y, b.y) ? 1.0f : 0.0f)); } \
    C2M_HFN bool __hb##N##2(H2 a, H2 b) { return __h##N(a.x, b.x) && __h##N(a.y, b.y); }                                          \
    C2M_HFN bool __hb##N##u2(H2 a, H2 b) { return __h##N##u(a.x, b.x) && __h##N##u(a.y, b.y); }
#define C2M_HALF_F(H, N, E)                                            \
    C2M_HFN H N(H a) { const float x = (float)a; return H(float(E)); }
#define C2M_HALF_F2(H, H2, TWO, N)                               \
    C2M_HFN H2 h2##N(H2 a) { return TWO(h##N(a.x), h##N(a.y)); }
/* what both types lack without this file */
#define C2M_HALF_BOTH(H, H2, TWO)                                                                                                                                                       \
    C2M_HALF_COMPARE(H, H2, TWO, eq, ==) C2M_HALF_COMPARE(H, H2, TWO, ne, !=) C2M_HALF_COMPARE(H, H2, TWO, lt, <)                                                                       \
    C2M_HALF_COMPARE(H, H2, TWO, le, <=) C2M_HALF_COMPARE(H, H2, TWO, gt, >) C2M_HALF_COMPARE(H, H2, TWO, ge, >=)                                                                       \
    C2M_HFN H __hadd_sat(H a, H b) { return H(c2m::unit((float)__hadd(a, b))); }                                                                                                        \
    C2M_HFN H __hsub_sat(H a, H b) { return H(c2m::unit((float)__hsub(a, b))); }                                                                                                        \
    C2M_HFN H __hmul_sat(H a, H b) { return H(c2m::unit((float)__hmul(a, b))); }                                                                                                        \
    C2M_HFN H __hdiv_sat(H a, H b) { return H(c2m::unit((float)__hdiv(a, b))); }                                                                                                        \
    C2M_HFN H __hfma_sat(H a, H b, H c) { return H(c2m::unit((float)__hfma(a, b, c))); }                                                                                                \
    C2M_HFN H __hfma_relu(H a, H b, H c) { return H(c2m::positive((float)__hfma(a, b, c))); }                                                                                           \
    C2M_HFN H __hadd_rn(H a, H b) { return __hadd(a, b); }                                                                                                                              \
    C2M_HFN H __habs(H a) { return H(fabsf((float)a)); }                                                                                                                                \
    C2M_HFN H2 __hadd2_sat(H2 a, H2 b) { return TWO(__hadd_sat(a.x, b.x), __hadd_sat(a.y, b.y)); }                                                                                      \
    C2M_HFN H2 __hsub2_sat(H2 a, H2 b) { return TWO(__hsub_sat(a.x, b.x), __hsub_sat(a.y, b.y)); }                                                                                      \
    C2M_HFN H2 __hmul2_sat(H2 a, H2 b) { return TWO(__hmul_sat(a.x, b.x), __hmul_sat(a.y, b.y)); }                                                                                      \
    C2M_HFN H2 __hfma2_sat(H2 a, H2 b, H2 c) { return TWO(__hfma_sat(a.x, b.x, c.x), __hfma_sat(a.y, b.y, c.y)); }                                                                      \
    C2M_HFN H2 __hfma2_relu(H2 a, H2 b, H2 c) { return TWO(__hfma_relu(a.x, b.x, c.x), __hfma_relu(a.y, b.y, c.y)); }                                                                   \
    C2M_HFN H2 __habs2(H2 a) { return TWO(__habs(a.x), __habs(a.y)); }                                                                                                                  \
    /* a pair as a complex number: a * b + c */                                                                                                                                         \
    C2M_HFN H2 __hcmadd(H2 a, H2 b, H2 c) { return TWO(__hfma(__hneg(a.y), b.y, __hfma(a.x, b.x, c.x)), __hfma(a.y, b.x, __hfma(a.x, b.y, c.y))); }                                     \
    C2M_HFN H2 __hcmul(H2 a, H2 b) { return __hcmadd(a, b, TWO(H(0.0f), H(0.0f))); }                                                                                                    \
    C2M_HALF_F(H, hexp2, exp2f(x)) C2M_HALF_F(H, hexp10, exp2f(x * 3.32192809f)) C2M_HALF_F(H, hlog2, log2f(x)) C2M_HALF_F(H, hlog10, log10f(x))                                                     \
    C2M_HALF_F(H, htrunc, truncf(x)) C2M_HALF_F(H, hrint, rintf(x))                                                                                                                     \
    C2M_HALF_F2(H, H2, TWO, sqrt) C2M_HALF_F2(H, H2, TWO, rsqrt) C2M_HALF_F2(H, H2, TWO, rcp) C2M_HALF_F2(H, H2, TWO, exp) C2M_HALF_F2(H, H2, TWO, exp2) C2M_HALF_F2(H, H2, TWO, exp10) \
    C2M_HALF_F2(H, H2, TWO, log) C2M_HALF_F2(H, H2, TWO, log2) C2M_HALF_F2(H, H2, TWO, log10) C2M_HALF_F2(H, H2, TWO, sin) C2M_HALF_F2(H, H2, TWO, cos) C2M_HALF_F2(H, H2, TWO, tanh)   \
    C2M_HALF_F2(H, H2, TWO, floor) C2M_HALF_F2(H, H2, TWO, ceil) C2M_HALF_F2(H, H2, TWO, trunc) C2M_HALF_F2(H, H2, TWO, rint)                                                           \
    C2M_HFN H2 __lowlow2half2(H2 a, H2 b) { return TWO(a.x, b.x); }                                                                                                                     \
    C2M_HFN H2 __highhigh2half2(H2 a, H2 b) { return TWO(a.y, b.y); }                                                                                                                   \
    C2M_HFN H2 __lowhigh2highlow(H2 a) { return TWO(a.y, a.x); }
/* what only bfloat16 lacks; the scalars that __half has already */
#define C2M_HALF_BF16(H, H2, TWO)                                                                                                                                                              \
    C2M_HFN H __hsub(H a, H b) { return H((float)a - (float)b); }                                                                                                                              \
    C2M_HFN H __hdiv(H a, H b) { return H((float)a / (float)b); }                                                                                                                              \
    C2M_HFN H __hfma(H a, H b, H c) { return H(c2m::real<float>::fma((float)a, (float)b, (float)c)); }                                                                                         \
    C2M_HFN H __hneg(H a) { return H(-(float)a); }                                                                                                                                             \
    C2M_HFN H __hmax(H a, H b) { return H(fmaxf((float)a, (float)b)); }                                                                                                                        \
    C2M_HFN H __hmin(H a, H b) { return H(fminf((float)a, (float)b)); }                                                                                                                        \
    C2M_HFN bool __hisnan(H a) { return !((float)a == (float)a); }                                                                                                                             \
    C2M_HFN int __hisinf(H a) { return fabsf((float)a) > 3.4028234e38f ? ((float)a > 0.0f ? 1 : -1) : 0; }                                                                                     \
    C2M_HFN H2 __hdiv2(H2 a, H2 b) { return TWO(__hdiv(a.x, b.x), __hdiv(a.y, b.y)); }                                                                                                         \
    C2M_HFN H2 __hfma2(H2 a, H2 b, H2 c) { return TWO(__hfma(a.x, b.x, c.x), __hfma(a.y, b.y, c.y)); }                                                                                         \
    C2M_HFN H2 __hneg2(H2 a) { return TWO(__hneg(a.x), __hneg(a.y)); }                                                                                                                         \
    C2M_HFN H2 __hmax2(H2 a, H2 b) { return TWO(__hmax(a.x, b.x), __hmax(a.y, b.y)); }                                                                                                         \
    C2M_HFN H2 __hmin2(H2 a, H2 b) { return TWO(__hmin(a.x, b.x), __hmin(a.y, b.y)); }                                                                                                         \
    C2M_HALF_F(H, hsqrt, sqrtf(x)) C2M_HALF_F(H, hrsqrt, 1.0f / sqrtf(x)) C2M_HALF_F(H, hrcp, 1.0f / x) C2M_HALF_F(H, hexp, expf(x)) C2M_HALF_F(H, hlog, logf(x)) C2M_HALF_F(H, hsin, sinf(x)) \
    C2M_HALF_F(H, hcos, cosf(x)) C2M_HALF_F(H, htanh, tanhf(x)) C2M_HALF_F(H, hfloor, floorf(x)) C2M_HALF_F(H, hceil, ceilf(x)) C2M_HALF_F(H, habs, fabsf(x))                                  \
    C2M_HFN H2 make_bfloat162(H a, H b) { return TWO(a, b); }                                                                                                                                  \
    C2M_HFN H __low2bfloat16(H2 a) { return a.x; }                                                                                                                                             \
    C2M_HFN H __high2bfloat16(H2 a) { return a.y; }
/* NAME: __half2 or __bfloat162; BACK: 2half or 2bfloat16 */
#define C2M_HALF_CAST(H, NAME, BACK, KIND, T)                                                                                    \
    C2M_HFN T NAME##KIND##_rn(H a) { return (T)rintf((float)a); } C2M_HFN T NAME##KIND##_rz(H a) { return (T)(float)a; }         \
    C2M_HFN T NAME##KIND##_ru(H a) { return (T)ceilf((float)a); } C2M_HFN T NAME##KIND##_rd(H a) { return (T)floorf((float)a); } \
    C2M_HFN H __##KIND##BACK##_rn(T a) { return H((float)a); }
#define C2M_HALF_CASTS(H, NAME, BACK)                                                                                                                                                   \
    C2M_HALF_CAST(H, NAME, BACK, int, int) C2M_HALF_CAST(H, NAME, BACK, uint, unsigned) C2M_HALF_CAST(H, NAME, BACK, short, short) C2M_HALF_CAST(H, NAME, BACK, ushort, unsigned short) \
    C2M_HALF_CAST(H, NAME, BACK, ll, c2m_i64) C2M_HALF_CAST(H, NAME, BACK, ull, c2m_u64)
