/* CUDA's less common intrinsics: halving adds, dot products, packed bytes and halfwords, casts and directed rounding.
 * Part of cuda2metal (MIT License). One text for three compilers: Metal, clang while translating, and the CPU checker.
 * cuda2metal_device.h and cuda_runtime.h include it; cuda2metal_double.h includes it again for the double half. */
#ifndef C2M_INTRINSICS
#define C2M_INTRINSICS
/* the names that cuda/atomic uses for how strict an operation is, and among whom */
namespace cuda {
namespace std { enum memory_order { memory_order_relaxed = 0, memory_order_consume = 1, memory_order_acquire = 2, memory_order_release = 3, memory_order_acq_rel = 4, memory_order_seq_cst = 5 }; }
using std::memory_order; using std::memory_order_relaxed; using std::memory_order_consume; using std::memory_order_acquire; using std::memory_order_release; using std::memory_order_acq_rel; using std::memory_order_seq_cst;
enum thread_scope { thread_scope_system = 0, thread_scope_device = 1, thread_scope_block = 2, thread_scope_thread = 3 };
}
/* its neighbour, and what kind of number it is. tiny: small enough for an error term to vanish, as Apple GPUs have no subnormal floats */
#define C2M_REAL_FLOAT                                                                                                                                     \
    static C2M_FN float step(float x, bool up) { const unsigned b = bits_of(x); return !(b << 1) ? of_bits(up ? 1u : 0x80000001u) : of_bits(up == !(b >> 31) ? b + 1 : b - 1); } \
    static C2M_FN bool finite(float x) { return (bits_of(x) >> 23 & 255) != 255; }                                                                          \
    static C2M_FN bool inf(float x) { return bits_of(x) << 1 == 0xff000000u; }                                                                              \
    static C2M_FN bool tiny(float x) { return (bits_of(x) >> 23 & 255) < 57; }
#ifdef __METAL_VERSION__
#define C2M_FN inline
typedef long c2m_i64;
typedef ulong c2m_u64;
namespace c2m {
inline uint word(uchar4 v) { return as_type<uint>(v); } inline uint word(char4 v) { return as_type<uint>(v); } inline uint word(ushort2 v) { return as_type<uint>(v); } inline uint word(short2 v) { return as_type<uint>(v); }
inline uint bits_of(float x) { return as_type<uint>(x); }
inline float of_bits(uint x) { return as_type<float>(x); }
template <class T> struct real;
template <> struct real<float> {
    static float fma(float a, float b, float c) { return metal::fma(a, b, c); } static float sqrt(float a) { return precise::sqrt(a); }
    static float floor(float a) { return metal::floor(a); } static float ceil(float a) { return metal::ceil(a); } static float rint(float a) { return metal::rint(a); }
    C2M_REAL_FLOAT
};
}
#else
#define C2M_FN __host__ __device__ inline
typedef long long c2m_i64;
typedef unsigned long long c2m_u64;
namespace c2m {
template <class T> C2M_FN unsigned word(const T& v) { union { T t; unsigned u; } x; x.t = v; return x.u; }
C2M_FN unsigned bits_of(float x) { union { float f; unsigned u; } v; v.f = x; return v.u; }
C2M_FN float of_bits(unsigned x) { union { float f; unsigned u; } v; v.u = x; return v.f; }
template <class T> struct real;
template <> struct real<float> {
    static C2M_FN float fma(float a, float b, float c) { return __builtin_fmaf(a, b, c); } static C2M_FN float sqrt(float a) { return __builtin_sqrtf(a); }
    static C2M_FN float floor(float a) { return __builtin_floorf(a); } static C2M_FN float ceil(float a) { return __builtin_ceilf(a); } static C2M_FN float rint(float a) { return __builtin_rintf(a); }
    C2M_REAL_FLOAT
};
}
#endif

/* ------------------------------------------------------------------ integers */
C2M_FN int __hadd(int x, int y) { return (x & y) + ((x ^ y) >> 1); }
C2M_FN int __rhadd(int x, int y) { return (x | y) - ((x ^ y) >> 1); }
C2M_FN unsigned __uhadd(unsigned x, unsigned y) { return (x & y) + ((x ^ y) >> 1); }
C2M_FN unsigned __urhadd(unsigned x, unsigned y) { return (x | y) - ((x ^ y) >> 1); }
C2M_FN unsigned __funnelshift_lc(unsigned lo, unsigned hi, unsigned s) { return s >= 32 ? lo : s ? hi << s | lo >> (32 - s) : hi; }
C2M_FN unsigned __funnelshift_rc(unsigned lo, unsigned hi, unsigned s) { return s >= 32 ? hi : s ? lo >> s | hi << (32 - s) : lo; }
C2M_FN unsigned umin(unsigned a, unsigned b) { return a < b ? a : b; }
C2M_FN unsigned umax(unsigned a, unsigned b) { return a > b ? a : b; }
C2M_FN c2m_i64 llmin(c2m_i64 a, c2m_i64 b) { return a < b ? a : b; }
C2M_FN c2m_i64 llmax(c2m_i64 a, c2m_i64 b) { return a > b ? a : b; }
C2M_FN c2m_u64 ullmin(c2m_u64 a, c2m_u64 b) { return a < b ? a : b; }
C2M_FN c2m_u64 ullmax(c2m_u64 a, c2m_u64 b) { return a > b ? a : b; }
C2M_FN unsigned short __nv_bswap16(unsigned short x) { return (unsigned short)(x << 8 | x >> 8); }
C2M_FN unsigned __nv_bswap32(unsigned x) { return x << 24 | (x & 0xff00u) << 8 | (x >> 8 & 0xff00u) | x >> 24; }
C2M_FN c2m_u64 __nv_bswap64(c2m_u64 x) { return (c2m_u64)__nv_bswap32((unsigned)x) << 32 | __nv_bswap32((unsigned)(x >> 32)); }
/* where the offset-th set bit is, counting from bit `base` upwards (or downwards if offset is negative) */
C2M_FN unsigned __fns(unsigned mask, unsigned base, int offset) {
    if (offset == 0) return mask >> (base & 31) & 1 ? base : 0xffffffffu;
    const int step = offset > 0 ? 1 : -1;
    int left = offset > 0 ? offset : -offset;
    for (int at = (int)base; at >= 0 && at < 32; at += step) if ((mask >> at & 1) && --left == 0) return (unsigned)at;
    return 0xffffffffu;
}
/* dot products of bytes, lowest byte first */
C2M_FN unsigned __dp4a(unsigned a, unsigned b, unsigned c) { for (int s = 0; s < 32; s += 8) c += (a >> s & 255u) * (b >> s & 255u); return c; }
C2M_FN int __dp4a(int a, int b, int c) { for (int s = 24; s >= 0; s -= 8) c = (int)((unsigned)c + (unsigned)(((int)((unsigned)a << s) >> 24) * ((int)((unsigned)b << s) >> 24))); return c; }
C2M_FN unsigned __dp2a_lo(unsigned a, unsigned b, unsigned c) { return c + (a & 0xffffu) * (b & 255u) + (a >> 16) * (b >> 8 & 255u); }
C2M_FN int __dp2a_lo(int a, int b, int c) { return (int)((unsigned)c + (unsigned)(((int)((unsigned)a << 16) >> 16) * ((int)((unsigned)b << 24) >> 24)) + (unsigned)((a >> 16) * ((int)((unsigned)b << 16) >> 24))); }
C2M_FN unsigned __dp2a_hi(unsigned a, unsigned b, unsigned c) { return __dp2a_lo(a, b >> 16, c); }
C2M_FN int __dp2a_hi(int a, int b, int c) { return __dp2a_lo(a, b >> 16, c); }
C2M_FN unsigned __dp4a(uchar4 a, uchar4 b, unsigned c) { return __dp4a(c2m::word(a), c2m::word(b), c); }
C2M_FN int __dp4a(char4 a, char4 b, int c) { return __dp4a((int)c2m::word(a), (int)c2m::word(b), c); }
C2M_FN unsigned __dp2a_lo(ushort2 a, uchar4 b, unsigned c) { return __dp2a_lo(c2m::word(a), c2m::word(b), c); }
C2M_FN int __dp2a_lo(short2 a, char4 b, int c) { return __dp2a_lo((int)c2m::word(a), (int)c2m::word(b), c); }
C2M_FN unsigned __dp2a_hi(ushort2 a, uchar4 b, unsigned c) { return __dp2a_hi(c2m::word(a), c2m::word(b), c); }
C2M_FN int __dp2a_hi(short2 a, char4 b, int c) { return __dp2a_hi((int)c2m::word(a), (int)c2m::word(b), c); }

/* ------------------------------------------------------------------ two halfwords or four bytes in one word
 * In E: as, bs are one lane as signed numbers, au, bu as unsigned ones; lo, hi, top are the limits of its type. */
#define C2M_LANES(NAME, W, ARGS, JOIN, E)                                                                                   \
    C2M_FN unsigned NAME ARGS {                                                                                             \
        const int hi = (1 << (W - 1)) - 1, lo = -hi - 1, top = (1 << W) - 1;                                                \
        unsigned r = 0;                                                                                                     \
        for (int s = 0; s < 32; s += W) {                                                                                   \
            const int as = (int)(a << (32 - W - s)) >> (32 - W), bs = (int)(b << (32 - W - s)) >> (32 - W);                  \
            const int au = (int)(a >> s) & top, bu = (int)(b >> s) & top;                                                   \
            (void)as; (void)bs; (void)au; (void)bu;                                                              \
            const int v = E;                                                                                                \
            r JOIN;                                                                                                         \
        }                                                                                                                   \
        (void)lo; (void)hi;                                                                                                     \
        return r;                                                                                                           \
    }
#define C2M_CLAMP(x, l, h) ((x) < (l) ? (l) : (x) > (h) ? (h) : (x))
#define C2M_V1(N, E) C2M_LANES(__##N##2, 16, (unsigned a, unsigned b = 0), |= ((unsigned)v & 0xffffu) << s, E) C2M_LANES(__##N##4, 8, (unsigned a, unsigned b = 0), |= ((unsigned)v & 0xffu) << s, E)
#define C2M_V2(N, E) C2M_LANES(__##N##2, 16, (unsigned a, unsigned b), |= ((unsigned)v & 0xffffu) << s, E) C2M_LANES(__##N##4, 8, (unsigned a, unsigned b), |= ((unsigned)v & 0xffu) << s, E)
#define C2M_VSUM(N, E) C2M_LANES(__##N##2, 16, (unsigned a, unsigned b), += (unsigned)v, E) C2M_LANES(__##N##4, 8, (unsigned a, unsigned b), += (unsigned)v, E)
#define C2M_ABS(x) ((x) < 0 ? -(x) : (x))
C2M_V1(vabs, C2M_ABS(as)) C2M_V1(vabsss, C2M_CLAMP(C2M_ABS(as), lo, hi)) C2M_V1(vneg, -as) C2M_V1(vnegss, C2M_CLAMP(-as, lo, hi))
C2M_V2(vabsdiffs, C2M_ABS(as - bs)) C2M_V2(vabsdiffu, C2M_ABS(au - bu)) C2M_VSUM(vsads, C2M_ABS(as - bs)) C2M_VSUM(vsadu, C2M_ABS(au - bu))
C2M_V2(vadd, au + bu) C2M_V2(vaddss, C2M_CLAMP(as + bs, lo, hi)) C2M_V2(vaddus, C2M_CLAMP(au + bu, 0, top))
C2M_V2(vsub, au - bu) C2M_V2(vsubss, C2M_CLAMP(as - bs, lo, hi)) C2M_V2(vsubus, C2M_CLAMP(au - bu, 0, top))
C2M_V2(vavgs, (as + bs + (as + bs >= 0 ? 1 : -1)) / 2) C2M_V2(vavgu, (au + bu + 1) >> 1) C2M_V2(vhaddu, (au + bu) >> 1)
C2M_V2(vmaxs, as > bs ? as : bs) C2M_V2(vmaxu, au > bu ? au : bu) C2M_V2(vmins, as < bs ? as : bs) C2M_V2(vminu, au < bu ? au : bu)
#define C2M_VCOMPARE(N, E) C2M_V2(vcmp##N, (E) ? -1 : 0) C2M_V2(vset##N, (E) ? 1 : 0)
C2M_VCOMPARE(eq, au == bu) C2M_VCOMPARE(ne, au != bu) C2M_VCOMPARE(ges, as >= bs) C2M_VCOMPARE(geu, au >= bu) C2M_VCOMPARE(gts, as > bs) C2M_VCOMPARE(gtu, au > bu)
C2M_VCOMPARE(les, as <= bs) C2M_VCOMPARE(leu, au <= bu) C2M_VCOMPARE(lts, as < bs) C2M_VCOMPARE(ltu, au < bu)
#undef C2M_VCOMPARE
#undef C2M_VSUM
#undef C2M_V1
#undef C2M_LANES
#undef C2M_CLAMP
#undef C2M_ABS
/* three operands: add then max or min, and the largest or smallest of three. _relu: not below zero */
C2M_FN int __viaddmax_s32(int a, int b, int c) { const int s = (int)((unsigned)a + (unsigned)b); return s > c ? s : c; }
C2M_FN int __viaddmin_s32(int a, int b, int c) { const int s = (int)((unsigned)a + (unsigned)b); return s < c ? s : c; }
C2M_FN unsigned __viaddmax_u32(unsigned a, unsigned b, unsigned c) { return umax(a + b, c); }
C2M_FN unsigned __viaddmin_u32(unsigned a, unsigned b, unsigned c) { return umin(a + b, c); }
C2M_FN int __vimax_s32_relu(int a, int b) { const int m = a > b ? a : b; return m > 0 ? m : 0; }
C2M_FN int __vimin_s32_relu(int a, int b) { const int m = a < b ? a : b; return m > 0 ? m : 0; }
C2M_FN int __vimax3_s32(int a, int b, int c) { const int m = a > b ? a : b; return m > c ? m : c; }
C2M_FN int __vimin3_s32(int a, int b, int c) { const int m = a < b ? a : b; return m < c ? m : c; }
C2M_FN unsigned __vimax3_u32(unsigned a, unsigned b, unsigned c) { return umax(umax(a, b), c); }
C2M_FN unsigned __vimin3_u32(unsigned a, unsigned b, unsigned c) { return umin(umin(a, b), c); }
C2M_FN int __viaddmax_s32_relu(int a, int b, int c) { return __vimax_s32_relu(__viaddmax_s32(a, b, c), 0); }
C2M_FN int __viaddmin_s32_relu(int a, int b, int c) { return __vimax_s32_relu(__viaddmin_s32(a, b, c), 0); }
C2M_FN int __vimax3_s32_relu(int a, int b, int c) { return __vimax_s32_relu(__vimax3_s32(a, b, c), 0); }
C2M_FN int __vimin3_s32_relu(int a, int b, int c) { return __vimax_s32_relu(__vimin3_s32(a, b, c), 0); }
C2M_FN unsigned __viaddmax_s16x2(unsigned a, unsigned b, unsigned c) { return __vmaxs2(__vadd2(a, b), c); }
C2M_FN unsigned __viaddmin_s16x2(unsigned a, unsigned b, unsigned c) { return __vmins2(__vadd2(a, b), c); }
C2M_FN unsigned __viaddmax_u16x2(unsigned a, unsigned b, unsigned c) { return __vmaxu2(__vadd2(a, b), c); }
C2M_FN unsigned __viaddmin_u16x2(unsigned a, unsigned b, unsigned c) { return __vminu2(__vadd2(a, b), c); }
C2M_FN unsigned __vimax3_s16x2(unsigned a, unsigned b, unsigned c) { return __vmaxs2(__vmaxs2(a, b), c); }
C2M_FN unsigned __vimin3_s16x2(unsigned a, unsigned b, unsigned c) { return __vmins2(__vmins2(a, b), c); }
C2M_FN unsigned __vimax3_u16x2(unsigned a, unsigned b, unsigned c) { return __vmaxu2(__vmaxu2(a, b), c); }
C2M_FN unsigned __vimin3_u16x2(unsigned a, unsigned b, unsigned c) { return __vminu2(__vminu2(a, b), c); }
C2M_FN unsigned __vimax_s16x2_relu(unsigned a, unsigned b) { return __vmaxs2(__vmaxs2(a, b), 0); }
C2M_FN unsigned __vimin_s16x2_relu(unsigned a, unsigned b) { return __vmaxs2(__vmins2(a, b), 0); }
C2M_FN unsigned __viaddmax_s16x2_relu(unsigned a, unsigned b, unsigned c) { return __vmaxs2(__viaddmax_s16x2(a, b, c), 0); }
C2M_FN unsigned __viaddmin_s16x2_relu(unsigned a, unsigned b, unsigned c) { return __vmaxs2(__viaddmin_s16x2(a, b, c), 0); }
C2M_FN unsigned __vimax3_s16x2_relu(unsigned a, unsigned b, unsigned c) { return __vmaxs2(__vimax3_s16x2(a, b, c), 0); }
C2M_FN unsigned __vimin3_s16x2_relu(unsigned a, unsigned b, unsigned c) { return __vmaxs2(__vimin3_s16x2(a, b, c), 0); }

/* ------------------------------------------------------------------ casts. rn nearest, rd down, ru up, rz toward zero */
#define C2M_TO_INT(NAME, T, F)                                                                      \
    C2M_FN T NAME##_rn(F x) { return (T)c2m::real<F>::rint(x); } C2M_FN T NAME##_rd(F x) { return (T)c2m::real<F>::floor(x); } \
    C2M_FN T NAME##_ru(F x) { return (T)c2m::real<F>::ceil(x); } C2M_FN T NAME##_rz(F x) { return (T)x; }
C2M_TO_INT(__float2int, int, float) C2M_TO_INT(__float2uint, unsigned, float) C2M_TO_INT(__float2ll, c2m_i64, float) C2M_TO_INT(__float2ull, c2m_u64, float)
namespace c2m {
/* up: 0 cut off, 1 away from zero, 2 to nearest even */
C2M_FN float narrow(c2m_u64 m, bool negative, int up) {
    int n = 0;
    while (m >> n >> 24) ++n;
    unsigned q = (unsigned)(m >> n);
    const c2m_u64 rest = m & (((c2m_u64)1 << n) - 1), mid = n ? (c2m_u64)1 << (n - 1) : 0;
    if (up == 1 ? rest != 0 : up == 2 && n && (rest > mid || (rest == mid && (q & 1)))) ++q;
    const float v = n ? of_bits(((unsigned)(n + 150) << 23) + (q - (1u << 23))) : (float)q;
    return negative ? -v : v;
}
}
#define C2M_TO_FLOAT(NAME, T, NEG)                                                                                                          \
    C2M_FN float NAME##_rn(T x) { return c2m::narrow(NEG ? (c2m_u64)0 - (c2m_u64)x : (c2m_u64)x, NEG, 2); }                                   \
    C2M_FN float NAME##_rz(T x) { return c2m::narrow(NEG ? (c2m_u64)0 - (c2m_u64)x : (c2m_u64)x, NEG, 0); }                                   \
    C2M_FN float NAME##_rd(T x) { return c2m::narrow(NEG ? (c2m_u64)0 - (c2m_u64)x : (c2m_u64)x, NEG, NEG ? 1 : 0); }                         \
    C2M_FN float NAME##_ru(T x) { return c2m::narrow(NEG ? (c2m_u64)0 - (c2m_u64)x : (c2m_u64)x, NEG, NEG ? 0 : 1); }
C2M_TO_FLOAT(__int2float, int, x < 0) C2M_TO_FLOAT(__ll2float, c2m_i64, x < 0) C2M_TO_FLOAT(__uint2float, unsigned, false) C2M_TO_FLOAT(__ull2float, c2m_u64, false)
#undef C2M_TO_FLOAT

/* ------------------------------------------------------------------ directed rounding
 * Neither Metal nor plain C++ can change the rounding mode, so: round to nearest, find out on which side of the exact
 * result that is, and step to the neighbour if it is the wrong one. */
namespace c2m {
enum rounding { rn, rd, ru, rz };
/* side: the sign of exact - r */
template <class T> C2M_FN T settle(T r, T side, rounding how) {
    const T none = T(0.0f);
    if (side < none && (how == rd || (how == rz && r > none))) return real<T>::step(r, false);
    if (side > none && (how == ru || (how == rz && r < none))) return real<T>::step(r, true);
    return r;
}
template <class T> C2M_FN T overflowed(T r, rounding how) { return settle(r, r > T(0.0f) ? T(-1.0f) : T(1.0f), how); }
template <class T> C2M_FN T sum_error(T a, T b, T s) { const T bb = s - a; return (a - (s - bb)) + (b - bb); }
template <class T> C2M_FN T r_add(T a, T b, rounding how) {
    const T s = a + b;
    if (real<T>::inf(s) && real<T>::finite(a) && real<T>::finite(b)) return overflowed(s, how);
    return real<T>::finite(s) ? settle(s, sum_error(a, b, s), how) : s;
}
template <class T> C2M_FN T r_mul(T a, T b, rounding how) {
    const T p = a * b, k = T(1125899906842624.0f);
    if (real<T>::inf(p) && real<T>::finite(a) && real<T>::finite(b)) return overflowed(p, how);
    if (!real<T>::finite(p)) return p;
    return settle(p, real<T>::tiny(p) ? real<T>::fma(a * k, b * k, -(p * k * k)) : real<T>::fma(a, b, -p), how);
}
template <class T> C2M_FN T r_div(T a, T b, rounding how) {
    const T q = a / b, k = T(1125899906842624.0f), none = T(0.0f);
    if (real<T>::inf(q) && real<T>::finite(a) && (b < none || b > none)) return overflowed(q, how);
    if (!real<T>::finite(q) || !real<T>::finite(b)) return q;
    const T rest = real<T>::tiny(a) ? real<T>::fma(-(q * k), b, a * k) : real<T>::fma(-q, b, a);
    return settle(q, b < none ? -rest : rest, how);
}
template <class T> C2M_FN T r_sqrt(T x, rounding how) {
    const T s = real<T>::sqrt(x), k = T(1125899906842624.0f);
    if (!real<T>::finite(s)) return s;
    return settle(s, real<T>::tiny(x) ? real<T>::fma(-(s * k), s * k, x * k * k) : real<T>::fma(-s, s, x), how);
}
/* the exact error of fma, after Boldo and Muller */
template <class T> C2M_FN T r_fma(T a, T b, T c, rounding how) {
    const T r = real<T>::fma(a, b, c), p = a * b;
    if (real<T>::inf(r) && real<T>::finite(a) && real<T>::finite(b) && real<T>::finite(c)) return overflowed(r, how);
    if (!real<T>::finite(r) || !real<T>::finite(p)) return r;
    const T pe = real<T>::fma(a, b, -p), s = c + pe, se = sum_error(c, pe, s), t = p + s, te = sum_error(p, s, t), g = (t - r) + te, side = g + se;
    return settle(r, side, how);
}
}
#define C2M_ROUNDED(T, ADD, SUB, MUL, DIV, SQRT, RCP, FMA, HOW)                                                                                    \
    C2M_FN T ADD##_##HOW(T x, T y) { return c2m::r_add(x, y, c2m::HOW); } C2M_FN T SUB##_##HOW(T x, T y) { return c2m::r_add(x, -y, c2m::HOW); }     \
    C2M_FN T MUL##_##HOW(T x, T y) { return c2m::r_mul(x, y, c2m::HOW); } C2M_FN T DIV##_##HOW(T x, T y) { return c2m::r_div(x, y, c2m::HOW); }      \
    C2M_FN T SQRT##_##HOW(T x) { return c2m::r_sqrt(x, c2m::HOW); } C2M_FN T RCP##_##HOW(T x) { return c2m::r_div(T(1.0f), x, c2m::HOW); }           \
    C2M_FN T FMA##_##HOW(T x, T y, T z) { return c2m::r_fma(x, y, z, c2m::HOW); }
C2M_ROUNDED(float, __fadd, __fsub, __fmul, __fdiv, __fsqrt, __frcp, __fmaf, rd) C2M_ROUNDED(float, __fadd, __fsub, __fmul, __fdiv, __fsqrt, __frcp, __fmaf, ru) C2M_ROUNDED(float, __fadd, __fsub, __fmul, __fdiv, __fsqrt, __frcp, __fmaf, rz)
C2M_FN float __fadd_rn(float x, float y) { return x + y; }
C2M_FN float __fsub_rn(float x, float y) { return x - y; }
C2M_FN float __fmul_rn(float x, float y) { return x * y; }
C2M_FN float __fdiv_rn(float x, float y) { return x / y; }
C2M_FN float __fsqrt_rn(float x) { return c2m::real<float>::sqrt(x); }
C2M_FN float __frcp_rn(float x) { return 1.0f / x; }
C2M_FN float __fmaf_rn(float x, float y, float z) { return c2m::real<float>::fma(x, y, z); }
C2M_FN float __fmaf_ieee_rn(float x, float y, float z) { return c2m::real<float>::fma(x, y, z); }
#endif

/* ------------------------------------------------------------------ the double half */
#if !defined(C2M_INTRINSICS_DOUBLE) && (!defined(__METAL_VERSION__) || defined(C2M_HAS_F64))
#define C2M_INTRINSICS_DOUBLE
#ifdef __METAL_VERSION__
typedef f64 c2m_f64;
namespace c2m {
inline ulong bits_of(f64 x) { return x.bits; }
inline f64 of_bits(ulong x) { return f64::raw(x); }
template <> struct real<f64> {
    static f64 fma(f64 a, f64 b, f64 c) { return ::fma(a, b, c); } static f64 sqrt(f64 a) { return ::sqrt(a); }
    static f64 floor(f64 a) { return ::floor(a); } static f64 ceil(f64 a) { return ::ceil(a); } static f64 rint(f64 a) { return ::rint(a); }
#else
typedef double c2m_f64;
namespace c2m {
C2M_FN c2m_u64 bits_of(double x) { union { double f; c2m_u64 u; } v; v.f = x; return v.u; }
C2M_FN double of_bits(c2m_u64 x) { union { double f; c2m_u64 u; } v; v.u = x; return v.f; }
template <> struct real<double> {
    static C2M_FN double fma(double a, double b, double c) { return __builtin_fma(a, b, c); } static C2M_FN double sqrt(double a) { return __builtin_sqrt(a); }
    static C2M_FN double floor(double a) { return __builtin_floor(a); } static C2M_FN double ceil(double a) { return __builtin_ceil(a); } static C2M_FN double rint(double a) { return __builtin_rint(a); }
#endif
    static C2M_FN c2m_f64 step(c2m_f64 x, bool up) { const c2m_u64 b = bits_of(x); return !(b << 1) ? of_bits(up ? (c2m_u64)1 : (c2m_u64)1 << 63 | 1) : of_bits(up == !(b >> 63) ? b + 1 : b - 1); }
    static C2M_FN bool finite(c2m_f64 x) { return (bits_of(x) >> 52 & 2047) != 2047; }
    static C2M_FN bool inf(c2m_f64 x) { return bits_of(x) << 1 == (c2m_u64)2047 << 53; }
    static C2M_FN bool tiny(c2m_f64 x) { return (bits_of(x) >> 52 & 2047) < 110; }
};
}
C2M_ROUNDED(c2m_f64, __dadd, __dsub, __dmul, __ddiv, __dsqrt, __drcp, __fma, rd) C2M_ROUNDED(c2m_f64, __dadd, __dsub, __dmul, __ddiv, __dsqrt, __drcp, __fma, ru) C2M_ROUNDED(c2m_f64, __dadd, __dsub, __dmul, __ddiv, __dsqrt, __drcp, __fma, rz)
C2M_FN c2m_f64 __dadd_rn(c2m_f64 x, c2m_f64 y) { return x + y; }
C2M_FN c2m_f64 __dsub_rn(c2m_f64 x, c2m_f64 y) { return x - y; }
C2M_FN c2m_f64 __dmul_rn(c2m_f64 x, c2m_f64 y) { return x * y; }
C2M_FN c2m_f64 __ddiv_rn(c2m_f64 x, c2m_f64 y) { return x / y; }
C2M_FN c2m_f64 __dsqrt_rn(c2m_f64 x) { return c2m::real<c2m_f64>::sqrt(x); }
C2M_FN c2m_f64 __drcp_rn(c2m_f64 x) { return c2m_f64(1.0f) / x; }
C2M_FN c2m_f64 __fma_rn(c2m_f64 x, c2m_f64 y, c2m_f64 z) { return c2m::real<c2m_f64>::fma(x, y, z); }
C2M_TO_INT(__double2int, int, c2m_f64) C2M_TO_INT(__double2uint, unsigned, c2m_f64) C2M_TO_INT(__double2ll, c2m_i64, c2m_f64) C2M_TO_INT(__double2ull, c2m_u64, c2m_f64)
C2M_FN float __double2float_rn(c2m_f64 x) { return (float)x; }
#define C2M_NARROW(HOW) C2M_FN float __double2float_##HOW(c2m_f64 x) { const float r = (float)x; const c2m_f64 d = x - c2m_f64(r), none = c2m_f64(0.0f); return c2m::settle(r, d < none ? -1.0f : d > none ? 1.0f : 0.0f, c2m::HOW); }
C2M_NARROW(rd) C2M_NARROW(ru) C2M_NARROW(rz)
#undef C2M_NARROW
C2M_FN c2m_f64 __int2double_rn(int x) { return c2m_f64(x); }
C2M_FN c2m_f64 __uint2double_rn(unsigned x) { return c2m_f64(x); }
namespace c2m {
C2M_FN c2m_f64 narrow_double(c2m_u64 m, bool negative, int up) {
    int n = 0;
    while (m >> n >> 53) ++n;
    c2m_u64 q = m >> n;
    const c2m_u64 rest = m & (((c2m_u64)1 << n) - 1), mid = n ? (c2m_u64)1 << (n - 1) : 0;
    if (up == 1 ? rest != 0 : up == 2 && n && (rest > mid || (rest == mid && (q & 1)))) ++q;
    const c2m_f64 v = n ? of_bits(((c2m_u64)(n + 1075) << 52) + (q - ((c2m_u64)1 << 52))) : c2m_f64(q);
    return negative ? -v : v;
}
}
#define C2M_TO_DOUBLE(NAME, T, NEG)                                                                                                                  \
    C2M_FN c2m_f64 NAME##_rn(T x) { return c2m::narrow_double(NEG ? (c2m_u64)0 - (c2m_u64)x : (c2m_u64)x, NEG, 2); }                                   \
    C2M_FN c2m_f64 NAME##_rz(T x) { return c2m::narrow_double(NEG ? (c2m_u64)0 - (c2m_u64)x : (c2m_u64)x, NEG, 0); }                                   \
    C2M_FN c2m_f64 NAME##_rd(T x) { return c2m::narrow_double(NEG ? (c2m_u64)0 - (c2m_u64)x : (c2m_u64)x, NEG, NEG ? 1 : 0); }                         \
    C2M_FN c2m_f64 NAME##_ru(T x) { return c2m::narrow_double(NEG ? (c2m_u64)0 - (c2m_u64)x : (c2m_u64)x, NEG, NEG ? 0 : 1); }
C2M_TO_DOUBLE(__ll2double, c2m_i64, x < 0) C2M_TO_DOUBLE(__ull2double, c2m_u64, false)
#undef C2M_TO_DOUBLE
#endif
