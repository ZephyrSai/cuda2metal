/* IEEE double precision for Apple GPUs, which have none. Part of cuda2metal (MIT License).
 *
 * f64 has the same 8 bytes as a CPU double, so buffers need no conversion. + - * / sqrt fma, comparisons and
 * conversions are correctly rounded (nearest even, with subnormals, infinities and NaN) and match the CPU bit for bit.
 * exp, log, sin, cos... are accurate to a few units in the last place; pow loses more when the result is very large
 * or very small. Everything is done with 64-bit integers. Measured on an M4 Pro against float:
 * add 60x, multiply 54x, divide 11x, square root 36x the time. */
#pragma once
#include <metal_stdlib>
using namespace metal;

struct f64;
namespace c2m {
constant ulong kSign = 0x8000000000000000ul, kInf = 0x7ff0000000000000ul, kNaN = 0x7ff8000000000000ul, kFrac = 0x000ffffffffffffful;

inline int top(ulong x) { const uint h = uint(x >> 32); return h ? clz(h) : 32 + clz(uint(x)); }              /* leading zeros */
inline ulong shr(ulong m, int n) { return n <= 0 ? m : n > 63 ? ulong(m != 0) : m >> n | ulong((m << (64 - n)) != 0); } /* keeps a sticky bit */
/* m has its leading one at bit 62 and biased exponent e: round to 53 bits and pack */
inline ulong pack(ulong s, int e, ulong m) {
    if (e >= 0x7ff) return s | kInf;
    if (e <= 0) { m = shr(m, 1 - e); e = 1; m = (m + 0x200 - ulong((m & 0x7ff) == 0x200)) >> 10; return s | m; }
    m = (m + 0x200 - ulong((m & 0x7ff) == 0x200)) >> 10;
    return s | ((ulong(e - 1) << 52) + m);
}
/* mantissa with the hidden bit at 52, exponent adjusted for subnormals */
inline ulong open(ulong a, thread int& e) {
    ulong m = a & kFrac;
    e = int(a >> 52) & 0x7ff;
    if (e) return m | 1ul << 52;
    const int z = top(m) - 11;
    e = 1 - z;
    return m << z;
}
inline bool nan(ulong a) { return (a & ~kSign) > kInf; }

inline ulong add(ulong a, ulong b) {
    ulong ma = a & ~kSign, mb = b & ~kSign;
    if (ma < mb) { const ulong t = a; a = b; b = t; const ulong u = ma; ma = mb; mb = u; }
    if (ma >= kInf) return ma > kInf || (mb == kInf && ((a ^ b) & kSign)) ? kNaN : a;
    if (!mb) return ma ? a : a & b;
    const ulong s = a & kSign;
    int ea = int(ma >> 52), eb = int(mb >> 52);
    ma = (ma & kFrac) | (ea ? 1ul << 52 : 0); ea += !ea;
    mb = (mb & kFrac) | (eb ? 1ul << 52 : 0); eb += !eb;
    ma <<= 10;
    mb = shr(mb << 10, ea - eb);
    if ((a ^ b) & kSign) {
        ma -= mb;
        if (!ma) return 0;
        const int z = top(ma) - 1;
        return pack(s, ea - z, ma << z);
    }
    ma += mb;
    if (ma >> 63) { ma = ma >> 1 | (ma & 1); ++ea; }
    else if (!(ma >> 62)) { const int z = top(ma) - 1; ma <<= z; ea -= z; }
    return pack(s, ea, ma);
}
inline ulong mul(ulong a, ulong b) {
    const ulong s = (a ^ b) & kSign, xa = a & ~kSign, xb = b & ~kSign;
    if (xa >= kInf || xb >= kInf) return xa > kInf || xb > kInf || !xa || !xb ? kNaN : s | kInf;
    if (!xa || !xb) return s;
    int ea, eb;
    const ulong ma = open(xa, ea) << 11, mb = open(xb, eb) << 11;
    ulong hi = mulhi(ma, mb);
    const ulong lo = ma * mb;
    int e = ea + eb - 1023;
    if (hi >> 63) { hi = hi >> 1 | (hi & 1) | ulong(lo != 0); ++e; }
    else hi |= ulong(lo != 0);
    return pack(s, e, hi);
}
inline ulong div(ulong a, ulong b) {
    const ulong s = (a ^ b) & kSign, xa = a & ~kSign, xb = b & ~kSign;
    if (xa > kInf || xb > kInf || (xa == kInf && xb == kInf) || (!xa && !xb)) return kNaN;
    if (xa == kInf || !xb) return s | kInf;
    if (xb == kInf || !xa) return s;
    int ea, eb;
    const ulong ma = open(xa, ea), mb = open(xb, eb), B = mb << 11;
    /* reciprocal of the divisor: 23 bits from the float unit, then two Newton steps in fixed point */
    ulong x = ulong(1.0f / (float(uint(B >> 32)) * 0x1p-31f) * 0x1p31f) << 32;
    x = mulhi(x, (1ul << 63) - mulhi(B, x)) << 2;
    x = mulhi(x, (1ul << 63) - mulhi(B, x)) << 2;
    ulong q = mulhi(ma << 11, x) >> 7;
    long r = long((ma << 55) - q * mb);                /* exact remainder; the true value is a few units at most */
    while (r < 0) { --q; r += long(mb); }
    while (r >= long(mb)) { ++q; r -= long(mb); }
    const int z = top(q) - 1;
    return pack(s, ea - eb + 1023 + 7 - z, q << z | ulong(r != 0));
}
inline ulong root(ulong a) {
    if (!(a & ~kSign)) return a;
    if (nan(a) || a & kSign) return kNaN;
    if (a == kInf) return a;
    int e;
    ulong m = open(a, e) << 10;                        /* value = m * 2^-62 * 2^(e-1023) */
    int k = e - 1023;
    if (k & 1) { m <<= 1; --k; }                       /* m in [1, 4), as Q2.62 */
    ulong y = ulong(rsqrt(float(uint(m >> 32)) * 0x1p-30f) * 0x1p31f) << 32;      /* 1/sqrt(m) in (0.5, 1], Q1.63 */
    y = min(y, ~0ul >> 1 | 1ul << 63);
    for (int i = 0; i < 2; ++i) {
        const ulong p = mulhi(mulhi(y, y) << 1, m);    /* m*y*y, Q3.61 */
        y = mulhi(y, (3ul << 61) - p) << 2;            /* y*(3 - m*y*y)/2 */
    }
    ulong r = mulhi(m, y) >> 7;                        /* sqrt(m), Q.54 */
    /* r*r against m*2^46 modulo 2^64: the difference is small, so the low word decides */
    long d = long((m << 46) - r * r);
    while (d < 0) { --r; d += long(2 * r + 1); }
    while (d > long(2 * r)) { d -= long(2 * r + 1); ++r; }
    return pack(0, k / 2 + 1023, r << 8 | ulong(d != 0));
}
/* a*b + c with one rounding */
inline ulong fused(ulong a, ulong b, ulong c) {
    const ulong xa = a & ~kSign, xb = b & ~kSign, xc = c & ~kSign;
    if (xa < kInf && xb < kInf && xc >= kInf) return xc > kInf ? kNaN : c;         /* even if a*b alone would overflow */
    if (xa >= kInf || xb >= kInf || !xa || !xb) return add(mul(a, b), c);
    if (!xc) return mul(a, b) & ~kSign ? mul(a, b) : add(mul(a, b), c);
    ulong sp = (a ^ b) & kSign, sc = c & kSign;
    int ea, eb, ec;
    const ulong ma = open(xa, ea) << 11, mb = open(xb, eb) << 10;
    ulong ph = mulhi(ma, mb), pl = ma * mb;            /* leading one at bit 126 or 125 of the pair */
    int ep = ea + eb - 1023 + 1;
    if (!(ph >> 62)) { ph = ph << 1 | pl >> 63; pl <<= 1; --ep; }
    ulong ch = open(xc, ec) << 10, cl = 0;
    if (ec > ep || (ec == ep && ch > ph)) {            /* keep the larger one in ph:pl */
        ulong t = ph; ph = ch; ch = t; t = pl; pl = cl; cl = t;
        const int i = ep; ep = ec; ec = i;
        t = sp; sp = sc; sc = t;
    }
    const int n = ep - ec;
    if (n >= 128) { ch = 0; cl = 1; }
    else if (n >= 64) { cl = shr(ch, n - 64) | ulong(cl != 0); ch = 0; }
    else if (n > 0) { cl = cl >> n | ch << (64 - n) | ulong((cl << (64 - n)) != 0); ch >>= n; }
    if (sp == sc) {
        pl += cl;
        ph += ch + ulong(pl < cl);
        if (ph >> 63) { pl = pl >> 1 | ph << 63 | (pl & 1); ph >>= 1; ++ep; }
    } else {
        const ulong t = pl;
        pl -= cl;
        ph -= ch + ulong(t < cl);
        if (!ph && !pl) return 0;
        int z = ph ? top(ph) - 1 : 63 + top(pl);
        ep -= z;
        if (z < 0) { pl = pl >> 1 | ph << 63; ph >>= 1; }
        else if (z >= 64) { ph = pl << (z - 64); pl = 0; }
        else if (z > 0) { ph = ph << z | pl >> (64 - z); pl <<= z; }
    }
    return pack(sp, ep, ph | ulong(pl != 0));
}
inline bool less(ulong a, ulong b) {
    if (nan(a) || nan(b) || !((a | b) & ~kSign)) return false;
    if ((a ^ b) & kSign) return a >> 63;
    return a >> 63 ? b < a : a < b;
}
inline bool equal(ulong a, ulong b) { return !nan(a) && !nan(b) && (a == b || !((a | b) & ~kSign)); }

constexpr ulong widen(ulong m, ulong s) {              /* integer to double */
    if (!m) return 0;
    int z = 0;
    while (!(m << z >> 63)) ++z;
    m <<= z;
    const ulong low = m & 0x7ff;
    ulong r = m >> 11;
    if (low > 0x400 || (low == 0x400 && (r & 1))) ++r;
    return s | ((ulong(1023 + 63 - z - 1) << 52) + r);
}
inline ulong widen_fast(ulong m, ulong s) {
    if (!m) return 0;
    const int z = top(m);
    m <<= z;
    return pack(s, 1023 + 63 - z, m >> 1 | (m & 1));
}
inline ulong from_float(float x) {
    const uint u = as_type<uint>(x);
    const ulong s = ulong(u >> 31) << 63;
    uint e = u >> 23 & 0xff, f = u & 0x7fffff;
    if (e == 0xff) return f ? kNaN : s | kInf;
    if (!e) { if (!f) return s; const uint z = clz(f) - 8; f = f << z & 0x7fffff; return s | ulong(1023 - 126 - z) << 52 | ulong(f) << 29; }
    return s | ulong(e + 1023 - 127) << 52 | ulong(f) << 29;
}
inline float to_float(ulong a) {
    const uint s = uint(a >> 32) & 0x80000000u;
    const ulong x = a & ~kSign;
    if (x > kInf) return NAN;
    int e = int(x >> 52) - 1023 + 127;
    if (e >= 0xff) return as_type<float>(s | 0x7f800000u);
    if (e < -24) return as_type<float>(s);
    ulong m = (x & kFrac) | 1ul << 52;
    int n = 29;
    if (e <= 0) { n += 1 - e; e = 0; } else { m &= kFrac; }
    const ulong low = m & ((1ul << n) - 1), mid = 1ul << (n - 1);
    uint r = uint(m >> n) + (uint(e) << 23);
    if (low > mid || (low == mid && (r & 1))) ++r;
    return as_type<float>(s | r);
}
inline ulong to_int(ulong a, ulong most) {             /* magnitude, rounded toward zero */
    const ulong x = a & ~kSign;
    if (x > kInf) return 0;
    const int e = int(x >> 52) - 1023;
    if (e < 0) return 0;
    if (e > 63) return most;
    const ulong m = (x & kFrac) | 1ul << 52;
    return min(e >= 52 ? m << (e - 52) : m >> (52 - e), most);
}
inline int s32(ulong a) { return a >> 63 ? int(-long(to_int(a, 0x80000000ul))) : int(to_int(a, 0x7ffffffful)); }
inline long s64(ulong a) { return a >> 63 ? long(0ul - to_int(a, 0x8000000000000000ul)) : long(to_int(a, 0x7ffffffffffffffful)); }
inline ulong u64(ulong a) { return a >> 63 ? 0 : to_int(a, ~0ul); }
inline uint u32(ulong a) { return a >> 63 ? 0 : uint(to_int(a, 0xfffffffful)); }
struct raw_t {};
}

struct f64 {
    ulong bits;
    f64() thread = default;
    f64() threadgroup = default;
    constexpr f64(ulong b, c2m::raw_t) : bits(b) {}
    f64(float x) : bits(c2m::from_float(x)) {}
    f64(half x) : bits(c2m::from_float(float(x))) {}
    constexpr f64(int x) : bits(c2m::widen(x < 0 ? 0ul - ulong(long(x)) : ulong(x), x < 0 ? 0x8000000000000000ul : 0)) {}
    constexpr f64(uint x) : bits(c2m::widen(x, 0)) {}
    constexpr f64(bool x) : bits(x ? 0x3ff0000000000000ul : 0) {}
    f64(long x) : bits(c2m::widen_fast(x < 0 ? 0ul - ulong(x) : ulong(x), x < 0 ? c2m::kSign : 0)) {}
    f64(ulong x) : bits(c2m::widen_fast(x, 0)) {}
    f64(short x) : f64(int(x)) {}
    f64(ushort x) : f64(uint(x)) {}
    f64(char x) : f64(int(x)) {}
    f64(uchar x) : f64(uint(x)) {}
    static constexpr f64 raw(ulong b) { return f64(b, c2m::raw_t()); }
#define C2M_CONVERT(AS)                                              \
    operator float() const AS { return c2m::to_float(bits); }         \
    operator half() const AS { return half(c2m::to_float(bits)); }    \
    operator int() const AS { return c2m::s32(bits); }                \
    operator uint() const AS { return c2m::u32(bits); }               \
    operator long() const AS { return c2m::s64(bits); }               \
    operator ulong() const AS { return c2m::u64(bits); }              \
    operator short() const AS { return short(c2m::s32(bits)); }       \
    operator ushort() const AS { return ushort(c2m::s32(bits)); }     \
    operator char() const AS { return char(c2m::s32(bits)); }         \
    operator uchar() const AS { return uchar(c2m::s32(bits)); }       \
    operator bool() const AS { return (bits & 0x7ffffffffffffffful) != 0; }
    C2M_CONVERT(thread) C2M_CONVERT(device) C2M_CONVERT(threadgroup) C2M_CONVERT(constant)
#undef C2M_CONVERT
};
#undef DBL_MAX
#undef DBL_MIN
#undef DBL_EPSILON
#define DBL_MAX f64::raw(0x7feffffffffffffful)
#define DBL_MIN f64::raw(0x0010000000000000ul)
#define DBL_EPSILON f64::raw(0x3cb0000000000000ul)
/* a constant with all its digits: the first argument is for the reader */
#define F64(decimal, b) f64::raw(b)

inline f64 operator+(f64 a, f64 b) { return f64::raw(c2m::add(a.bits, b.bits)); }
inline f64 operator-(f64 a, f64 b) { return f64::raw(c2m::add(a.bits, c2m::nan(b.bits) ? b.bits : b.bits ^ c2m::kSign)); }
inline f64 operator*(f64 a, f64 b) { return f64::raw(c2m::mul(a.bits, b.bits)); }
inline f64 operator/(f64 a, f64 b) { return f64::raw(c2m::div(a.bits, b.bits)); }
inline f64 operator-(f64 a) { return f64::raw(a.bits ^ c2m::kSign); }
inline f64 operator+(f64 a) { return a; }
inline bool operator!(f64 a) { return (a.bits & ~c2m::kSign) == 0; }
inline bool operator<(f64 a, f64 b) { return c2m::less(a.bits, b.bits); }
inline bool operator>(f64 a, f64 b) { return c2m::less(b.bits, a.bits); }
inline bool operator==(f64 a, f64 b) { return c2m::equal(a.bits, b.bits); }
inline bool operator!=(f64 a, f64 b) { return !c2m::equal(a.bits, b.bits); }
inline bool operator<=(f64 a, f64 b) { return c2m::less(a.bits, b.bits) || c2m::equal(a.bits, b.bits); }
inline bool operator>=(f64 a, f64 b) { return c2m::less(b.bits, a.bits) || c2m::equal(a.bits, b.bits); }
/* mixed operands convert to double, as in C */
#define C2M_MIXED(OP, R)                                                                                                        \
    template <class T, class = enable_if_t<is_arithmetic<T>::value>> inline R operator OP(f64 a, T b) { return a OP f64(b); }    \
    template <class T, class = enable_if_t<is_arithmetic<T>::value>> inline R operator OP(T a, f64 b) { return f64(a) OP b; }
C2M_MIXED(+, f64) C2M_MIXED(-, f64) C2M_MIXED(*, f64) C2M_MIXED(/, f64)
C2M_MIXED(<, bool) C2M_MIXED(>, bool) C2M_MIXED(<=, bool) C2M_MIXED(>=, bool) C2M_MIXED(==, bool) C2M_MIXED(!=, bool)
#undef C2M_MIXED
#define C2M_ASSIGN(AS, OP)                                                                                                       \
    inline AS f64& operator OP##=(AS f64& a, f64 b) { a = f64(a) OP b; return a; }                                                \
    template <class T, class = enable_if_t<is_arithmetic<T>::value>> inline AS f64& operator OP##=(AS f64& a, T b) { a = f64(a) OP f64(b); return a; } \
    inline AS float& operator OP##=(AS float& a, f64 b) { a = float(f64(a) OP b); return a; }                                     \
    inline AS int& operator OP##=(AS int& a, f64 b) { a = int(f64(a) OP b); return a; }
#define C2M_ASSIGNS(AS)                                                                                                          \
    C2M_ASSIGN(AS, +) C2M_ASSIGN(AS, -) C2M_ASSIGN(AS, *) C2M_ASSIGN(AS, /)                                                       \
    inline AS f64& operator++(AS f64& a) { a = f64(a) + f64(1); return a; }                                                       \
    inline f64 operator++(AS f64& a, int) { const f64 o = a; a = o + f64(1); return o; }                                          \
    inline AS f64& operator--(AS f64& a) { a = f64(a) - f64(1); return a; }                                                       \
    inline f64 operator--(AS f64& a, int) { const f64 o = a; a = o - f64(1); return o; }
C2M_ASSIGNS(thread) C2M_ASSIGNS(device) C2M_ASSIGNS(threadgroup)
#undef C2M_ASSIGN
#undef C2M_ASSIGNS

/* ------------------------------------------------------------------ functions */
inline f64 sqrt(f64 x) { return f64::raw(c2m::root(x.bits)); }
inline f64 fma(f64 a, f64 b, f64 c) { return f64::raw(c2m::fused(a.bits, b.bits, c.bits)); }
inline f64 fabs(f64 x) { return f64::raw(x.bits & ~c2m::kSign); }
inline f64 abs(f64 x) { return fabs(x); }
inline bool isnan(f64 x) { return c2m::nan(x.bits); }
inline bool isinf(f64 x) { return (x.bits & ~c2m::kSign) == c2m::kInf; }
inline bool isfinite(f64 x) { return (x.bits & ~c2m::kSign) < c2m::kInf; }
inline bool signbit(f64 x) { return x.bits >> 63; }
inline f64 copysign(f64 x, f64 y) { return f64::raw((x.bits & ~c2m::kSign) | (y.bits & c2m::kSign)); }
inline f64 fmin(f64 a, f64 b) { return isnan(a) ? b : isnan(b) ? a : a < b ? a : b; }
inline f64 fmax(f64 a, f64 b) { return isnan(a) ? b : isnan(b) ? a : a > b ? a : b; }
inline f64 min(f64 a, f64 b) { return fmin(a, b); }
inline f64 max(f64 a, f64 b) { return fmax(a, b); }
#define C2M_TWO(N)                                                                                                               \
    template <class T, class = enable_if_t<is_arithmetic<T>::value>> inline f64 N(f64 a, T b) { return N(a, f64(b)); }           \
    template <class T, class = enable_if_t<is_arithmetic<T>::value>> inline f64 N(T a, f64 b) { return N(f64(a), b); }
C2M_TWO(fmin) C2M_TWO(fmax) C2M_TWO(min) C2M_TWO(max) C2M_TWO(copysign)
inline f64 trunc(f64 x) {
    const int e = int(x.bits >> 52 & 0x7ff) - 1023;
    if (e < 0) return f64::raw(x.bits & c2m::kSign);
    return e >= 52 ? x : f64::raw(x.bits & ~(c2m::kFrac >> e));
}
inline f64 floor(f64 x) { const f64 t = trunc(x); return t == x || !signbit(x) ? t : t - f64(1); }
inline f64 ceil(f64 x) { const f64 t = trunc(x); return t == x || signbit(x) ? t : t + f64(1); }
inline f64 rint(f64 x) {
    if (int(x.bits >> 52 & 0x7ff) >= 1023 + 52) return x;
    const f64 big = copysign(f64::raw(0x4330000000000000ul), x);
    return copysign((x + big) - big, x);
}
inline f64 nearbyint(f64 x) { return rint(x); }
inline f64 round(f64 x) { const f64 t = trunc(x), d = fabs(x - t); return d < f64::raw(0x3fe0000000000000ul) ? t : t + copysign(f64(1), x); }
inline long lrint(f64 x) { return long(rint(x)); }
inline long lround(f64 x) { return long(round(x)); }
inline f64 ldexp(f64 x, int n) {
    const ulong m = x.bits & ~c2m::kSign;
    if (!m || m >= c2m::kInf) return x;
    int e;
    const ulong f = c2m::open(m, e);
    return f64::raw(c2m::pack(x.bits & c2m::kSign, clamp(e + n, -2000, 4000), f << 10));
}
inline f64 scalbn(f64 x, int n) { return ldexp(x, n); }
inline f64 frexp(f64 x, thread int* n) {
    const ulong m = x.bits & ~c2m::kSign;
    if (!m || m >= c2m::kInf) { *n = 0; return x; }
    int e;
    const ulong f = c2m::open(m, e);
    *n = e - 1022;
    return f64::raw((x.bits & c2m::kSign) | 1022ul << 52 | (f & c2m::kFrac));
}
inline f64 fmod(f64 x, f64 y) {
    const ulong a = x.bits & ~c2m::kSign, b = y.bits & ~c2m::kSign;
    if (!b || a >= c2m::kInf || b > c2m::kInf) return f64::raw(c2m::kNaN);
    if (a < b) return x;
    int ea, eb;
    ulong ma = c2m::open(a, ea);
    const ulong mb = c2m::open(b, eb);
    for (int i = ea - eb; i > 0; --i) { if (ma >= mb) ma -= mb; ma <<= 1; }
    if (ma >= mb) ma -= mb;
    if (!ma) return f64::raw(x.bits & c2m::kSign);
    const int z = c2m::top(ma) - 1;
    return f64::raw(c2m::pack(x.bits & c2m::kSign, eb + 10 - z, ma << z));
}
C2M_TWO(fmod)

namespace c2m {
#define K(b) f64::raw(b)
constant ulong kExp[] = {0x3de6124613a86d09ul, 0x3e21eed8eff8d898ul, 0x3e5ae64567f544e4ul, 0x3e927e4fb7789f5cul, 0x3ec71de3a556c734ul, 0x3efa01a01a01a01aul, 0x3f2a01a01a01a01aul,
                         0x3f56c16c16c16c17ul, 0x3f81111111111111ul, 0x3fa5555555555555ul, 0x3fc5555555555555ul, 0x3fe0000000000000ul, 0x3ff0000000000000ul, 0x3ff0000000000000ul}; /* 1/13! ... 1 */
constant ulong kSin[] = {0x3ce952c77030ad4aul, 0xbd6ae7f3e733b81ful, 0x3de6124613a86d09ul, 0xbe5ae64567f544e4ul, 0x3ec71de3a556c734ul, 0xbf2a01a01a01a01aul, 0x3f81111111111111ul, 0xbfc5555555555555ul}; /* 1/17! ... -1/3! */
constant ulong kCos[] = {0x3d2ae7f3e733b81ful, 0xbda93974a8c07c9dul, 0x3e21eed8eff8d898ul, 0xbe927e4fb7789f5cul, 0x3efa01a01a01a01aul, 0xbf56c16c16c16c17ul, 0x3fa5555555555555ul, 0xbfe0000000000000ul}; /* 1/16! ... -1/2! */
inline f64 poly(constant ulong* c, int n, f64 x) { f64 r = K(c[0]); for (int i = 1; i < n; ++i) r = fma(r, x, K(c[i])); return r; }
inline f64 exp_part(f64 r, int k) { return ldexp(poly(kExp, 14, r), k); }
/* x minus a multiple of pi/2; returns which multiple, modulo 4 */
inline int quarter(f64 x, thread f64& r) {
    const f64 n = rint(x * K(0x3fe45f306dc9c883ul));
    r = fma(n, K(0xbff921fb54442d18ul), x);
    r = fma(n, K(0xbc91a62633145c07ul), r);
    r = fma(n, K(0x391f1976b7ed8fbcul), r);
    return int(long(n) & 3);
}
inline f64 sin_part(f64 r) { const f64 z = r * r; return fma(poly(kSin, 8, z) * z, r, r); }
inline f64 cos_part(f64 r) { const f64 z = r * r; return fma(poly(kCos, 8, z), z, f64(1)); }
}
inline f64 exp(f64 x) {
    if (isnan(x)) return x;
    if (x > f64::raw(0x40862e42fefa39eful)) return f64::raw(c2m::kInf);
    if (x < f64::raw(0xc0874910d52d3052ul)) return f64(0);
    const f64 k = rint(x * f64::raw(0x3ff71547652b82feul));
    f64 r = fma(k, f64::raw(0xbfe62e42fefa39eful), x);
    r = fma(k, f64::raw(0xbc7abc9e3b39803ful), r);
    return c2m::exp_part(r, int(k));
}
inline f64 exp2(f64 x) {
    if (isnan(x)) return x;
    if (x >= f64(1024)) return f64::raw(c2m::kInf);
    if (x < f64(-1080)) return f64(0);
    const f64 k = rint(x), r = (x - k) * f64::raw(0x3fe62e42fefa39eful);
    return c2m::exp_part(r, int(k));
}
namespace c2m {
/* log(x) as k*ln2 + hi + lo */
inline f64 log_parts(f64 x, thread f64& k, thread f64& lo) {
    int e;
    f64 m = frexp(x, &e);
    if (m < K(0x3fe6a09e667f3bcdul)) { m = ldexp(m, 1); --e; }
    k = f64(e);
    const f64 f = m - f64(1), d = m + f64(1), s = f / d;
    const f64 err = fma(-s, d, f) - s * (m - (d - f64(1)));        /* what the division and d rounded away */
    const f64 z = s * s;
    f64 p = K(0x3fb642c8590b2164ul);                                /* 2/23, 2/21 ... 2/3 */
    p = fma(p, z, K(0x3fb8618618618618ul)); p = fma(p, z, K(0x3fbaf286bca1af28ul));
    p = fma(p, z, K(0x3fbe1e1e1e1e1e1eul)); p = fma(p, z, K(0x3fc1111111111111ul));
    p = fma(p, z, K(0x3fc3b13b13b13b14ul)); p = fma(p, z, K(0x3fc745d1745d1746ul));
    p = fma(p, z, K(0x3fcc71c71c71c71cul)); p = fma(p, z, K(0x3fd2492492492492ul));
    p = fma(p, z, K(0x3fd999999999999aul)); p = fma(p, z, K(0x3fe5555555555555ul));
    const f64 hi = s + s;
    lo = (err / d) * f64(2) + p * z * s;
    return hi;
}
#undef K
}
inline f64 log(f64 x) {
    if (isnan(x) || x == f64(0) || signbit(x)) return x == f64(0) ? f64::raw(c2m::kInf | c2m::kSign) : f64::raw(c2m::kNaN);
    if (isinf(x)) return x;
    f64 k, lo;
    const f64 hi = c2m::log_parts(x, k, lo);
    return k * f64::raw(0x3fe62e42fefa3800ul) + (hi + (lo + k * f64::raw(0x3d2ef35793c76730ul)));
}
inline f64 log2(f64 x) { int e; f64 m = frexp(x, &e); if (!isfinite(x) || x <= f64(0)) return log(x); if (m < f64::raw(0x3fe6a09e667f3bcdul)) { m = ldexp(m, 1); --e; } return f64(e) + log(m) * f64::raw(0x3ff71547652b82feul); }
inline f64 log10(f64 x) { return log(x) * f64::raw(0x3fdbcb7b1526e50eul); }
inline f64 log1p(f64 x) { const f64 u = f64(1) + x, d = u - f64(1); return d == f64(0) || isinf(x) ? x : log(u) * (x / d); }
inline f64 expm1(f64 x) {
    if (fabs(x) > f64::raw(0x3fd0000000000000ul)) return exp(x) - f64(1);
    f64 p = f64::raw(c2m::kExp[0]);
    for (int i = 1; i < 13; ++i) p = fma(p, x, f64::raw(c2m::kExp[i]));
    return p * x;
}
inline f64 pow(f64 x, int n) {
    if (n == 0) return f64(1);
    uint k = n < 0 ? 0u - uint(n) : uint(n);
    f64 r = f64(1), b = x;
    for (; k; k >>= 1) { if (k & 1) r *= b; if (k > 1) b *= b; }
    return n < 0 ? f64(1) / r : r;
}
inline f64 pow(f64 x, f64 y) {
    if (y == f64(0) || x == f64(1)) return f64(1);
    if (isnan(x) || isnan(y)) return f64::raw(c2m::kNaN);
    const f64 t = trunc(y);
    const bool whole = t == y, odd = whole && fabs(y) < f64::raw(0x4340000000000000ul) && (long(y) & 1);
    if (whole && fabs(y) <= f64(64)) return pow(x, int(y));
    if (x == f64(0) || isinf(x)) {
        const bool big = (x == f64(0)) == signbit(y);
        f64 r = big ? f64::raw(c2m::kInf) : f64(0);
        return odd ? copysign(r, x) : r;
    }
    if (isinf(y)) { const f64 a = fabs(x); return a == f64(1) ? f64(1) : (a > f64(1)) == !signbit(y) ? f64::raw(c2m::kInf) : f64(0); }
    if (signbit(x) && !whole) return f64::raw(c2m::kNaN);
    /* y*log|x| in two parts */
    f64 k, lo;
    const f64 hi = c2m::log_parts(fabs(x), k, lo);
    const f64 a = k * f64::raw(0x3fe62e42fefa3800ul);
    const f64 s = a + hi, e = (a - s) + hi, l = e + (lo + k * f64::raw(0x3d2ef35793c76730ul));
    const f64 h = s + l, hl = (s - h) + l;
    const f64 p = y * h, q = fma(y, h, -p) + y * hl;
    const f64 r = exp(p);
    const f64 out = isfinite(r) ? r + r * q : r;
    return odd && signbit(x) ? -out : out;
}
C2M_TWO(pow)
inline f64 sin(f64 x) { if (!isfinite(x)) return f64::raw(c2m::kNaN); f64 r; const int q = c2m::quarter(x, r); const f64 v = q & 1 ? c2m::cos_part(r) : c2m::sin_part(r); return q & 2 ? -v : v; }
inline f64 cos(f64 x) { if (!isfinite(x)) return f64::raw(c2m::kNaN); f64 r; const int q = c2m::quarter(x, r); const f64 v = q & 1 ? c2m::sin_part(r) : c2m::cos_part(r); return (q + 1) & 2 ? -v : v; }
inline f64 tan(f64 x) { if (!isfinite(x)) return f64::raw(c2m::kNaN); f64 r; const int q = c2m::quarter(x, r); const f64 s = c2m::sin_part(r), c = c2m::cos_part(r); return q & 1 ? -c / s : s / c; }
#define C2M_SINCOS(AS) inline void sincos(f64 x, AS f64* s, AS f64* c) { *s = sin(x); *c = cos(x); }
C2M_SINCOS(thread) C2M_SINCOS(device)
#undef C2M_SINCOS
inline f64 atan(f64 x) {
    if (isnan(x)) return x;
    const f64 half_pi = f64::raw(0x3ff921fb54442d18ul);
    f64 a = fabs(x);
    if (isinf(x)) return copysign(half_pi, x);
    const bool flip = a > f64(1);
    if (flip) a = f64(1) / a;
    /* atan(a) = atan(c) + atan((a-c)/(1+a*c)) with c = i/8 */
    const int i = int(rint(a * f64(8)));
    const ulong at[] = {0x0000000000000000ul, 0x3fbfd5ba9aac2f6eul, 0x3fcf5b75f92c80ddul, 0x3fd6f61941e4def1ul, 0x3fddac670561bb4ful, 0x3fe1e00babdefeb4ul, 0x3fe4978fa3269ee1ul, 0x3fe700a7c5784634ul, 0x3fe921fb54442d18ul};
    const f64 c = f64(i) * f64::raw(0x3fc0000000000000ul), t = (a - c) / fma(a, c, f64(1)), z = t * t;
    f64 p = f64::raw(0xbfb1111111111111ul);          /* -1/15 */
    p = fma(p, z, f64::raw(0x3fb3b13b13b13b14ul)); p = fma(p, z, f64::raw(0xbfb745d1745d1746ul)); p = fma(p, z, f64::raw(0x3fbc71c71c71c71cul));
    p = fma(p, z, f64::raw(0xbfc2492492492492ul)); p = fma(p, z, f64::raw(0x3fc999999999999aul)); p = fma(p, z, f64::raw(0xbfd5555555555555ul));
    f64 r = f64::raw(at[i]) + fma(p * z, t, t);
    if (flip) r = half_pi - r;
    return copysign(r, x);
}
inline f64 atan2(f64 y, f64 x) {
    const f64 pi = f64::raw(0x400921fb54442d18ul);
    if (isnan(x) || isnan(y)) return f64::raw(c2m::kNaN);
    if (y == f64(0)) return signbit(x) ? copysign(pi, y) : y;
    if (x == f64(0)) return copysign(pi * f64::raw(0x3fe0000000000000ul), y);
    if (isinf(x) && isinf(y)) return copysign(pi * f64::raw(signbit(x) ? 0x3fe8000000000000ul : 0x3fd0000000000000ul), y);
    const f64 r = atan(fabs(y) / fabs(x));
    return copysign(signbit(x) ? pi - r : r, y);
}
C2M_TWO(atan2)
#undef C2M_TWO
inline f64 asin(f64 x) { return atan2(x, sqrt((f64(1) - x) * (f64(1) + x))); }
inline f64 acos(f64 x) { return f64(2) * atan2(sqrt(f64(1) - x), sqrt(f64(1) + x)); }
inline f64 sinh(f64 x) { const f64 e = expm1(fabs(x)); return copysign((e + e / (e + f64(1))) * f64::raw(0x3fe0000000000000ul), x); }
inline f64 cosh(f64 x) { const f64 e = exp(fabs(x)); return (e + f64(1) / e) * f64::raw(0x3fe0000000000000ul); }
inline f64 tanh(f64 x) { if (fabs(x) > f64(22)) return copysign(f64(1), x); const f64 e = expm1(f64(2) * fabs(x)); return copysign(e / (e + f64(2)), x); }
inline f64 cbrt(f64 x) {
    if (x == f64(0) || !isfinite(x)) return x;
    int e;
    const f64 m = frexp(fabs(x), &e);
    const int k = (e + 3000) / 3 - 1000, j = e - 3 * k;
    const f64 a = ldexp(m, j);
    f64 y = f64(precise::exp2(precise::log2(float(a)) * (1.0f / 3.0f)));
    for (int i = 0; i < 2; ++i) y = y - (y * y * y - a) / (f64(3) * y * y);
    return copysign(ldexp(y, k), x);
}
inline f64 hypot(f64 x, f64 y) {
    const f64 a = fmax(fabs(x), fabs(y)), b = fmin(fabs(x), fabs(y));
    if (isinf(x) || isinf(y)) return f64::raw(c2m::kInf);
    if (a == f64(0)) return a;
    const f64 r = b / a;
    return a * sqrt(fma(r, r, f64(1)));
}
inline f64 rsqrt(f64 x) { return f64(1) / sqrt(x); }
inline f64 exp10(f64 x) { return pow(f64(10), x); }
inline long __double_as_longlong(f64 x) { return long(x.bits); }
inline f64 __longlong_as_double(long x) { return f64::raw(ulong(x)); }
inline int __double2hiint(f64 x) { return int(x.bits >> 32); }
inline int __double2loint(f64 x) { return int(uint(x.bits)); }
inline f64 __hiloint2double(int h, int l) { return f64::raw(ulong(uint(h)) << 32 | uint(l)); }
#define C2M_HAS_F64
#include "c2m_intrinsics.h"

/* ------------------------------------------------------------------ gamma, error functions, norms... each measured against the CPU in tests/programs/more_math.cu */
namespace c2m {
constant ulong kGamma[] = {0x3e35ec1275340197ul, 0x3e35372033fab1cbul, 0xbe8b9af0d0892934ul, 0x3eb3045d6e44720dul, 0xbeb4faca92f845e7ul, 0xbef51cef9e68440bul, 0x3f20c8a78a9e1af1ul, 0xbf2c364fccf31d2aul, 0xbf5317112cdf1782ul, 0x3f7d919c527225ddul, 0xbf83b4af284842acul, 0xbfa59af103c33358ul, 0x3fc5512320b43fbful, 0xbfa5815e8fa27070ul, 0xbfe4fcf4026afa2eul, 0x3fe2788cfc6fb619ul};
constant ulong kErf[] = {0x3dd05ffd737fb32eul, 0xbe1389d4f2641625ul, 0x3e4f7b4bf3b13964ul, 0xbe85f1ecb6f0764cul, 0x3ebb9df224ca4b97ul, 0xbeef4d1e3183f7aeul, 0x3f1f9a321d5b8e1eul, 0xbf4c02db3dac435ful, 0x3f7565bcd0dbaa38ul, 0xbf9b82ce31284e00ul, 0x3fbce2f21a042b30ul, 0xbfd812746b0379e6ul, 0x3fc06eba8214db69ul};
constant ulong kErfc0[] = {0xbe38ac2d83340122ul, 0x3e573c464532aa6aul, 0xbe72e8eecadc4c66ul, 0x3e90ec5274951bd1ul, 0xbeadc1b11771a0beul, 0x3ec951c53223906aul, 0xbee4f253c3818662ul, 0x3f00d2fecc6491d6ul, 0xbf1a2d853cbb43d1ul, 0x3f33ad6a363fa201ul, 0xbf4c7fcb9bad317ful, 0x3f63d03c55b69e2cul, 0xbf7a5679b6ae6e84ul, 0x3f90a5f46cf01f88ul, 0xbfa3e264555805f0ul, 0x3fb63e40723597bbul, 0xbfc706df898cec91ul, 0x3fd5adf9633cd85eul};
constant ulong kErfc1[] = {0xbfafa2c1f51d3f3aul, 0xbfb4f8608daadf9aul, 0x3fb7706c995f87b8ul, 0x3fa69b5cbd3a7f19ul, 0xbfba02013f212b9ful, 0xbf9400836d91671cul, 0x3fbd66d33a184e64ul, 0x3f94e347a64d9ddaul, 0xbfc36ffa30e162bbul, 0xbfb6d142becf702bul, 0x3fcb2e2737fc9badul, 0x3fdf643762c5c276ul, 0x3fe1c65214e64442ul, 0x3fdbbb4b72bf870bul};
constant ulong kErfc2[] = {0x3fc6a1227fac228eul, 0x3f91f1ee10424165ul, 0xbfbe71d78f2107c2ul, 0xbfa9be626c9eb90eul, 0x3fb1d83da23d5857ul, 0x3fb371296bbbc002ul, 0xbf94103dfefd4cd6ul, 0xbfb83e75bdc7c167ul, 0xbfb02293e925a659ul, 0x3fb06fa2698e75b9ul, 0x3fcb7fa459a86dbdul, 0x3fd4829f8477dfb8ul, 0x3fd692b65ea1e7eful, 0x3fd494bb2ce2924ful};
/* 1/gamma(1+t) = 1 + gamma_part(t) for t in -1/2..1/2 */
inline f64 gamma_part(f64 t) { return poly(kGamma, 16, t) * t; }
inline f64 stirling(f64 x) {
    const f64 r = f64(1) / x, z = r * r;
    f64 s = f64::raw(0x3f7a41a41a41a41aul); s = fma(s, z, f64::raw(0xbf5f6ab0d9993c7dul)); s = fma(s, z, f64::raw(0x3f4b951e2b18ff23ul)); s = fma(s, z, f64::raw(0xbf43813813813814ul)); s = fma(s, z, f64::raw(0x3f4a01a01a01a01aul)); s = fma(s, z, f64::raw(0xbf66c16c16c16c17ul)); s = fma(s, z, f64::raw(0x3fb5555555555555ul));
    return fma(x - f64::raw(0x3fe0000000000000ul), log(x) - f64(1), f64::raw(0x3fdacfe390c97d69ul) + r * s);
}
/* exp(x*x) * erfc(x) for x >= 0.8 */
inline f64 erfcx_part(f64 x) {
    if (x < f64(2)) return poly(kErfc0, 18, x - f64::raw(0x3ff6666666666666ul));
    const f64 t = f64(1) / fma(x, f64::raw(0x3fe0000000000000ul), f64(1));
    return t * (x < f64(6) ? poly(kErfc1, 14, t - f64::raw(0x3fd8000000000000ul)) : poly(kErfc2, 14, t - f64::raw(0x3fc0000000000000ul)));
}
inline f64 erf_part(f64 x) { return fma(poly(kErf, 13, x * x), x, x); }
inline f64 norm4(f64 a, f64 b, f64 c, f64 d) {
    a = fabs(a); b = fabs(b); c = fabs(c); d = fabs(d);
    const f64 m = fmax(fmax(a, b), fmax(c, d));
    if (isinf(a) || isinf(b) || isinf(c) || isinf(d)) return f64::raw(kInf);
    if (!(m > f64(0))) return a + b + c + d;
    int e; frexp(m, &e);
    a = ldexp(a, -e); b = ldexp(b, -e); c = ldexp(c, -e); d = ldexp(d, -e);
    return ldexp(sqrt(fma(a, a, fma(b, b, fma(c, c, d * d)))), e);
}
}
inline f64 erfc(f64 x) {
    if (isnan(x)) return x;
    if (x < f64::raw(0x3fe999999999999aul)) return x < f64(-6) ? f64(2) : x < f64(-0.8f) ? f64(2) - exp(-(x * x)) * c2m::erfcx_part(-x) : f64(1) - c2m::erf_part(x);
    if (x > f64(28)) return f64(0);
    const f64 s = x * x, e = fma(x, x, -s);                 /* x*x in two parts, so exp(-x*x) keeps its digits */
    return exp(-s) * (f64(1) - e) * c2m::erfcx_part(x);
}
inline f64 erf(f64 x) { const f64 a = fabs(x); return isnan(x) ? x : a < f64(1) ? c2m::erf_part(x) : a > f64(6) ? copysign(f64(1), x) : copysign(f64(1) - erfc(a), x); }
inline f64 erfcx(f64 x) {
    if (isnan(x)) return x;
    if (x >= f64::raw(0x3fe999999999999aul)) return isinf(x) ? f64(0) : c2m::erfcx_part(x);
    const f64 s = x * x;
    return exp(s) * (f64(1) + fma(x, x, -s)) * erfc(x);
}
/* a float estimate, then Halley's method */
inline f64 erfcinv(f64 y) {
    if (!(y > f64(0)) || !(y < f64(2))) return y == f64(0) ? f64::raw(0x7ff0000000000000ul) : y == f64(2) ? -f64::raw(0x7ff0000000000000ul) : f64::raw(0x7ff8000000000000ul);
    const bool low = y > f64(1);
    const f64 q = low ? f64(2) - y : y, a = f64(1) - q;
    f64 z = a * f64(c2m::erfinv_part(float(-log(q * (f64(2) - q)))));
    for (int i = 0; i < 2; ++i) {
        const f64 off = q > f64(0.5f) ? a - erf(z) : erfc(z) - q, d = off / (exp(-(z * z)) * f64::raw(0xbff20dd750429b6dul));
        z -= d / fma(z, d, f64(1));
    }
    return low ? -z : z;
}
inline f64 erfinv(f64 x) {
    const f64 a = fabs(x);
    if (!(a < f64(1))) return a == f64(1) ? copysign(f64::raw(0x7ff0000000000000ul), x) : f64::raw(0x7ff8000000000000ul);
    if (a > f64(0.5f)) return copysign(erfcinv(f64(1) - a), x);
    f64 z = a * f64(c2m::erfinv_part(float(-log((f64(1) - a) * (f64(1) + a)))));
    for (int i = 0; i < 2; ++i) { const f64 d = (erf(z) - a) / (exp(-(z * z)) * f64::raw(0x3ff20dd750429b6dul)); z -= d / fma(z, d, f64(1)); }
    return copysign(z, x);
}
inline f64 normcdfinv(f64 p) { return f64::raw(0xbff6a09e667f3bcdul) * erfcinv(f64(2) * p); }
inline f64 normcdf(f64 x) {
    const f64 a = x * f64::raw(0xbfe6a09e667f3bcdul), e = fma(x, f64::raw(0xbfe6a09e667f3bcdul), -a) + x * f64::raw(0x3c8bdd3413b26456ul), r = f64(0.5f) * erfc(a);
    return a > f64(1) ? fma(f64(-2) * a * e, r, r) : r;
}
inline f64 sinpi(f64 x) {
    if (!isfinite(x)) return f64::raw(0x7ff8000000000000ul);
    const f64 n = rint(x * f64(2)), r = (x - n * f64(0.5f)) * f64::raw(0x400921fb54442d18ul);
    const int q = int(long(fmod(n, f64(4)))) & 3;
    const f64 v = q & 1 ? c2m::cos_part(r) : c2m::sin_part(r);
    return r == f64(0) && !(q & 1) ? copysign(f64(0), x) : q & 2 ? -v : v;
}
inline f64 cospi(f64 x) {
    if (!isfinite(x)) return f64::raw(0x7ff8000000000000ul);
    const f64 n = rint(x * f64(2)), r = (x - n * f64(0.5f)) * f64::raw(0x400921fb54442d18ul);
    const int q = int(long(fmod(n, f64(4)))) & 3;
    if (r == f64(0) && (q & 1)) return f64(0);
    const f64 v = q & 1 ? c2m::sin_part(r) : c2m::cos_part(r);
    return q == 1 || q == 2 ? -v : v;
}
inline f64 tgamma(f64 x) {
    if (isnan(x) || x == f64::raw(0x7ff0000000000000ul)) return x;
    if (x == f64(0)) return copysign(f64::raw(0x7ff0000000000000ul), x);
    if (x < f64(0) && x == rint(x)) return f64::raw(0x7ff8000000000000ul);
    if (x > f64(172)) return f64::raw(0x7ff0000000000000ul);
    if (x < f64(-185)) return int(floor(x)) & 1 ? -f64(0) : f64(0);
    const int k = int(rint(x));
    const f64 g = f64(1) + c2m::gamma_part(x - f64(k));
    f64 p = k > 0 ? f64(1) / g : f64(1), e = f64(0);
    for (int j = k > 0 ? 1 : 0; j < (k > 0 ? k : 1 - k); ++j) { const f64 f = k > 0 ? x - f64(j) : x + f64(j), q = p * f; e = fma(e, f, fma(p, f, -q)); p = q; }
    if (k > 0) return isinf(p) ? p : p + e;
    return f64(1) / ((p + e) * g);
}
inline f64 lgamma(f64 x) {
    if (isnan(x)) return x;
    if (isinf(x) || (x <= f64(0) && x == rint(x))) return f64::raw(0x7ff0000000000000ul);
    if (x >= f64(10)) return c2m::stirling(x);
    if (x < f64(-10)) return -log(fabs(x * sinpi(x - rint(x)))) + f64::raw(0x3ff250d048e7a1bdul) - c2m::stirling(-x);
    const int k = int(rint(x));
    const f64 t = x - f64(k), part = c2m::gamma_part(t);
    if (k == 2) return -log1p((part - t) / (f64(1) + t));
    const f64 g = log1p(part);
    if (k == 1) return -g;
    f64 p = f64(1);
    for (int j = k > 0 ? 1 : 0; j < (k > 0 ? k : 1 - k); ++j) p = p * (k > 0 ? x - f64(j) : x + f64(j));
    const f64 l = log(fabs(p));
    return (k > 0 ? l : -l) - g;
}
inline f64 asinh(f64 x) { const f64 a = fabs(x); return copysign(a > f64(0x1p28f) ? log(a) + f64::raw(0x3fe62e42fefa39eful) : log1p(a + a * a / (f64(1) + sqrt(fma(a, a, f64(1))))), x); }
inline f64 acosh(f64 x) { const f64 t = x - f64(1); return x < f64(1) ? f64::raw(0x7ff8000000000000ul) : x > f64(0x1p28f) ? log(x) + f64::raw(0x3fe62e42fefa39eful) : log1p(t + sqrt(t * (t + f64(2)))); }
inline f64 atanh(f64 x) { const f64 a = fabs(x); return copysign(f64(0.5f) * log1p(f64(2) * a / (f64(1) - a)), x); }
inline f64 fdim(f64 a, f64 b) { return isnan(a) || isnan(b) ? f64::raw(0x7ff8000000000000ul) : a > b ? a - b : f64(0); }
inline f64 nextafter(f64 x, f64 y) { return isnan(x) || isnan(y) ? f64::raw(0x7ff8000000000000ul) : x == y ? y : c2m::real<f64>::step(x, y > x); }
inline int ilogb(f64 x) { if (x == f64(0) || isnan(x)) return -2147483647 - 1; if (isinf(x)) return 2147483647; int e; frexp(x, &e); return e - 1; }
inline f64 logb(f64 x) { return x == f64(0) ? -f64::raw(0x7ff0000000000000ul) : isfinite(x) ? f64(ilogb(x)) : x * x; }
inline f64 remainder(f64 x, f64 y) {
    const f64 b = fabs(y);
    if (isnan(x) || isnan(y) || isinf(x) || b == f64(0)) return f64::raw(0x7ff8000000000000ul);
    if (isinf(y)) return x;
    f64 a = isinf(b + b) ? fabs(x) : fmod(fabs(x), b + b);
    if (a > b * f64(0.5f)) { a -= b; if (a >= b * f64(0.5f)) a -= b; }
    return signbit(x) ? -a : a;
}
inline f64 rcbrt(f64 x) { return f64(1) / cbrt(x); }
inline f64 rhypot(f64 x, f64 y) { return f64(1) / hypot(x, y); }
inline f64 norm3d(f64 a, f64 b, f64 c) { return c2m::norm4(a, b, c, f64(0)); }
inline f64 norm4d(f64 a, f64 b, f64 c, f64 d) { return c2m::norm4(a, b, c, d); }
inline f64 rnorm3d(f64 a, f64 b, f64 c) { return f64(1) / c2m::norm4(a, b, c, f64(0)); }
inline f64 rnorm4d(f64 a, f64 b, f64 c, f64 d) { return f64(1) / c2m::norm4(a, b, c, d); }
inline long llrint(f64 x) { return long(rint(x)); }
inline long llround(f64 x) { return long(round(x)); }
inline f64 scalbln(f64 x, long n) { return ldexp(x, (int)clamp(n, -3000l, 3000l)); }
#define C2M_POINTERS(AS) inline f64 modf(f64 x, AS f64* i) { const f64 t = trunc(x); *i = t; return isinf(x) ? copysign(f64(0), x) : copysign(x - t, x); } \
    inline void sincospi(f64 x, AS f64* s, AS f64* c) { *s = sinpi(x); *c = cospi(x); }
C2M_POINTERS(thread) C2M_POINTERS(device) C2M_POINTERS(threadgroup)
#undef C2M_POINTERS

/* ------------------------------------------------------------------ double2, double3, double4 and cuDoubleComplex */
struct alignas(16) f64x2 { f64 x, y; };
struct f64x3 { f64 x, y, z; };
struct alignas(16) f64x4 { f64 x, y, z, w; };
namespace c2m {
inline f64 take(f64 v, uint lane) { return f64::raw(take(v.bits, lane)); }
inline f64x2 take(f64x2 v, uint lane) { v.x = take(v.x, lane); v.y = take(v.y, lane); return v; }
}
inline f64x2 make_double2(f64 x, f64 y) { f64x2 r; r.x = x; r.y = y; return r; }
inline f64x3 make_double3(f64 x, f64 y, f64 z) { f64x3 r; r.x = x; r.y = y; r.z = z; return r; }
inline f64x4 make_double4(f64 x, f64 y, f64 z, f64 w) { f64x4 r; r.x = x; r.y = y; r.z = z; r.w = w; return r; }
inline f64x2 make_cuDoubleComplex(f64 x, f64 y) { return make_double2(x, y); }
inline f64 cuCreal(f64x2 a) { return a.x; }
inline f64 cuCimag(f64x2 a) { return a.y; }
inline f64x2 cuConj(f64x2 a) { return make_double2(a.x, -a.y); }
inline f64x2 cuCadd(f64x2 a, f64x2 b) { return make_double2(a.x + b.x, a.y + b.y); }
inline f64x2 cuCsub(f64x2 a, f64x2 b) { return make_double2(a.x - b.x, a.y - b.y); }
inline f64x2 cuCmul(f64x2 a, f64x2 b) { return make_double2(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x); }
inline f64x2 cuCdiv(f64x2 a, f64x2 b) {
    const f64 s = f64(1) / (fabs(b.x) + fabs(b.y)), px = a.x * s, py = a.y * s, qx = b.x * s, qy = b.y * s, o = f64(1) / (qx * qx + qy * qy);
    return make_double2((px * qx + py * qy) * o, (py * qx - px * qy) * o);
}
inline f64 cuCabs(f64x2 a) { return hypot(a.x, a.y); }
struct double1 { f64 x; };
inline double1 make_double1(f64 x) { double1 r; r.x = x; return r; }
namespace c2m {
/* to float with the last bit set if anything was lost: rounding that to half or bfloat gives what rounding once would */
inline float odd(f64 x) {
    const float f = (float)x;
    const f64 d = f64(f);
    uint r = as_type<uint>(f);
    if (d == x || (r & 0x7fffffffu) >= 0x7f800000u) return f;
    if (fabs(d) > fabs(x)) r -= 1;
    return as_type<float>(r | 1u);
}
}
inline half __double2half(f64 x) { return half(c2m::odd(x)); }
inline f64 __half2double(half x) { return f64(float(x)); }
inline bfloat __double2bfloat16(f64 x) { return bfloat(c2m::odd(x)); }
namespace std {
using ::abs; using ::acos; using ::acosh; using ::asin; using ::asinh; using ::atan; using ::atan2; using ::atanh; using ::cbrt; using ::ceil; using ::copysign; using ::cos; using ::cosh; using ::erf; using ::erfc; using ::exp; using ::exp2; using ::expm1; using ::fabs; using ::fdim; using ::floor; using ::fma; using ::fmax; using ::fmin; using ::fmod; using ::hypot; using ::isfinite; using ::isinf; using ::isnan; using ::ldexp; using ::lgamma; using ::llrint; using ::llround; using ::log; using ::log10; using ::log1p; using ::log2; using ::lrint; using ::lround; using ::max; using ::min; using ::modf; using ::nearbyint; using ::nextafter; using ::pow; using ::remainder; using ::rint; using ::round; using ::signbit; using ::sin; using ::sinh; using ::sqrt; using ::tan; using ::tanh; using ::tgamma; using ::trunc;
}
namespace cuda { namespace std { using ::std::abs; using ::std::exp; using ::std::log; using ::std::sqrt; using ::std::pow; using ::std::sin; using ::std::cos; } }
