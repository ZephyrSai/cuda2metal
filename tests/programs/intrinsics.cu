// the less common intrinsics from NVIDIA's list, against plain C on the CPU
#include <cuda_runtime.h>
#include <cfenv>
#include <random>
#include "check.h"
#define PUT(v) out[(k++) * n + i] = (unsigned)(v)
#define PUTF(v) out[(k++) * n + i] = __float_as_uint(v)

#define NI 28
__global__ void integers(const unsigned* x, const unsigned* y, const unsigned* z, unsigned* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x, k = 0;
    if (i >= n) return;
    unsigned a = x[i], b = y[i], c = z[i];
    PUT(__hadd((int)a, (int)b)); PUT(__rhadd((int)a, (int)b)); PUT(__uhadd(a, b)); PUT(__urhadd(a, b));
    PUT(__funnelshift_lc(a, b, c % 40)); PUT(__funnelshift_rc(a, b, c % 40)); PUT(__funnelshift_l(a, b, c)); PUT(__funnelshift_r(a, b, c));
    PUT(__dp4a(a, b, c)); PUT(__dp4a((int)a, (int)b, (int)c)); PUT(__dp2a_lo(a, b, c)); PUT(__dp2a_lo((int)a, (int)b, (int)c)); PUT(__dp2a_hi(a, b, c)); PUT(__dp2a_hi((int)a, (int)b, (int)c));
    PUT(__fns(a, c & 31, 1 + (int)(b & 7))); PUT(__fns(a, c & 31, -(int)(b & 7))); PUT(__nv_bswap16((unsigned short)a)); PUT(__nv_bswap32(a)); PUT(__nv_bswap64((unsigned long long)a << 32 | b));
    PUT(umin(a, b)); PUT(umax(a, b)); PUT(llmin((long long)(int)a, (long long)(int)b)); PUT(llmax((long long)(int)a, (long long)(int)b)); PUT(ullmin((unsigned long long)a, (unsigned long long)b) >> 1); PUT(ullmax((unsigned long long)a << 8, (unsigned long long)b) >> 8);
    PUT(labs((long)(int)a)); PUT(llabs((long long)(int)b)); PUT(__viaddmax_s16x2_relu(a, b, c));
}

#define UNARY(F) F(vabs) F(vabsss) F(vneg) F(vnegss)
#define BINARY(F) F(vabsdiffs) F(vabsdiffu) F(vadd) F(vaddss) F(vaddus) F(vsub) F(vsubss) F(vsubus) F(vavgs) F(vavgu) F(vhaddu) F(vmaxs) F(vmaxu) F(vmins) F(vminu) F(vsads) F(vsadu) \
    F(vcmpeq) F(vcmpne) F(vcmpges) F(vcmpgeu) F(vcmpgts) F(vcmpgtu) F(vcmples) F(vcmpleu) F(vcmplts) F(vcmpltu) \
    F(vseteq) F(vsetne) F(vsetges) F(vsetgeu) F(vsetgts) F(vsetgtu) F(vsetles) F(vsetleu) F(vsetlts) F(vsetltu)
#define ONE(N) +1
#define NP (2 * (0 UNARY(ONE) BINARY(ONE)))
#define NAME2(N) "__" #N "2", "__" #N "4",
__global__ void packed(const unsigned* x, const unsigned* y, unsigned* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x, k = 0;
    if (i >= n) return;
    unsigned a = x[i], b = y[i];
#define PUT1(N) PUT(__##N##2(a)); PUT(__##N##4(a));
#define PUT2(N) PUT(__##N##2(a, b)); PUT(__##N##4(a, b));
    UNARY(PUT1) BINARY(PUT2)
}
// one lane of w bits, signed and unsigned
static unsigned lane(const char* name, int w, long long as, long long bs, long long au, long long bu) {
    const long long most = (1ll << (w - 1)) - 1, least = -most - 1, umost = (1ll << w) - 1;
    auto is = [&](const char* s) { return !strcmp(name, s); };
    auto clamp = [](long long v, long long lo, long long hi) { return v < lo ? lo : v > hi ? hi : v; };
    if (is("vabs")) return llabs(as); if (is("vabsss")) return clamp(llabs(as), least, most); if (is("vneg")) return -as; if (is("vnegss")) return clamp(-as, least, most);
    if (is("vabsdiffs") || is("vsads")) return llabs(as - bs); if (is("vabsdiffu") || is("vsadu")) return llabs(au - bu);
    if (is("vadd")) return au + bu; if (is("vaddss")) return clamp(as + bs, least, most); if (is("vaddus")) return clamp(au + bu, 0, umost);
    if (is("vsub")) return au - bu; if (is("vsubss")) return clamp(as - bs, least, most); if (is("vsubus")) return clamp(au - bu, 0, umost);
    if (is("vavgs")) { const long long s = as + bs; return s >= 0 ? (s + 1) / 2 : (s - 1) / 2; } if (is("vavgu")) return (au + bu + 1) / 2; if (is("vhaddu")) return (au + bu) / 2;
    if (is("vmaxs")) return as > bs ? as : bs; if (is("vmaxu")) return au > bu ? au : bu; if (is("vmins")) return as < bs ? as : bs; if (is("vminu")) return au < bu ? au : bu;
    const char* op = name + 4; const unsigned yes = name[1] == 'c' ? ~0u : 1u;      // vcmpXX or vsetXX
    if (!strcmp(op, "eq")) return au == bu ? yes : 0; if (!strcmp(op, "ne")) return au != bu ? yes : 0;
    const bool sign = op[2] == 's'; const long long p = sign ? as : au, q = sign ? bs : bu;
    const bool r = !strncmp(op, "ge", 2) ? p >= q : !strncmp(op, "gt", 2) ? p > q : !strncmp(op, "le", 2) ? p <= q : p < q;
    return r ? yes : 0;
}
static unsigned lanes(const char* name, int w, unsigned a, unsigned b) {
    unsigned r = 0; const unsigned mask = w == 16 ? 0xffff : 0xff;
    const bool sum = !strncmp(name, "vsad", 4);
    for (int s = 0; s < 32; s += w) {
        const unsigned p = a >> s & mask, q = b >> s & mask;
        const unsigned v = lane(name, w, w == 16 ? (short)p : (signed char)p, w == 16 ? (short)q : (signed char)q, p, q);
        if (sum) r += v; else r |= (v & mask) << s;
    }
    return r;
}

#define NC 33
__global__ void casts(const float* x, const long long* w, unsigned* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x, k = 0;
    if (i >= n) return;
    float f = x[i]; long long l = w[i]; int s = (int)l; unsigned u = (unsigned)l; unsigned long long ul = (unsigned long long)l;
    PUT(__float2int_rd(f)); PUT(__float2int_rn(f)); PUT(__float2int_ru(f)); PUT(__float2int_rz(f));
    PUT(__float2ll_rd(f)); PUT(__float2ll_rn(f)); PUT(__float2ll_ru(f)); PUT(__float2ll_rz(f));
    PUT(__float2uint_rd(fabsf(f))); PUT(__float2uint_rn(fabsf(f))); PUT(__float2uint_ru(fabsf(f))); PUT(__float2uint_rz(fabsf(f)));
    PUT(__float2ull_ru(fabsf(f)));
    PUTF(__int2float_rd(s)); PUTF(__int2float_rn(s)); PUTF(__int2float_ru(s)); PUTF(__int2float_rz(s));
    PUTF(__uint2float_rd(u)); PUTF(__uint2float_rn(u)); PUTF(__uint2float_ru(u)); PUTF(__uint2float_rz(u));
    PUTF(__ll2float_rd(l)); PUTF(__ll2float_rn(l)); PUTF(__ll2float_ru(l)); PUTF(__ll2float_rz(l));
    PUTF(__ull2float_rd(ul)); PUTF(__ull2float_rn(ul)); PUTF(__ull2float_ru(ul)); PUTF(__ull2float_rz(ul));
    PUT(__float2ull_rd(fabsf(f))); PUT(__float2ull_rn(fabsf(f))); PUT(__float2ull_rz(fabsf(f))); PUT(__float_as_int(f));
}

#define NR 28
__global__ void rounding(const float* x, const float* y, const float* z, unsigned* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x, k = 0;
    if (i >= n) return;
    float a = x[i], b = y[i], c = z[i], p = fabsf(a);
#define PUT4(F, ...) PUTF(__##F##_rn(__VA_ARGS__)); PUTF(__##F##_rd(__VA_ARGS__)); PUTF(__##F##_ru(__VA_ARGS__)); PUTF(__##F##_rz(__VA_ARGS__));
    PUT4(fadd, a, b) PUT4(fsub, a, b) PUT4(fmul, a, b) PUT4(fdiv, a, b) PUT4(fsqrt, p) PUT4(frcp, a) PUT4(fmaf, a, b, c)
}
static float as_float(unsigned u) { float f; memcpy(&f, &u, 4); return f; }
static unsigned as_uint(float f) { unsigned u; memcpy(&u, &f, 4); return u; }

int main() {
    const int n = 1 << 15;
    std::mt19937_64 r(11);
    std::vector<unsigned> a(n), b(n), c(n);
    const unsigned odd[] = {0, 1, 0x7fffffff, 0x80000000, 0xffffffff, 0x80808080, 0x7f7f7f7f, 0x7fff8000, 0x00ff00ff, 0x80008000};
    for (int i = 0; i < n; ++i) { a[i] = r(); b[i] = r(); c[i] = r(); if (i < 1000) { a[i] = odd[i % 10]; b[i] = odd[i / 10 % 10]; c[i] = odd[i / 100]; } }
    unsigned *da = to_gpu(a), *db = to_gpu(b), *dc = to_gpu(c), *out = gpu<unsigned>((size_t)NP * n);
    integers<<<n / 128, 128>>>(da, db, dc, out, n);
    std::vector<unsigned> o = to_cpu(out, (size_t)NI * n);
    for (int i = 0; i < n; ++i) {
        const unsigned p = a[i], q = b[i], s = c[i], cl = s % 40 > 32 ? 32 : s % 40, wr = s & 31;
        const long long sp = (int)p, sq = (int)q; const unsigned long long up = p, uq = q, hilo = uq << 32 | up;
        int d4u = 0, d4s = 0, lu = 0, ls = 0, hu = 0, hs = 0;
        for (int k = 0; k < 4; ++k) { d4u += (p >> 8 * k & 255) * (q >> 8 * k & 255); d4s += (int)(signed char)(p >> 8 * k) * (signed char)(q >> 8 * k); }
        for (int k = 0; k < 2; ++k) { lu += (p >> 16 * k & 65535) * (q >> 8 * k & 255); ls += (short)(p >> 16 * k) * (signed char)(q >> 8 * k); hu += (p >> 16 * k & 65535) * (q >> (16 + 8 * k) & 255); hs += (short)(p >> 16 * k) * (signed char)(q >> (16 + 8 * k)); }
        auto fns = [&](int off) { int at = (int)wr, left = off; if (off == 0) return p >> at & 1 ? (unsigned)at : ~0u;
            for (; at >= 0 && at < 32; at += off > 0 ? 1 : -1) if (p >> at & 1) { left += off > 0 ? -1 : 1; if (!left) return (unsigned)at; } return ~0u; };
        short rh[2]; for (int k = 0; k < 2; ++k) { const int v = (short)((short)(p >> 16 * k) + (short)(q >> 16 * k)), m = (short)(s >> 16 * k); rh[k] = v > m ? v : m; if (rh[k] < 0) rh[k] = 0; }
        const unsigned want[NI] = {(unsigned)((sp + sq) >> 1), (unsigned)((sp + sq + 1) >> 1), (unsigned)((up + uq) >> 1), (unsigned)((up + uq + 1) >> 1),
            cl == 32 ? p : cl ? q << cl | p >> (32 - cl) : q, (unsigned)(cl == 32 ? q : hilo >> cl), wr ? q << wr | p >> (32 - wr) : q, (unsigned)(hilo >> wr),
            d4u + s, d4s + s, lu + s, ls + s, hu + s, hs + s, fns(1 + (int)(q & 7)), fns(-(int)(q & 7)), __builtin_bswap16((unsigned short)p), __builtin_bswap32(p), (unsigned)__builtin_bswap64(up << 32 | uq),
            p < q ? p : q, p > q ? p : q, (unsigned)(sp < sq ? sp : sq), (unsigned)(sp > sq ? sp : sq), (p < q ? p : q) >> 1, (unsigned)((up << 8 > uq ? up << 8 : uq) >> 8), (unsigned)llabs(sp), (unsigned)llabs(sq),
            (unsigned)(unsigned short)rh[0] | (unsigned)(unsigned short)rh[1] << 16};
        for (int k = 0; k < NI; ++k) CHECK(o[(size_t)k * n + i] == want[k], "integer function %d of %08x, %08x, %08x: got %08x, expected %08x", k, p, q, s, o[(size_t)k * n + i], want[k]);
    }

    packed<<<n / 128, 128>>>(da, db, out, n);
    o = to_cpu(out, (size_t)NP * n);
#define NAMES(N) #N,
    const char* names[] = {UNARY(NAMES) BINARY(NAMES)};
    for (int k = 0; k < NP; ++k) for (int i = 0; i < n; ++i) {
        const unsigned want = lanes(names[k / 2], k & 1 ? 8 : 16, a[i], b[i]), got = o[(size_t)k * n + i];
        CHECK(got == want, "__%s%d of %08x, %08x: got %08x, expected %08x", names[k / 2], k & 1 ? 4 : 2, a[i], b[i], got, want);
        if (got != want) break;
    }

    std::vector<float> x(n), y(n), z(n);
    std::vector<long long> w(n);
    for (int i = 0; i < n; ++i) { x[i] = ldexpf((float)(int)r(), -(int)(1 + r() % 31)); if (i % 5 == 0) x[i] = rintf(x[i]) + 0.5f; w[i] = (long long)r() >> (r() % 60); }
    float* dx = to_gpu(x); long long* dw = to_gpu(w);
    casts<<<n / 128, 128>>>(dx, dw, out, n);
    o = to_cpu(out, (size_t)NC * n);
    const int modes[4] = {FE_DOWNWARD, FE_TONEAREST, FE_UPWARD, FE_TOWARDZERO};
    for (int i = 0; i < n; ++i) {
        unsigned want[NC]; int k = 0;
        const volatile float f = x[i], g = fabsf(x[i]); const volatile int s = (int)w[i]; const volatile unsigned u = (unsigned)w[i]; const volatile long long l = w[i]; const volatile unsigned long long ul = w[i];
        for (int m : modes) { fesetround(m); want[k] = (unsigned)(int)rintf(f); want[k + 4] = (unsigned)(long long)rintf(f); want[k + 8] = (unsigned)rintf(g); want[k + 13] = as_uint((float)s); want[k + 17] = as_uint((float)u); want[k + 21] = as_uint((float)l); want[k + 25] = as_uint((float)ul); ++k; }
        fesetround(FE_TONEAREST);
        want[12] = (unsigned)(unsigned long long)ceilf(g); want[29] = (unsigned)floorf(g); want[30] = (unsigned)rintf(g); want[31] = (unsigned)truncf(g); want[32] = as_uint(f);
        for (int q = 0; q < NC; ++q) CHECK(o[(size_t)q * n + i] == want[q], "cast %d of %g, %lld: got %08x, expected %08x", q, f, l, o[(size_t)q * n + i], want[q]);
    }

    for (int i = 0; i < n; ++i) { x[i] = ldexpf((float)(int)r(), (int)(r() % 40) - 50); y[i] = ldexpf((float)(int)r(), (int)(r() % 40) - 50); z[i] = ldexpf((float)(int)r(), (int)(r() % 40) - 60);
        if (i % 7 == 0) z[i] = -(x[i] * y[i]); if (i % 11 == 0) y[i] = x[i] * (float)(1 + i % 3); if (i % 13 == 0) x[i] = (float)((i % 512) * (i % 512)); if (x[i] == 0) x[i] = 1; if (y[i] == 0) y[i] = 1; }
    const float special[] = {INFINITY, -INFINITY, NAN, 1, -1, 3e38f, -3e38f};
    for (int i = 0; i < 49; ++i) { x[i] = special[i % 7]; y[i] = special[i / 7]; z[i] = 1; }
    float *ex = to_gpu(x), *ey = to_gpu(y), *ez = to_gpu(z);
    rounding<<<n / 128, 128>>>(ex, ey, ez, out, n);
    o = to_cpu(out, (size_t)NR * n);
    const int order[4] = {FE_TONEAREST, FE_DOWNWARD, FE_UPWARD, FE_TOWARDZERO};
    const char* what[7] = {"add", "sub", "mul", "div", "sqrt", "rcp", "fma"};
    const char* mode[4] = {"rn", "rd", "ru", "rz"};
    for (int i = 0; i < n; ++i) for (int m = 0; m < 4; ++m) {
        const volatile float p = x[i], q = y[i], s = z[i];
        fesetround(order[m]);
        const volatile float w0 = p + q, w1 = p - q, w2 = p * q, w3 = p / q, w4 = __builtin_sqrtf(p < 0 ? -p : p), w5 = 1.0f / p, w6 = __builtin_fmaf(p, q, s);
        fesetround(FE_TONEAREST);
        const float want[7] = {w0, w1, w2, w3, w4, w5, w6};
        for (int f = 0; f < 7; ++f) {
            if (want[f] != 0 && fabsf(want[f]) < 1.17549435e-38f) continue;        // Apple GPUs have no subnormal floats
            const float got = as_float(o[(size_t)(4 * f + m) * n + i]);
            CHECK(got == want[f] || (got != got && want[f] != want[f]), "__f%s_%s of %a, %a, %a: got %a, expected %a", what[f], mode[m], p, q, s, got, want[f]); }
    }
    return finish();
}
