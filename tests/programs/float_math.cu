// single-precision functions against the CPU's math library, and bit functions against plain C
#include <cuda_runtime.h>
#include <random>
#include "check.h"
#define NF 34
__global__ void functions(const float* x, const float* y, float* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float a = x[i], p = fabsf(a) + 1e-3f, b = y[i], u = a / 32.0f;
    int k = 0;
#define PUT(v) out[(k++) * n + i] = (v)
    PUT(sqrtf(p)); PUT(rsqrtf(p)); PUT(expf(a)); PUT(exp2f(a)); PUT(exp10f(u * 10)); PUT(expm1f(u)); PUT(logf(p)); PUT(log2f(p)); PUT(log10f(p)); PUT(log1pf(p));
    PUT(sinf(a)); PUT(cosf(a)); PUT(tanf(u)); PUT(asinf(u)); PUT(acosf(u)); PUT(atanf(a)); PUT(atan2f(a, b)); PUT(sinhf(u * 8)); PUT(coshf(u * 8)); PUT(tanhf(a * 0.25f));
    PUT(powf(p, b * 0.1f)); PUT(cbrtf(a)); PUT(hypotf(a, b)); PUT(erff(u * 4)); PUT(erfcf(u * 8)); PUT(fmodf(a * 1000, b)); PUT(floorf(a) + ceilf(b)); PUT(roundf(a) + truncf(b)); PUT(rintf(a)); PUT(copysignf(a, b));
    PUT(fminf(a, b) + 2 * fmaxf(a, b)); PUT(fmaf(a, b, u)); PUT(ldexpf(a, (int)b)); PUT(fdimf(a, b));
}
__global__ void bits(const unsigned* x, const unsigned* y, unsigned* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    unsigned a = x[i], b = y[i];
    unsigned long long w = (unsigned long long)a << 32 | b;
    int k = 0;
    PUT(__popc(a)); PUT(__clz(a)); PUT(__ffs(a)); PUT(__brev(a)); PUT(__mulhi((int)a, (int)b)); PUT(__umulhi(a, b)); PUT(__mul24(a, b)); PUT(__popcll(w)); PUT(__clzll(w)); PUT(__ffsll(w));
    PUT((unsigned)__umul64hi(w, w ^ 0x123456789abcdefULL)); PUT(__byte_perm(a, b, b & 0x7777)); PUT(__sad(a, b, 5)); PUT(__float_as_uint(__uint_as_float(a & 0x7f7fffff))); PUT(__funnelshift_l(a, b, b & 31)); PUT(a % (b | 1)); PUT((unsigned)(w >> (b & 63)));
}
static double ulps(float got, double want) {
    const float w = (float)want;
    if (got == w || (got != got && w != w)) return 0;
    if (!std::isfinite(w) || !std::isfinite(got)) return 1e9;
    return fabs((double)got - want) / fmax((double)(std::nextafterf(fabsf(w), INFINITY) - fabsf(w)), 1.2e-38);
}
int main() {
    const int n = 1 << 17;
    std::mt19937 r(3);
    std::uniform_real_distribution<float> u(-32, 32);
    std::vector<float> x(n), y(n);
    for (int i = 0; i < n; ++i) { x[i] = u(r); y[i] = u(r); }
    float *dx = to_gpu(x), *dy = to_gpu(y), *dout = gpu<float>((size_t)NF * n);
    functions<<<(n + 127) / 128, 128>>>(dx, dy, dout, n);
    OK(cudaGetLastError());
    std::vector<float> o = to_cpu(dout, (size_t)NF * n);
    const char* name[NF] = {"sqrt", "rsqrt", "exp", "exp2", "exp10", "expm1", "log", "log2", "log10", "log1p", "sin", "cos", "tan", "asin", "acos", "atan", "atan2", "sinh", "cosh", "tanh", "pow", "cbrt", "hypot", "erf", "erfc",
                            "fmod", "floor+ceil", "round+trunc", "rint", "copysign", "min+max", "fma", "ldexp", "fdim"};
    // what Apple documents for its precise functions, with headroom for the ones written for this kit
    const double allow[NF] = {1, 2, 4, 4, 4, 6, 4, 4, 4, 6, 4, 4, 6, 5, 5, 5, 6, 5, 5, 5, 16, 3, 3, 3, 8, 0, 0, 0, 0, 0, 1, 1, 0, 1};
    for (int f = 0; f < NF; ++f) {
        double worst = 0; int at = 0;
        for (int i = 0; i < n; ++i) {
            const float af = x[i], bf = y[i], pf = fabsf(af) + 1e-3f, uf = af / 32.0f;
            const double a = af, b = bf, p = pf, v = uf;
            double w = 0;
            switch (f) {
                case 0: w = sqrt(p); break; case 1: w = 1 / sqrt(p); break; case 2: w = exp(a); break; case 3: w = exp2(a); break; case 4: w = pow(10, (double)(uf * 10)); break; case 5: w = expm1(v); break;
                case 6: w = log(p); break; case 7: w = log2(p); break; case 8: w = log10(p); break; case 9: w = log1p(p); break; case 10: w = sin(a); break; case 11: w = cos(a); break; case 12: w = tan(v); break;
                case 13: w = asin(v); break; case 14: w = acos(v); break; case 15: w = atan(a); break; case 16: w = atan2(a, b); break; case 17: w = sinh((double)(uf * 8)); break; case 18: w = cosh((double)(uf * 8)); break; case 19: w = tanh((double)(af * 0.25f)); break;
                case 20: w = pow(p, (double)(bf * 0.1f)); break; case 21: w = cbrt(a); break; case 22: w = hypot(a, b); break; case 23: w = erf((double)(uf * 4)); break; case 24: w = erfc((double)(uf * 8)); break; case 25: w = fmodf(af * 1000, bf); break;
                case 26: w = floorf(af) + ceilf(bf); break; case 27: w = roundf(af) + truncf(bf); break; case 28: w = rintf(af); break; case 29: w = copysignf(af, bf); break; case 30: w = fminf(af, bf) + 2 * fmaxf(af, bf); break;
                case 31: w = std::fma(af, bf, uf); break; case 32: w = ldexpf(af, (int)bf); break; case 33: w = fdimf(af, bf); break;
            }
            const double e = ulps(o[(size_t)f * n + i], w);
            if (e > worst) { worst = e; at = i; }
        }
        printf("%-12s %.1f units\n", name[f], worst);
        CHECK(worst <= allow[f], "%s off by %.1f units at %g, %g", name[f], worst, x[at], y[at]);
    }
    std::vector<unsigned> a(n), b(n);
    for (int i = 0; i < n; ++i) { a[i] = r(); b[i] = r(); if (i < 64) a[i] = i < 32 ? 1u << i : i % 3; }
    unsigned *da = to_gpu(a), *db = to_gpu(b), *dz = gpu<unsigned>(17 * (size_t)n);
    bits<<<(n + 255) / 256, 256>>>(da, db, dz, n);
    std::vector<unsigned> z = to_cpu(dz, 17 * (size_t)n);
    for (int i = 0; i < n; ++i) {
        const unsigned p = a[i], q = b[i];
        const unsigned long long w = (unsigned long long)p << 32 | q;
        unsigned rev = 0; for (int k = 0; k < 32; ++k) rev |= (p >> k & 1) << (31 - k);
        unsigned perm = 0; for (int k = 0; k < 4; ++k) { const unsigned s = (q & 0x7777) >> (4 * k) & 7; perm |= ((s < 4 ? p : q) >> (8 * (s & 3)) & 255) << (8 * k); }
        const int s24a = (int)(p << 8) >> 8, s24b = (int)(q << 8) >> 8, sh = q & 31;
        const unsigned want[17] = {(unsigned)__builtin_popcount(p), p ? (unsigned)__builtin_clz(p) : 32u, (unsigned)__builtin_ffs(p), rev, (unsigned)(((long long)(int)p * (int)q) >> 32), (unsigned)(((unsigned long long)p * q) >> 32), (unsigned)s24a * (unsigned)s24b,
            (unsigned)__builtin_popcountll(w), w ? (unsigned)__builtin_clzll(w) : 64u, (unsigned)__builtin_ffsll(w), (unsigned)(((unsigned __int128)w * (w ^ 0x123456789abcdefULL)) >> 64), perm,
            5u + (unsigned)llabs((long long)(int)p - (int)q), p & 0x7f7fffff, sh ? q << sh | p >> (32 - sh) : q, p % (q | 1), (unsigned)(w >> (q & 63))};
        for (int k = 0; k < 17; ++k) CHECK(z[(size_t)k * n + i] == want[k], "bit function %d of %08x, %08x: got %08x, expected %08x", k, p, q, z[(size_t)k * n + i], want[k]);
    }
    return finish();
}
