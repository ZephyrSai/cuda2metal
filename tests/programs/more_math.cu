// gamma, error functions and their inverses, norms and the rest of NVIDIA's list, against the CPU's math library
#include <cuda_runtime.h>
#include <random>
#include <cfenv>
#include "check.h"
#define NF 34
template <class T> __global__ void floats(const T* x, const T* y, T* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x, k = 0;
    if (i >= n) return;
    float a = x[i], b = y[i], u = a / 32, m = a * 0.7f, v = u * 0.02f, w = u * 0.3f, p = fabsf(u);      // a, b in -32..32
    int e = 0; float whole = 0, s = 0, c = 0;
    const float g = p * 34, h = p * 100;
#define PUT(V) out[(k++) * n + i] = (V)
    PUT(tgammaf(g + 0.01f)); PUT(tgammaf(m)); PUT(lgammaf(h + 1e-3f)); PUT(lgammaf(1 + v)); PUT(lgammaf(2 + v)); PUT(lgammaf(-10.5f + w));
    PUT(erfinvf(u)); PUT(erfcinvf(expf(-p * 80))); PUT(erfcinvf(1 + u)); PUT(erfcxf(u * 8)); PUT(erfcxf(h)); PUT(normcdff(u * 12)); PUT(normcdfinvf(expf(-p * 80))); PUT(normcdfinvf(p));
    PUT(rhypotf(a, b)); PUT(norm3df(a, b, 3)); PUT(norm4df(a * 1e30f, b * 1e30f, 1e31f, 2e30f)); PUT(rnorm3df(a, b, 3)); PUT(rnorm4df(a, b, 3, 4)); PUT(rcbrtf(a));
    PUT(remainderf(a, b)); PUT(nextafterf(a, b)); PUT(logbf(a)); PUT((float)ilogbf(a)); PUT((float)llrintf(a)); PUT((float)llroundf(a)); PUT(scalblnf(a, 3)); PUT(modff(a, &whole)); PUT(whole);
    sincospif(a, &s, &c); PUT(s); PUT(c); PUT(asinhf(a)); PUT(acoshf(1 + fabsf(a))); PUT(atanhf(u * 0.999f)); (void)e;
#undef PUT
}
template <class T> __global__ void doubles(const T* x, const T* y, T* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x, k = 0;
    if (i >= n) return;
    double a = x[i], b = y[i], u = a / 32, m = a * 0.7, v = u * 0.02, w = u * 0.3, p = fabs(u);
    double whole = 0, s = 0, c = 0;
    const double g = p * 170, h = p * 100;
#define PUT(V) out[(k++) * n + i] = (V)
    PUT(tgamma(g + 0.01)); PUT(tgamma(m)); PUT(lgamma(h + 1e-3)); PUT(lgamma(1 + v)); PUT(lgamma(2 + v)); PUT(lgamma(-10.5 + w));
    PUT(erfinv(u)); PUT(erfcinv(exp(-p * 600))); PUT(erfcinv(1 + u)); PUT(erfcx(u * 8)); PUT(erfcx(h)); PUT(normcdf(u * 30)); PUT(normcdfinv(exp(-p * 600))); PUT(normcdfinv(p));
    PUT(rhypot(a, b)); PUT(norm3d(a, b, 3)); PUT(norm4d(a * 1e300, b * 1e300, 1e301, 2e300)); PUT(rnorm3d(a, b, 3)); PUT(rnorm4d(a, b, 3, 4)); PUT(rcbrt(a));
    PUT(remainder(a, b)); PUT(nextafter(a, b)); PUT(logb(a)); PUT((double)ilogb(a)); PUT((double)llrint(a)); PUT((double)llround(a)); PUT(scalbln(a, 3)); PUT(modf(a, &whole)); PUT(whole);
    sincospi(a, &s, &c); PUT(s); PUT(c); PUT(asinh(a)); PUT(acosh(1 + fabs(a))); PUT(atanh(u * 0.999));
#undef PUT
}
#define NE 5
__global__ void errors(const double* x, double* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    double u = x[i] / 32;
    out[i] = erf(u * 7); out[n + i] = erfc(u * 26); out[2 * n + i] = erf(u * 1e-3); out[3 * n + i] = fdim(u, 0.25); out[4 * n + i] = erfc(u);
}
#define NR 48
__global__ void rounded(const double* x, const double* y, const double* z, const long long* w, long long* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x, k = 0;
    if (i >= n) return;
    double a = x[i], b = y[i], c = z[i], p = fabs(a), v = w[i] / 1024.0;
    long long l = w[i];
#define PUT(V) out[(k++) * n + i] = (V)
#define PUTF(V) PUT((long long)__float_as_uint(V))
#define PUTD(V) PUT(__double_as_longlong(V))
#define FOUR(P, F, ...) P(F##_rn(__VA_ARGS__)); P(F##_rd(__VA_ARGS__)); P(F##_ru(__VA_ARGS__)); P(F##_rz(__VA_ARGS__));
    FOUR(PUTD, __dadd, a, b) FOUR(PUTD, __dsub, a, b) FOUR(PUTD, __dmul, a, b) FOUR(PUTD, __ddiv, a, b) FOUR(PUTD, __dsqrt, p) FOUR(PUTD, __drcp, a) FOUR(PUTD, __fma, a, b, c)
    FOUR(PUTF, __double2float, a) FOUR(PUT, __double2ll, v) FOUR(PUT, __double2int, v / 1099511627776.0) FOUR(PUTD, __ll2double, l) FOUR(PUTD, __ull2double, (unsigned long long)l)
#undef PUT
}
// what is expected, worked out in long steps on the CPU
static double cdf(double x) {                            // the part of x / sqrt(2) that does not fit in a double matters far out
    const double a = x * -0.70710678118654752440, e = fma(x, -0.70710678118654752440, -a) + x * 4.8336466567264567e-17;
    return 0.5 * (erfc(a) - 1.1283791670955126 * exp(-a * a) * e);
}
static double inverse(double y, bool upper) {            // erfc(z) = y, or erf(z) = y
    if (upper && y == 1) return 0;
    double z = 0;
    if (!upper) { if (fabs(y) == 1) return y * INFINITY; z = y * 0.886; for (int i = 0; i < 200; ++i) { const double r = fabs(y) < 0.5 ? erf(z) - y : (y < 0 ? 1 : -1) * (erfc(fabs(z)) - (1 - fabs(y))), d = r / (1.1283791670955126 * exp(-z * z)); z -= d / (1 + z * d); if (fabs(d) <= 1e-17 * fabs(z)) break; } return z; }
    const bool low = y > 1; const double q = low ? 2 - y : y; if (q == 0) return low ? -INFINITY : INFINITY;
    if (q > 0.5) return inverse(1 - y, false);
    z = sqrt(-log(q)); for (int i = 0; i < 200; ++i) { const double d = (erfc(z) - q) / (-1.1283791670955126 * exp(-z * z)); z -= d / (1 + z * d); if (fabs(d) <= 1e-17 * fabs(z)) break; } return low ? -z : z;
}
static double scaled(double x) {
    if (x < 20) { const double q = x * x, e = fma(x, x, -q); return exp(q) * (1 + e) * erfc(x); }
    double sum = 0;
    for (int n = 10; n > 0; --n) sum = (1 + sum) * -(2 * n - 1) / (2 * x * x);
    return 0.56418958354775628695 / x * (1 + sum);
}
template <class T> static double units(double got, double want) {
    if (got == want || (got != got && want != want)) return 0;
    if (!std::isfinite((T)want) || !std::isfinite((T)got)) return (T)want == (T)got ? 0 : 1e9;
    const T w = std::fabs((T)want);
    return fabs(got - want) / fmax((double)(std::nextafter(w, (T)INFINITY) - w), sizeof(T) == 4 ? 1.2e-38 : 5e-324);
}
template <class T> static void compare(const std::vector<T>& x, const std::vector<T>& y, const std::vector<T>& o, int n, const double* allow) {
    const char* name[NF] = {"tgamma", "tgamma, negative", "lgamma", "lgamma near 1", "lgamma near 2", "lgamma, negative", "erfinv", "erfcinv, small", "erfcinv", "erfcx", "erfcx, large", "normcdf", "normcdfinv, small", "normcdfinv", "rhypot", "norm3d", "norm4d",
        "rnorm3d", "rnorm4d", "rcbrt", "remainder", "nextafter", "logb", "ilogb", "llrint", "llround", "scalbln", "modf", "modf, whole", "sinpi", "cospi", "asinh", "acosh", "atanh"};
    const bool f = sizeof(T) == 4; const T big = f ? (T)1e30 : (T)1e300;
    for (int k = 0; k < NF; ++k) {
        double worst = 0; int at = 0;
        for (int i = 0; i < n; ++i) {
            const T a = x[i], b = y[i], u = a / 32, p = std::fabs(u), v = u * (T)0.02, g = p * (T)(f ? 34 : 170), h = p * 100, m = u * (T)0.3; const double A = a, B = b; double w = 0; T whole;
            switch (k) {
                case 0: w = tgamma((double)(T)(g + (T)0.01)); break; case 1: w = tgamma((double)(T)(a * (T)0.7)); break; case 2: w = lgamma((double)(T)(h + (T)1e-3)); break;
                case 3: w = lgamma((double)(T)(1 + v)); break; case 4: w = lgamma((double)(T)(2 + v)); break; case 5: w = lgamma((double)(T)((T)-10.5 + m)); break;
                case 6: w = inverse(u, false); break; case 8: w = inverse((T)(1 + u), true); break; case 9: w = scaled((T)(u * 8)); break; case 10: w = scaled(h); break; case 11: w = cdf((T)(u * (f ? 12 : 30))); break;
                case 7: case 12: { const T q = f ? (T)o[(size_t)0] : 0; (void)q; continue; }           // their argument is a function of its own: checked below
                case 13: w = -1.4142135623730950488 * inverse(2 * (double)p, true); break; case 14: w = 1 / hypot(A, B); break; case 15: w = sqrt(A * A + B * B + 9); break; case 16: w = hypot(hypot((double)(T)(a * big), (double)(T)(b * big)), hypot((double)(T)(big * 10), (double)(T)(big * 2))); break;
                case 17: w = 1 / sqrt(A * A + B * B + 9); break; case 18: w = 1 / sqrt(A * A + B * B + 25); break; case 19: w = 1 / cbrt(A); break; case 20: w = remainder(A, B); break; case 21: w = std::nextafter(a, b); break;
                case 22: w = logb(A); break; case 23: w = A == 0 ? -2147483648.0 : logb(A); break; case 24: w = rint(A); break; case 25: w = round(A); break; case 26: w = A * 8; break; case 27: w = std::modf(a, &whole); break; case 28: std::modf(a, &whole); w = whole; break;
                case 29: w = __sinpi(A); break; case 30: w = __cospi(A); break; case 31: w = asinh(A); break; case 32: w = acosh((double)(T)(1 + std::fabs(a))); break; case 33: w = atanh((double)(T)(u * (T)0.999)); break;
            }
            const double e = units<T>(o[(size_t)k * n + i], w);
            if (e > worst) { worst = e; at = i; }
        }
        printf("%-7s %-20s %.1f units\n", f ? "float" : "double", name[k], worst);
        CHECK(worst <= allow[k], "%s off by %.1f units at %.17g, %.17g: %.17g", name[k], worst, (double)x[at], (double)y[at], (double)o[(size_t)k * n + at]);
    }
    // inverses of very small numbers: put them back in
    for (int i = 0; i < n; ++i) {
        const double q = f ? 0 : exp(-fabs((double)x[i] / 32) * 600), z = o[(size_t)7 * n + i], c = o[(size_t)12 * n + i];
        const double lq = f ? -fabs((double)x[i] / 32) * 80 : log(q);
        if (lq > -1) continue;
        CHECK(fabs(log(erfc(z)) - lq) < (f ? 2e-5 : 1e-12) * fabs(lq), "erfcinv(exp(%.17g)) = %.17g", lq, z);
        CHECK(fabs(log(cdf(c)) - lq) < (f ? 2e-5 : 1e-12) * fabs(lq), "normcdfinv(exp(%.17g)) = %.17g", lq, c);
    }
}
int main() {
    const int n = 1 << 14;
    std::mt19937_64 r(5);
    std::uniform_real_distribution<double> any(-32, 32);
    std::vector<float> x(n), y(n);
    std::vector<double> dx(n), dy(n);
    for (int i = 0; i < n; ++i) { x[i] = (float)any(r); y[i] = (float)any(r); dx[i] = any(r); dy[i] = any(r); if (i < 65) { x[i] = dx[i] = i - 32; } }
    float *px = to_gpu(x), *py = to_gpu(y), *po = gpu<float>((size_t)NF * n);
    double *qx = to_gpu(dx), *qy = to_gpu(dy), *qo = gpu<double>((size_t)NF * n);
    floats<<<n / 128, 128>>>(px, py, po, n);
    doubles<<<n / 128, 128>>>(qx, qy, qo, n);
    //                         tgamma   lgamma            erfinv  erfcx  cdf    norms          exact
    const double allow_f[NF] = {8, 11, 6, 8, 8, 30, 5, 5, 5, 10, 10, 8, 6, 6, 5, 4, 4, 5, 5, 5, 0, 0, 0, 0, 0, 0, 0, 0, 0, 4, 4, 5, 5, 6};
    const double allow_d[NF] = {8, 10, 8, 10, 12, 60, 6, 6, 6, 10, 10, 8, 8, 8, 4, 4, 4, 5, 5, 4, 0, 0, 0, 0, 0, 0, 0, 0, 0, 3, 3, 6, 6, 6};
    compare(x, y, to_cpu(po, (size_t)NF * n), n, allow_f);
    compare(dx, dy, to_cpu(qo, (size_t)NF * n), n, allow_d);
    double* eo = gpu<double>((size_t)NE * n);
    errors<<<n / 128, 128>>>(qx, eo, n);
    std::vector<double> e = to_cpu(eo, (size_t)NE * n);
    for (int i = 0; i < n; ++i) { const double u = dx[i] / 32, w[NE] = {erf(u * 7), erfc(u * 26), erf(u * 1e-3), fdim(u, 0.25), erfc(u)}, most[NE] = {4, 10, 3, 0, 5};
        for (int k = 0; k < NE; ++k) CHECK(units<double>(e[(size_t)k * n + i], w[k]) <= most[k], "error function %d of %.17g: %.17g, expected %.17g", k, u, e[(size_t)k * n + i], w[k]); }
    std::vector<double> dz(n);
    std::vector<long long> w(n);
    for (int i = 0; i < n; ++i) {
        dx[i] = ldexp((double)(long long)r(), (int)(r() % 80) - 100); dy[i] = ldexp((double)(long long)r(), (int)(r() % 80) - 100); dz[i] = ldexp((double)(long long)r(), (int)(r() % 80) - 120); w[i] = (long long)r() >> (r() % 60);
        if (i % 7 == 0) dz[i] = -(dx[i] * dy[i]); if (i % 11 == 0) dy[i] = dx[i] * (1 + i % 3); if (i % 13 == 0) dx[i] = (double)(i + 1) * (i + 1); if (dx[i] == 0) dx[i] = 1; if (dy[i] == 0) dy[i] = 1;
    }
    const double special[] = {INFINITY, -INFINITY, NAN, 1, -1, 1.7e308, -1.7e308};
    for (int i = 0; i < 49; ++i) { dx[i] = special[i % 7]; dy[i] = special[i / 7]; dz[i] = 1; }
    long long* lo = gpu<long long>((size_t)NR * n);
    rounded<<<n / 128, 128>>>(to_gpu(dx), to_gpu(dy), to_gpu(dz), to_gpu(w), lo, n);
    std::vector<long long> l = to_cpu(lo, (size_t)NR * n);
    const int order[4] = {FE_TONEAREST, FE_DOWNWARD, FE_UPWARD, FE_TOWARDZERO};
    for (int i = 0; i < n; ++i) for (int m = 0; m < 4; ++m) {
        const volatile double p = dx[i], q = dy[i], s = dz[i], v = w[i] / 1024.0, u = v / 1099511627776.0; const volatile long long li = w[i]; const volatile unsigned long long ul = w[i];
        fesetround(order[m]);
        const volatile double d[7] = {p + q, p - q, p * q, p / q, sqrt(p < 0 ? -p : p), 1.0 / p, __builtin_fma(p, q, s)}; const volatile float f = (float)p; const volatile double a = rint(v), b = rint(u), c = (double)li, e = (double)ul;
        fesetround(FE_TONEAREST);
        for (int k = 0; k < 7; ++k) { double got; memcpy(&got, &l[(size_t)(4 * k + m) * n + i], 8); const double want = d[k]; CHECK(got == want || (got != got && want != want), "double operation %d, mode %d, of %a, %a, %a: got %a, expected %a", k, m, p, q, s, got, want); }
        float gf; memcpy(&gf, &l[(size_t)(28 + m) * n + i], 4); double gc, ge; memcpy(&gc, &l[(size_t)(40 + m) * n + i], 8); memcpy(&ge, &l[(size_t)(44 + m) * n + i], 8);
        CHECK(gf == f || (gf != gf && f != f), "__double2float, mode %d, of %a: got %a, expected %a", m, p, gf, f);
        CHECK(l[(size_t)(32 + m) * n + i] == (long long)a, "__double2ll, mode %d, of %a: got %lld", m, v, l[(size_t)(32 + m) * n + i]);
        CHECK(l[(size_t)(36 + m) * n + i] == (long long)b, "__double2int, mode %d, of %a: got %lld", m, u, l[(size_t)(36 + m) * n + i]);
        CHECK(gc == c && ge == e, "long long to double, mode %d, of %lld: got %a, %a, expected %a, %a", m, li, gc, ge, c, e);
    }
    return finish();
}
