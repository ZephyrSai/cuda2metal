// double on the GPU against double on the CPU: arithmetic must match bit for bit, functions within a few units
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>
#include <cuda_runtime.h>

__global__ void arithmetic(const double* a, const double* b, const double* c, double* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    out[i] = a[i] + b[i];
    out[i + n] = a[i] - b[i];
    out[i + 2 * n] = a[i] * b[i];
    out[i + 3 * n] = a[i] / b[i];
    out[i + 4 * n] = sqrt(fabs(a[i]));
    out[i + 5 * n] = fma(a[i], b[i], c[i]);
    out[i + 6 * n] = (float)a[i];
    out[i + 7 * n] = (a[i] < b[i]) + 2 * (a[i] == b[i]) + 4 * (a[i] >= c[i]);
    out[i + 8 * n] = floor(a[i]) + ceil(b[i]);
    out[i + 9 * n] = (long long)(a[i] * 0.25);
    out[i + 10 * n] = fmod(a[i], b[i]);
    out[i + 11 * n] = rint(a[i]) - 0.1;
}
__global__ void functions(const double* x, const double* y, double* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    double v = x[i], w = y[i];
    out[i] = exp(v);
    out[i + n] = log(w);
    out[i + 2 * n] = sin(v);
    out[i + 3 * n] = cos(v);
    out[i + 4 * n] = pow(w, v * 0.1);
    out[i + 5 * n] = atan2(v, w);
    out[i + 6 * n] = tanh(v * 0.1);
    out[i + 7 * n] = cbrt(v);
    out[i + 8 * n] = log10(w);
    out[i + 9 * n] = tan(v * 0.05);
    out[i + 10 * n] = exp2(v);
    out[i + 11 * n] = asin(v * 0.04) + acos(v * 0.04);
}
static uint64_t bits(double x) { uint64_t u; memcpy(&u, &x, 8); return u; }
static bool same(double a, double b) { return bits(a) == bits(b) || (a != a && b != b); }
static double ulps(double got, double want) {
    if (same(got, want)) return 0;
    if (!std::isfinite(want) || !std::isfinite(got)) return 1e30;
    return fabs(got - want) / (std::nextafter(fabs(want), INFINITY) - fabs(want));
}

int main() {
    const int n = 1 << 18;
    std::mt19937_64 r(7);
    std::vector<double> a(n), b(n), c(n), out(12 * n);
    const double odd[] = {0.0, -0.0, 1.0, -1.0, INFINITY, -INFINITY, NAN, 5e-324, 2.2250738585072014e-308, 1.7976931348623157e308, 0.5, 3.0};
    double *da, *db, *dc, *dout;
    cudaMalloc(&da, n * 8); cudaMalloc(&db, n * 8); cudaMalloc(&dc, n * 8); cudaMalloc(&dout, 12 * n * 8);
    const char* names[] = {"add", "sub", "mul", "div", "sqrt", "fma", "to float", "compare", "floor+ceil", "to int", "fmod", "rint"};
    long wrong[12] = {};
    for (int round = 0; round < 12; ++round) {
        for (int i = 0; i < n; ++i) {
            uint64_t u = r(), v = r(), w = r();
            if (round % 3 == 1) {       // nearby exponents, so additions cancel
                u = (u & ~(0x7ffull << 52)) | (1023ull + u % 4) << 52; v = (v & ~(0x7ffull << 52)) | (1023ull + v % 4) << 52; w = (w & ~(0x7ffull << 52)) | (1023ull + w % 8) << 52;
            } else if (round % 3 == 2) { // few significant bits, so halfway cases are common
                u &= ~0ull << 30 | 1; v &= ~0ull << 30; w &= ~0ull << 40;
                u = (u & ~(0x7ffull << 52)) | (990ull + u % 70) << 52; v = (v & ~(0x7ffull << 52)) | (990ull + (v >> 33) % 70) << 52; w = (w & ~(0x7ffull << 52)) | (990ull + (w >> 43) % 70) << 52;
            }
            memcpy(&a[i], &u, 8); memcpy(&b[i], &v, 8); memcpy(&c[i], &w, 8);
            if (i < 144) { a[i] = odd[i / 12]; b[i] = odd[i % 12]; c[i] = odd[(i * 7) % 12]; }
            if (i >= 144 && i < 400) { a[i] = ldexp((double)(u >> 12), -1074 - (int)(u % 40)); b[i] = ldexp((double)(v >> 12), -60 + (int)(v % 50)); }   // subnormals
        }
        cudaMemcpy(da, a.data(), n * 8, cudaMemcpyHostToDevice); cudaMemcpy(db, b.data(), n * 8, cudaMemcpyHostToDevice); cudaMemcpy(dc, c.data(), n * 8, cudaMemcpyHostToDevice);
        arithmetic<<<(n + 255) / 256, 256>>>(da, db, dc, dout, n);
        if (cudaError_t e = cudaDeviceSynchronize()) { printf("FAIL: %s\n", cudaGetErrorString(e)); return 1; }
        if (cudaError_t e = cudaGetLastError()) { printf("FAIL: %s\n", cudaGetErrorString(e)); return 1; }
        cudaMemcpy(out.data(), dout, 12 * n * 8, cudaMemcpyDeviceToHost);
        for (int i = 0; i < n; ++i) {
            const double x = a[i], y = b[i], z = c[i], q = x * 0.25;
            const double want[12] = {x + y, x - y, x * y, x / y, sqrt(fabs(x)), std::fma(x, y, z), (double)(float)x, (double)((x < y) + 2 * (x == y) + 4 * (x >= z)), floor(x) + ceil(y),
                                     fabs(q) < 9e18 ? (double)(long long)q : 0, std::fmod(x, y), std::rint(x) - 0.1};
            for (int k = 0; k < 12; ++k) {
                if (k == 9 && !(fabs(q) < 9e18)) continue;       // out of range is undefined in C
                if (!same(out[i + (size_t)k * n], want[k]) && wrong[k]++ < 2) printf("  %s(%a, %a, %a) = %a, expected %a\n", names[k], x, y, z, out[i + (size_t)k * n], want[k]);
            }
        }
    }
    long total = 0;
    for (int k = 0; k < 12; ++k) { printf("%-11s %ld wrong of %d\n", names[k], wrong[k], 12 * n); total += wrong[k]; }

    const char* fn[] = {"exp", "log", "sin", "cos", "pow", "atan2", "tanh", "cbrt", "log10", "tan", "exp2", "asin+acos"};
    std::uniform_real_distribution<double> ux(-25, 25), uy(-30, 30);
    for (int i = 0; i < n; ++i) { a[i] = ux(r); b[i] = exp(uy(r)); if (i < 1000) b[i] = 1 + (i - 500) * 1e-9; }
    cudaMemcpy(da, a.data(), n * 8, cudaMemcpyHostToDevice); cudaMemcpy(db, b.data(), n * 8, cudaMemcpyHostToDevice);
    functions<<<(n + 255) / 256, 256>>>(da, db, dout, n);
    cudaMemcpy(out.data(), dout, 12 * n * 8, cudaMemcpyDeviceToHost);
    double worst[12] = {};
    for (int i = 0; i < n; ++i) {
        const double v = a[i], w = b[i];
        const double want[12] = {exp(v), log(w), sin(v), cos(v), pow(w, v * 0.1), atan2(v, w), tanh(v * 0.1), cbrt(v), log10(w), tan(v * 0.05), exp2(v), asin(v * 0.04) + acos(v * 0.04)};
        for (int k = 0; k < 12; ++k) worst[k] = fmax(worst[k], ulps(out[i + (size_t)k * n], want[k]));
    }
    for (int k = 0; k < 12; ++k) { printf("%-11s within %.1f units\n", fn[k], worst[k]); if (worst[k] > 8) total++; }
    printf(total ? "FAIL\n" : "PASS\n");
    return total != 0;
}
