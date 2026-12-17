// complete algorithms of the kind people actually port, each against a plain CPU version
#include <cuda_runtime.h>
#include <algorithm>
#include <numeric>
#include "check.h"
#define DT 0.1
#define TWO_PI (2.0 * M_PI)
const double kGrowth = 1.0 / 3.0;
__device__ double decay(double rate, int steps) { double v = 1; for (int i = 0; i < steps; ++i) v -= rate * DT * v; return v; }
__global__ void constants(double* out, int* rounded) { out[0] = decay(0.7, 5); out[1] = TWO_PI * kGrowth; out[2] = sin(0.1) + M_E; rounded[0] = (int)(threadIdx.x + 0.5 + 1.0); }

template <typename T> __global__ void reduce(const T* in, T* out, int n) {              // tree reduction in shared memory
    __shared__ T s[256];
    T sum = 0;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) sum += in[i];
    s[threadIdx.x] = sum;
    __syncthreads();
    for (int half = blockDim.x / 2; half > 0; half >>= 1) { if (threadIdx.x < half) s[threadIdx.x] += s[threadIdx.x + half]; __syncthreads(); }
    if (threadIdx.x == 0) atomicAdd(out, s[0]);
}
__global__ void scan_block(const int* in, int* out, int* sums) {                         // work-efficient prefix sum
    __shared__ int t[512];
    const int n = 2 * blockDim.x, i = threadIdx.x, base = blockIdx.x * n;
    t[2 * i] = in[base + 2 * i]; t[2 * i + 1] = in[base + 2 * i + 1];
    int offset = 1;
    for (int d = n >> 1; d > 0; d >>= 1) { __syncthreads(); if (i < d) { int a = offset * (2 * i + 1) - 1, b = offset * (2 * i + 2) - 1; t[b] += t[a]; } offset *= 2; }
    __syncthreads();
    if (i == 0) { sums[blockIdx.x] = t[n - 1]; t[n - 1] = 0; }
    for (int d = 1; d < n; d *= 2) { offset >>= 1; __syncthreads(); if (i < d) { int a = offset * (2 * i + 1) - 1, b = offset * (2 * i + 2) - 1; int x = t[a]; t[a] = t[b]; t[b] += x; } }
    __syncthreads();
    out[base + 2 * i] = t[2 * i]; out[base + 2 * i + 1] = t[2 * i + 1];
}
__global__ void add_sums(int* data, const int* sums, int per) { data[blockIdx.x * blockDim.x + threadIdx.x] += sums[(blockIdx.x * blockDim.x + threadIdx.x) / per]; }
__global__ void histogram(const unsigned char* d, unsigned* bins, int n) { for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x) atomicAdd(&bins[d[i]], 1); }
__global__ void matmul(const float* a, const float* b, float* c, int n) {                // tiles in shared memory
    __shared__ float ta[16][16], tb[16][16];
    int tx = threadIdx.x, ty = threadIdx.y, row = blockIdx.y * 16 + ty, col = blockIdx.x * 16 + tx;
    float sum = 0;
    for (int k = 0; k < n / 16; ++k) {
        ta[ty][tx] = a[row * n + k * 16 + tx]; tb[ty][tx] = b[(k * 16 + ty) * n + col];
        __syncthreads();
        #pragma unroll
        for (int j = 0; j < 16; ++j) sum += ta[ty][j] * tb[j][tx];
        __syncthreads();
    }
    c[row * n + col] = sum;
}
__global__ void nbody(const float4* pos, float4* acc, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x; float4 p = pos[i]; float3 a = make_float3(0, 0, 0);
    for (int j = 0; j < n; ++j) { float3 r = make_float3(pos[j].x - p.x, pos[j].y - p.y, pos[j].z - p.z); float d2 = r.x * r.x + r.y * r.y + r.z * r.z + 0.01f; float inv = rsqrtf(d2); float s = pos[j].w * inv * inv * inv; a.x += r.x * s; a.y += r.y * s; a.z += r.z * s; }
    acc[i] = make_float4(a.x, a.y, a.z, 0);
}
__global__ void heat(const float* in, float* out, int w, int h) {
    int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y; if (x >= w || y >= h) return;
    float c = in[y * w + x]; if (x == 0 || y == 0 || x == w - 1 || y == h - 1) { out[y * w + x] = c; return; }
    out[y * w + x] = c + 0.2f * (in[y * w + x - 1] + in[y * w + x + 1] + in[(y - 1) * w + x] + in[(y + 1) * w + x] - 4 * c);
}
__global__ void bitonic(int* v, int j, int k, int n) { int i = blockIdx.x * blockDim.x + threadIdx.x; int l = i ^ j; if (l > i && l < n) { bool up = (i & k) == 0; if (up == (v[i] > v[l])) { int t = v[i]; v[i] = v[l]; v[l] = t; } } }
__global__ void mandel(int* out, int w) { int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y; float cr = -2 + 3.0f * x / w, ci = -1.5f + 3.0f * y / w, r = 0, i = 0; int k = 0; while (k < 200 && r * r + i * i < 4) { float t = r * r - i * i + cr; i = 2 * r * i + ci; r = t; ++k; } out[y * w + x] = k; }

int main() {
    double* dk = gpu<double>(3); int* dr = gpu<int>(1); constants<<<1, 1>>>(dk, dr); std::vector<double> k = to_cpu(dk, 3);
    double v = 1; for (int i = 0; i < 5; ++i) v -= 0.7 * 0.1 * v; CHECK(fabs(k[0] - v) < 4e-16, "decay %.17g, expected %.17g", k[0], v); CHECK(fabs(k[1] - 2 * M_PI / 3) < 1e-15, "2 pi / 3 = %.17g", k[1]); CHECK(fabs(k[2] - (sin(0.1) + M_E)) < 2e-15, "constants %.17g", k[2]); CHECK(to_cpu(dr, 1)[0] == 1, "rounding");
    const int n = 1 << 16; std::vector<int> a(n); for (int i = 0; i < n; ++i) a[i] = (i * 7919) % 1000;
    int *da = to_gpu(a), *sum = gpu<int>(1); reduce<<<8, 256>>>(da, sum, n); CHECK(to_cpu(sum, 1)[0] == std::accumulate(a.begin(), a.end(), 0), "reduce %d", to_cpu(sum, 1)[0]);
    std::vector<float> fa(a.begin(), a.end()); float *dfa = to_gpu(fa), *fsum = gpu<float>(1); reduce<<<8, 256>>>(dfa, fsum, n); CHECK(to_cpu(fsum, 1)[0] == std::accumulate(a.begin(), a.end(), 0), "float reduce %g", to_cpu(fsum, 1)[0]);
    int *ds = gpu<int>(n), *d1 = gpu<int>(512), *d2 = gpu<int>(512), *d3 = gpu<int>(512); scan_block<<<n / 512, 256>>>(da, ds, d1); scan_block<<<1, 256>>>(d1, d2, d3); add_sums<<<n / 256, 256>>>(ds, d2, 512);
    std::vector<int> s = to_cpu(ds, n), want(n); std::exclusive_scan(a.begin(), a.end(), want.begin(), 0); CHECK(s == want, "prefix sum");
    std::vector<unsigned char> bytes(n); std::vector<unsigned> bins(256, 0); for (int i = 0; i < n; ++i) { bytes[i] = a[i] * 31 >> 3; bins[bytes[i]]++; }
    unsigned char* db = to_gpu(bytes); unsigned* dh = gpu<unsigned>(256); histogram<<<16, 256>>>(db, dh, n); CHECK(to_cpu(dh, 256) == bins, "histogram");
    const int m = 128; std::vector<float> A(m * m), B(m * m), C(m * m, 0); for (int i = 0; i < m * m; ++i) { A[i] = i % 13 - 6; B[i] = i % 11 - 5; } for (int i = 0; i < m; ++i) for (int q = 0; q < m; ++q) for (int j = 0; j < m; ++j) C[i * m + j] += A[i * m + q] * B[q * m + j];
    float *dA = to_gpu(A), *dB = to_gpu(B), *dC = gpu<float>(m * m); matmul<<<dim3(m / 16, m / 16), dim3(16, 16)>>>(dA, dB, dC, m); CHECK(to_cpu(dC, m * m) == C, "matrix product");
    const int bodies = 1024; std::vector<float4> pos(bodies); for (int i = 0; i < bodies; ++i) pos[i] = make_float4(sinf(i), cosf(i * 1.7f), sinf(i * 0.3f), 1 + i % 3); float4 *dp = to_gpu(pos), *dacc = gpu<float4>(bodies); nbody<<<bodies / 128, 128>>>(dp, dacc, bodies); std::vector<float4> acc = to_cpu(dacc, bodies);
    for (int i = 0; i < bodies; i += 17) { double x = 0, size = 0; for (int j = 0; j < bodies; ++j) { double rx = (double)pos[j].x - pos[i].x, ry = (double)pos[j].y - pos[i].y, rz = (double)pos[j].z - pos[i].z, d = rx * rx + ry * ry + rz * rz + 0.01; x += rx * pos[j].w / (d * sqrt(d)); size += fabs(rx) * pos[j].w / (d * sqrt(d)); } CHECK(fabs(acc[i].x - x) < 2e-6 * size, "n-body %d: %g, expected %g", i, acc[i].x, x); }
    const int w = 200, h = 100; std::vector<float> g(w * h), g2; for (int i = 0; i < w * h; ++i) g[i] = i % 97; g2 = g; float *h0 = to_gpu(g), *h1 = gpu<float>(w * h); for (int t = 0; t < 50; ++t) { heat<<<dim3(w / 16 + 1, h / 8 + 1), dim3(16, 8)>>>(h0, h1, w, h); std::swap(h0, h1); for (int y = 1; y < h - 1; ++y) for (int x = 1; x < w - 1; ++x) g2[y * w + x] = g[y * w + x] + 0.2f * (g[y * w + x - 1] + g[y * w + x + 1] + g[(y - 1) * w + x] + g[(y + 1) * w + x] - 4 * g[y * w + x]); std::swap(g, g2); }
    std::vector<float> got = to_cpu(h0, w * h); double worst = 0; for (int i = 0; i < w * h; ++i) worst = fmax(worst, fabs(got[i] - g[i])); CHECK(worst < 1e-4, "heat equation off by %g", worst);
    std::vector<int> r(1 << 12); for (int i = 0; i < (int)r.size(); ++i) r[i] = (int)(i * 2654435761u >> 4); int* dv = to_gpu(r); for (int kk = 2; kk <= (int)r.size(); kk <<= 1) for (int j = kk >> 1; j > 0; j >>= 1) bitonic<<<(int)r.size() / 256, 256>>>(dv, j, kk, (int)r.size()); std::sort(r.begin(), r.end()); CHECK(to_cpu(dv, r.size()) == r, "bitonic sort");
    int* dm = gpu<int>(256 * 256); mandel<<<dim3(16, 16), dim3(16, 16)>>>(dm, 256); std::vector<int> z = to_cpu(dm, 256 * 256); int differ = 0; for (int y = 0; y < 256; ++y) for (int x = 0; x < 256; ++x) { float cr = -2 + 3.0f * x / 256, ci = -1.5f + 3.0f * y / 256, a1 = 0, b1 = 0; int q = 0; while (q < 200 && a1 * a1 + b1 * b1 < 4) { float t = a1 * a1 - b1 * b1 + cr; b1 = 2 * a1 * b1 + ci; a1 = t; ++q; } differ += q != z[y * 256 + x]; } CHECK(differ < 256 * 256 / 50, "mandelbrot: %d pixels differ", differ);   // chaotic at the edge
    return finish();
}
