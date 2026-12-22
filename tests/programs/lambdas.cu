// Lambdas written on the host and handed to kernels.
#include <cuda_runtime.h>
#include <cstdio>

template <class F> __global__ void for_each_kernel(int n, F f) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) f(i);
}
template <class F> void parallel_for(int n, F f) { for_each_kernel<<<(n + 63) / 64, 64>>>(n, f); }

template <class T, class Map, class Join> __global__ void fold(T* out, int n, Map map, Join join) {
    T s = map(0);
    for (int i = 1; i < n; ++i) s = join(s, map(i));
    if (threadIdx.x == 0) *out = s;
}

struct Image { float* p; int w, h; };
__device__ float bump(float x) { return x + 0.5f; }

template <class T, int N> void scale(T* p, int n, T k) {
    const T twice = k + k;
    parallel_for(n, [=] __device__ (int i) { T v = p[i]; for (int j = 0; j < N; ++j) v = v * twice; p[i] = v; });
}

struct Checker {
    int bad = 0;
    void operator()(const char* what, double got, double want) { if (got != want) { printf("%s: %g, expected %g\n", what, got, want); ++bad; } }
};

int main() {
    const int n = 256;
    float *a, *r;
    int* c;
    cudaMalloc(&a, n * sizeof(float));
    cudaMalloc(&r, 8 * sizeof(float));
    cudaMalloc(&c, n * sizeof(int));
    float h[n];
    int hc[n];
    Checker check;

    int offset = 3;
    parallel_for(n, [=] __device__ (int i) { a[i] = i + offset; });
    cudaMemcpy(h, a, sizeof h, cudaMemcpyDeviceToHost);
    check("captures a pointer and a number", h[255], 258);

    Image m = {a, 16, 16};
    const float gain = 2;
    parallel_for(m.h, [=] __device__ (int y) { for (int x = 0; x < m.w; ++x) m.p[y * m.w + x] = bump(m.p[y * m.w + x]) * gain; });
    cudaMemcpy(h, a, sizeof h, cudaMemcpyDeviceToHost);
    check("captures a struct", h[17], 41);

    auto count = [c, step = offset - 1] __device__ (int i) -> void { c[i] = i * step; };
    parallel_for(n, count);
    parallel_for(n, [=] __host__ __device__ (auto i) { c[i] += 1; });
    cudaMemcpy(hc, c, sizeof hc, cudaMemcpyDeviceToHost);
    check("captures by name, auto parameter", hc[100], 201);

    scale<float, 2>(a, n, 0.5f);
    scale<int, 3>(c, n, 1);
    cudaMemcpy(h, a, sizeof h, cudaMemcpyDeviceToHost);
    cudaMemcpy(hc, c, sizeof hc, cudaMemcpyDeviceToHost);
    check("inside a template, float", h[17], 41);
    check("inside a template, int", hc[100], 1608);

    fold<<<1, 4>>>(r, n, [=] __device__ (int i) { return a[i]; }, [] __device__ (float x, const float& y) { return x > y ? x : y; });
    fold<<<1, 4>>>(r + 1, 4, [=] __device__ (int i) { return (float)i; }, [] __device__ (float x, float y) { return x + y; });
    cudaMemcpy(h, r, 2 * sizeof(float), cudaMemcpyDeviceToHost);
    check("two in one launch", h[0], 517);
    check("two in one launch, others", h[1], 6);

    int table[4] = {5, 6, 7, 8};
    parallel_for(4, [=] __device__ (int i) { c[i] = table[3 - i]; });
    cudaMemcpy(hc, c, 16, cudaMemcpyDeviceToHost);
    check("captures an array", hc[0] * 1000 + hc[3], 8005);

    puts(check.bad ? "FAIL" : "PASS");
    return check.bad;
}
