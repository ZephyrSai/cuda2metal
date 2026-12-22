// functions as values: template arguments, parameters, members, tables, and a choice made at run time
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
static int g_failures = 0;
#define CHECK(cond, ...) do { if (!(cond)) { if (g_failures++ < 20) { printf("FAIL line %d: ", __LINE__); printf(__VA_ARGS__); printf("\n"); } } } while (0)

__host__ __device__ int twice(int x) { return 2 * x; }
__host__ __device__ inline int square(int x) { return x * x; }
__host__ __device__ int digits(int x) { int n = 0; while (x) { x /= 10; ++n; } return n; }
__host__ __device__ float mix(float x) { return x * 0.5f + 1.0f; }            // Metal has a mix of its own
template <class T> __host__ __device__ T half(T x) { return x / 2; }
struct Tools { __host__ __device__ static int next(int x) { return x + 1; } };

typedef int (*unary)(int);
struct Step { unary f; int times; };
template <int (*F)(int)> __host__ __device__ int apply_twice(int x) { return F(F(x)); }
template <unary F, unary G> struct Chain { __host__ __device__ int operator()(int x) const { return G(F(x)); } };
template <class F> __host__ __device__ int apply(F f, int x) { return f(x); }
__host__ __device__ int call(int (*f)(int), int x) { return f(x) + (*f)(x); }
__host__ __device__ unary pick(int i) { return i % 3 == 0 ? twice : i % 3 == 1 ? &square : digits; }

__host__ __device__ void all(int i, int* o, float* p) {
    unary table[4] = {twice, square, digits, half<int>};
    Step s = {square, 2};
    unary q = i & 1 ? twice : digits;
    o[0] = apply_twice<twice>(i) + apply_twice<&square>(i);
    o[1] = apply(square, i) + apply(&digits, i * 100) + apply(Tools::next, i);
    o[2] = call(twice, i) + call(half<int>, i);
    o[3] = table[i & 3](i) + pick(i)(i + 3);
    o[4] = s.f(i) * s.times + q(i);
    o[5] = Chain<twice, square>()(i);
    if (pick(i) == twice) o[5] += 1000;
    float (*r)(float) = mix; p[0] = r(i);
}
__global__ void k(int* o, float* p) { int i = blockIdx.x * blockDim.x + threadIdx.x; all(i, o + 6 * i, p + i); }

int main() {
    const int n = 256; int* o; float* p; cudaMalloc(&o, n * 24); cudaMalloc(&p, n * 4);
    k<<<4, 64>>>(o, p);
    static int h[n * 6]; static float f[n]; cudaMemcpy(h, o, n * 24, cudaMemcpyDeviceToHost); cudaMemcpy(f, p, n * 4, cudaMemcpyDeviceToHost);
    CHECK(cudaGetLastError() == cudaSuccess, "launch");
    for (int i = 0; i < n; ++i) {
        int w[6]; float v; all(i, w, &v);
        for (int j = 0; j < 6; ++j) CHECK(h[i * 6 + j] == w[j], "%d, %d: %d, not %d", i, j, h[i * 6 + j], w[j]);
        CHECK(f[i] == v, "%d: %g, not %g", i, f[i], v);
    }
    printf(g_failures ? "FAIL (%d)\n" : "PASS\n", g_failures); return g_failures != 0;
}
