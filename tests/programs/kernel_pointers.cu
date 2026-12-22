// kernels launched through pointers: variables, tables, parameters, members, templates
#include <cuda_runtime.h>
#include "check.h"
__global__ void up(float* __restrict__ a, const float* __restrict__ b, int n) { if ((int)threadIdx.x < n) a[threadIdx.x] = b[threadIdx.x] + 1; }
__global__ void down(float* __restrict__ a, const float* __restrict__ b, int n) { if ((int)threadIdx.x < n) a[threadIdx.x] = b[threadIdx.x] - 1; }
template <int K> __global__ void times(float* a, const float* b, int n) { if ((int)threadIdx.x < n) a[threadIdx.x] = b[threadIdx.x] * K; }
__global__ void both(float* a, float v) { a[threadIdx.x] = v; }
__global__ void both(int* a, int v) { a[threadIdx.x] = v; }
typedef void (*Work)(float*, const float*, int);
struct Step { const char* name; Work run; };
static const Step steps[] = {{"up", up}, {"down", &down}, {"twice", times<2>}};
static void go(void (*f)(float*, const float*, int), float* a, const float* b, int threads) { f<<<1, threads>>>(a, b, threads); }
template <class F> static void any(F f, float* a, const float* b) { f<<<dim3(1), dim3(8)>>>(a, b, 8); }
template <void (*F)(float*, const float*, int)> static void fixed(float* a, const float* b) { F<<<1, 8>>>(a, b, 8); }
class Runner { Work w; public: Runner(Work f) : w(f) {} void operator()(float* a, const float* b) { w<<<1, 8, 0, 0>>>(a, b, 8); (*w)<<<1, 4>>>(a, b, 4); } };
#define LAUNCH(F, ...) F<<<1, 8>>>(__VA_ARGS__)
int main() {
    std::vector<float> h = {0, 1, 2, 3, 4, 5, 6, 7}; float *b = to_gpu(h), *a = gpu<float>(8);
    void (*p)(float*, const float*, int) = up; p<<<1, 8>>>(a, b, 8); CHECK(to_cpu(a, 8)[7] == 8, "variable: %g", to_cpu(a, 8)[7]);
    p = &down; p<<<1, 8>>>(a, b, 8); CHECK(to_cpu(a, 8)[7] == 6, "assigned: %g", to_cpu(a, 8)[7]); const Work same = down; CHECK(p == same && p != (Work)up, "comparing");
    const float want[3] = {8, 6, 14}; for (int i = 0; i < 3; ++i) { steps[i].run<<<1, 8>>>(a, b, 8); CHECK(to_cpu(a, 8)[7] == want[i], "table, %s: %g", steps[i].name, to_cpu(a, 8)[7]); }
    go(up, a, b, 8); CHECK(to_cpu(a, 8)[7] == 8, "parameter"); go(times<3>, a, b, 8); CHECK(to_cpu(a, 8)[7] == 21, "template kernel"); any(down, a, b); CHECK(to_cpu(a, 8)[7] == 6, "deduced"); fixed<up>(a, b); CHECK(to_cpu(a, 8)[7] == 8, "template argument");
    Runner run(times<5>); run(a, b); CHECK(to_cpu(a, 8)[7] == 35 && to_cpu(a, 8)[3] == 15, "member"); LAUNCH(p, a, b, 8); CHECK(to_cpu(a, 8)[7] == 6, "in a macro"); LAUNCH(up, a, b, 8); CHECK(to_cpu(a, 8)[7] == 8, "in a macro, by name");
    void (*ints)(int*, int) = both; int* n = gpu<int>(8); ints<<<1, 8>>>(n, 5); CHECK(to_cpu(n, 8)[7] == 5, "one of two with the same name"); int k = 0; (k ? up : down)<<<1, 8>>>(a, b, 8); CHECK(to_cpu(a, 8)[7] == 6, "chosen on the spot");
    float *pa = a, *pb = b; int eight = 8; void* args[] = {&pa, &pb, &eight}; OK(cudaLaunchKernel((const void*)up, dim3(1), dim3(8), args, 0, 0)); CHECK(to_cpu(a, 8)[7] == 8, "cudaLaunchKernel"); OK(cudaLaunchKernel((const void*)p, dim3(1), dim3(8), args, 0, 0)); CHECK(to_cpu(a, 8)[7] == 6, "cudaLaunchKernel with a variable");
    return finish();
}
