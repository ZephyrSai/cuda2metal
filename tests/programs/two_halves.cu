// functions that do one thing on the GPU and another on the host
#include <cuda_runtime.h>
#include "check.h"
template <class T> __host__ __device__ T where() {
#ifdef __CUDA_ARCH__
    return (T)threadIdx.x + blockIdx.x * blockDim.x;
#else
    return (T)-1;
#endif
}
__host__ __device__ inline int bits(unsigned x) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 200
    return __popc(x) + 1000;
#else
    int n = 0; for (; x; x &= x - 1) ++n; return n;
#endif
}
struct Point { int v; __host__ __device__ Point() : v(3) {
#ifndef __CUDA_ARCH__
        v = 4;
#endif
    } __host__ __device__ int side() const { int r = v;
#ifdef __CUDA_ARCH__
        r += 10;
#endif
        return r; } };
__global__ void k(int* a) { const int i = blockIdx.x * blockDim.x + threadIdx.x; Point p; a[i] = where<int>() + bits(i) * 10 + p.side() * 100000; }
int main() {
    int* a = gpu<int>(16); k<<<2, 8>>>(a); std::vector<int> h = to_cpu(a, 16);
    for (int i = 0; i < 16; ++i) CHECK(h[i] == i + (__builtin_popcount(i) + 1000) * 10 + 1300000, "GPU half %d: %d", i, h[i]);
    CHECK(where<int>() == -1 && bits(7) == 3 && Point().side() == 4, "host half: %d %d %d", where<int>(), bits(7), Point().side());
    return finish();
}
