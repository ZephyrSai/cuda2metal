// names brought in with `using`, casts to references, and functions that do one thing on the GPU and another on the host
#include <cuda_runtime.h>
#include "check.h"
namespace a { enum Kind { Small = 3, Large = 4 }; __device__ int twice(int x) { return 2 * x; } struct P { int v; }; }
namespace b { using a::Kind; using a::Large; using a::twice; using namespace a; __device__ int f(int x) { Kind k = Large; P p; p.v = twice(x); return p.v + k * 100 + Small * 1000; } }
using b::f;
namespace views { template <class T> struct View { T* p; int n; __device__ T& at(int i) { return p[i % n]; } }; }
namespace mine { using views::View; template <class T> __device__ int total(View<T> v) { int s = 0; for (int i = 0; i < v.n; ++i) s += v.at(i); return s; } }
using mine::total; using views::View;
__host__ __device__ int next(int* p) {
#ifdef __CUDA_ARCH__
    return atomicAdd(p, 1);
#else
    return (*p)++;
#endif
}
struct Bits { unsigned u; }; struct Real { float f; };
__device__ int bump(int& x) { return ++x; }
__global__ void casts(const int* in, int* out) {
    int i = threadIdx.x, mine = in[i];
    __shared__ int box[32]; box[i] = in[i];
    out[i] = bump(const_cast<int&>(static_cast<const int&>(mine))) + bump(const_cast<int&>(in[i + 32])) * 100 + bump((int&)box[i]) * 10000;
    out[i + 32] = reinterpret_cast<Bits&>(out[i + 64]).u == 0x3f800000u + (unsigned)i;
}
__global__ void k(const int* in, int* out, int* counter) {
    __shared__ int box[32];
    box[threadIdx.x] = f(in[threadIdx.x]);
    __syncthreads();
    View<const int> v = {in, 32}; View<int> w; w.p = box; w.n = 32;      // one points to GPU memory, the other to shared memory
    if (threadIdx.x == 0) { out[0] = total(v); out[1] = total(w); }
    next(counter);
}
int main() {
    std::vector<int> in(32); for (int i = 0; i < 32; ++i) in[i] = i * i;
    int* out = gpu<int>(2); int* counter = gpu<int>(1);
    k<<<1, 32>>>(to_gpu(in), out, counter);
    std::vector<int> o = to_cpu(out, 2); int plain = 0, twice = 0, mine = 7;
    for (int x : in) { plain += x; twice += 2 * x + 3400; }
    CHECK(o[0] == plain && o[1] == twice, "%d and %d, expected %d and %d", o[0], o[1], plain, twice);
    CHECK(to_cpu(counter, 1)[0] == 32 && next(&mine) == 7 && mine == 8, "counted %d, host %d", to_cpu(counter, 1)[0], mine);
    std::vector<int> c(96); std::vector<int> small(64); for (int i = 0; i < 32; ++i) { small[i] = i; small[i + 32] = 2 * i; c[i + 64] = 0x3f800000 + i; }
    int* cs = to_gpu(c); casts<<<1, 32>>>(to_gpu(small), cs); c = to_cpu(cs, 96);
    for (int i = 0; i < 32; ++i) CHECK(c[i] == i + 1 + (2 * i + 1) * 100 + (i + 1) * 10000 && c[i + 32] == 1, "casts %d: %d %d", i, c[i], c[i + 32]);
    return finish();
}
