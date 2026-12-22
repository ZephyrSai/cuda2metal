// names for pointer types, used for several kinds of memory; and names that C++ allows and Metal keeps for itself
#include <cuda_runtime.h>
#include "check.h"
typedef float* fptr; typedef const float* __restrict__ cfptr;
using row_t = float*; using crow_t = const float*;
typedef int* iptr, ival;
__device__ float total(crow_t a, int n) { float s = 0; for (int i = 0; i < n; ++i) s += a[i]; return s; }
__device__ row_t skip(row_t a, int n) { return a + n; }
__device__ void fill(row_t a, const int n, float v) { const row_t end = a + n; for (row_t p = a; p != end; ++p) *p = v; }
struct M { fptr w; int n; __device__ row_t row(int i) const { return w + i * n; } static __device__ float dot(crow_t a, crow_t b, int n) { float s = 0; for (int i = 0; i < n; ++i) s += a[i] * b[i]; return s; } };
__global__ void pointers(M m, fptr out, iptr which) {
    __shared__ float shared[8]; float mine[8]; typedef unsigned* bits; using half_row = float*;
    fptr r = m.row(1); cfptr q = m.w; row_t z = mine, s = shared; const crow_t c = shared;
    for (int i = 0; i < 8; ++i) z[i] = q[i]; fill(s, 8, 2); fill(mine + 4, 4, 1); __syncthreads();
    out[0] = M::dot(r, mine, 4); out[1] = total(shared, 8); out[2] = total(z, 8); out[3] = *skip(z, 5) + *skip(s, 2) + *skip(r, 1); out[4] = c[3];
    bits b = (bits)mine; out[5] = b[4] == 0x3f800000u; half_row h = mine + 2; out[6] = h[1]; ival k = 3; which[0] = k;
}
// names
typedef struct { int x, y, z, w, a, b, c, d; } int8; typedef unsigned char uint8; typedef signed char quad; typedef struct { float s[16]; } float16;
struct sampler { int n; }; struct texture2d_t { int q; }; struct simd { int lanes; }; struct item { int constant, half, fragment, coherent, as_type; };
struct complex { float re, im; __host__ __device__ complex(float a, float b) : re(a), im(b) {} __host__ __device__ complex operator*(const complex& o) const { return complex(re * o.re - im * o.im, re * o.im + im * o.re); } };
__device__ int constant_of(int half) { return half * 2; }
template <class T> __global__ void sized(int* o, T* p) { o[0] = sizeof(T); (void)p; }
__global__ void names(int8* a, float16* m, uint8* b, int* o) {
    a->d = a->x + 1; m->s[15] = 2; sampler s; s.n = 4; simd l; l.lanes = 32; quad e = -5; b[0] = 7; complex c = complex(1, 2) * complex(3, 4);
    int half = 3, constant = 4, fragment = 5, visible = 3, coherent = 6, thread = 7, device = 8, kernel = 9, vertex = 10, as_type = 11, select = 12, clamp = 13, length = 14;
    item i; i.constant = constant; i.half = half; i.fragment = fragment; i.coherent = coherent; i.as_type = as_type;
    o[0] = i.constant + i.half + i.fragment + i.coherent + i.as_type; o[1] = constant_of(half) + visible + thread + device + kernel + vertex + select + clamp + length; o[2] = s.n + l.lanes + e; o[3] = (int)c.re; o[4] = (int)c.im;
}
int main() {
    std::vector<float> w = {0, 1, 2, 3, 4, 5, 6, 7}; M m = {to_gpu(w), 4}; float* out = gpu<float>(8); int* which = gpu<int>(1);
    pointers<<<1, 1>>>(m, out, which); std::vector<float> h = to_cpu(out, 8);
    const float want[7] = {0 * 4 + 1 * 5 + 2 * 6 + 3 * 7, 16, 10, 1 + 2 + 5, 2, 1, 3}; for (int i = 0; i < 7; ++i) CHECK(h[i] == want[i], "pointers %d: %g, expected %g", i, h[i], want[i]); CHECK(to_cpu(which, 1)[0] == 3, "a name for int declared beside a pointer");
    int8* a = gpu<int8>(1); float16* f = gpu<float16>(1); uint8* b = gpu<uint8>(1); int* o = gpu<int>(8); names<<<1, 1>>>(a, f, b, o); std::vector<int> r = to_cpu(o, 5);
    CHECK(to_cpu(a, 1)[0].d == 1 && to_cpu(f, 1)[0].s[15] == 2 && to_cpu(b, 1)[0] == 7, "types"); CHECK(r[0] == 29 && r[1] == 82 && r[2] == 31 && r[3] == -5 && r[4] == 10, "names: %d %d %d %d %d", r[0], r[1], r[2], r[3], r[4]);
    sized<<<1, 1>>>(o, a); CHECK(to_cpu(o, 1)[0] == 32, "a template over such a type"); sized<<<1, 1>>>(o, b); CHECK(to_cpu(o, 1)[0] == 1, "and a typedef");
    return finish();
}
