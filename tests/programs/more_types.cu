// vectors of one double or long long, longer long long vectors, and conversions between double and the 16-bit types
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cstdio>
#include <cstring>
static int g_failures = 0;
#define CHECK(cond, ...) do { if (!(cond)) { if (g_failures++ < 20) { printf("FAIL line %d: ", __LINE__); printf(__VA_ARGS__); printf("\n"); } } } while (0)

struct Both { double1 d; longlong1 l; };
__global__ void vectors(const long long* a, long long* o, Both* b) {
    longlong2 x = make_longlong2(a[0], 2); longlong3 y = make_longlong3(1, a[1], 3); ulonglong3 u = make_ulonglong3(a[0], 5, 6);
    longlong4 z = make_longlong4(1, 2, 3, a[2]); ulonglong4 w = make_ulonglong4(a[3], 2, 3, 4); long4 q = make_long4(9, 8, 7, 6);
    long1 r = make_long1(11); ulong1 s = make_ulong1(12); ulonglong1 t = make_ulonglong1(13);
    o[0] = x.x + x.y; o[1] = y.y + y.z; o[2] = (long long)(u.x + u.z); o[3] = z.w + z.x; o[4] = (long long)(w.x + w.w); o[5] = q.x + q.w; o[6] = r.x + (long long)s.x + (long long)t.x;
    b->d = make_double1(b->d.x * 3.0); b->l = make_longlong1(b->l.x - 1);
}
__global__ void convert(const double* d, __half* h, __nv_bfloat16* b, double* back) { int i = threadIdx.x; h[i] = __double2half(d[i]); b[i] = __double2bfloat16(d[i]); back[i] = __half2double(h[i]); }

int main() {
    long long in[4] = {1ll << 40, -7, 1ll << 50, 3}, out[7]; Both both; both.d.x = 0.1; both.l.x = 1ll << 45;
    long long *a, *o; Both* b; cudaMalloc(&a, sizeof in); cudaMalloc(&o, sizeof out); cudaMalloc(&b, sizeof both);
    cudaMemcpy(a, in, sizeof in, cudaMemcpyHostToDevice); cudaMemcpy(b, &both, sizeof both, cudaMemcpyHostToDevice);
    vectors<<<1, 1>>>(a, o, b);
    cudaMemcpy(out, o, sizeof out, cudaMemcpyDeviceToHost); cudaMemcpy(&both, b, sizeof both, cudaMemcpyDeviceToHost);
    const long long want[7] = {(1ll << 40) + 2, -4, (1ll << 40) + 6, (1ll << 50) + 1, 7, 15, 36};
    for (int i = 0; i < 7; ++i) CHECK(out[i] == want[i], "%d: %lld, not %lld", i, out[i], want[i]);
    CHECK(both.d.x == 0.1 * 3.0 && both.l.x == (1ll << 45) - 1, "%.17g %lld", both.d.x, both.l.x);

    // 1 + 2^-11 lies between two halves and goes to the even one; the tiniest bit more, too small for a float, goes up
    const double e = 1.0 / 2048, tiny = 1e-12, f = 1.0 / 256;
    const double d[8] = {1 + e, 1 + e + tiny, 1 + 3 * e, 1 + 3 * e - tiny, 1 + f, 1 + f + tiny, -(1 + f + tiny), 1e300};
    const unsigned short wh[8] = {0x3c00, 0x3c01, 0x3c02, 0x3c01, 0x3c04, 0x3c04, 0xbc04, 0x7c00}, wb[8] = {0x3f80, 0x3f80, 0x3f80, 0x3f80, 0x3f80, 0x3f81, 0xbf81, 0x7f80};
    double *dd, *back, hb[8]; __half* h; __nv_bfloat16* bf; unsigned short hh[8], hf[8];
    cudaMalloc(&dd, sizeof d); cudaMalloc(&back, sizeof d); cudaMalloc(&h, 16); cudaMalloc(&bf, 16); cudaMemcpy(dd, d, sizeof d, cudaMemcpyHostToDevice);
    convert<<<1, 8>>>(dd, h, bf, back);
    cudaMemcpy(hh, h, 16, cudaMemcpyDeviceToHost); cudaMemcpy(hf, bf, 16, cudaMemcpyDeviceToHost); cudaMemcpy(hb, back, sizeof hb, cudaMemcpyDeviceToHost);
    for (int i = 0; i < 8; ++i) {
        __half x = __double2half(d[i]); __nv_bfloat16 y = __double2bfloat16(d[i]); unsigned short xh, yb; memcpy(&xh, &x, 2); memcpy(&yb, &y, 2);
        CHECK(hh[i] == wh[i], "half %d: %04x, not %04x", i, hh[i], wh[i]); CHECK(hf[i] == wb[i], "bfloat16 %d: %04x, not %04x", i, hf[i], wb[i]);
        CHECK(xh == wh[i], "host half %d: %04x, not %04x", i, xh, wh[i]); CHECK(yb == wb[i], "host bfloat16 %d: %04x, not %04x", i, yb, wb[i]);
    }
    CHECK(hb[1] == 1 + 1.0 / 1024, "%g", hb[1]);
    CHECK(cudaGetLastError() == cudaSuccess, "launch");
    printf(g_failures ? "FAIL (%d)\n" : "PASS\n", g_failures); return g_failures != 0;
}
