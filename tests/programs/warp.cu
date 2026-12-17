// warp shuffles and votes, including segment widths below 32 and partners that do not exist
#include <cuda_runtime.h>
#include "check.h"
__global__ void shuffles(const int* in, int* out, long long* wide, double* d) {
    int me = blockIdx.x * blockDim.x + threadIdx.x, v = in[me], k = 0;
    int n = gridDim.x * blockDim.x;
    out[(k++) * n + me] = __shfl_down_sync(0xffffffff, v, 1);
    out[(k++) * n + me] = __shfl_up_sync(0xffffffff, v, 3);
    out[(k++) * n + me] = __shfl_xor_sync(0xffffffff, v, 5);
    out[(k++) * n + me] = __shfl_sync(0xffffffff, v, 7);
    out[(k++) * n + me] = __shfl_down_sync(0xffffffff, v, 2, 8);
    out[(k++) * n + me] = __shfl_up_sync(0xffffffff, v, 2, 8);
    out[(k++) * n + me] = __shfl_sync(0xffffffff, v, 3, 16);
    out[(k++) * n + me] = __ballot_sync(0xffffffff, v % 3 == 0);
    out[(k++) * n + me] = __any_sync(0xffffffff, v == 70) * 2 + __all_sync(0xffffffff, v >= 0);
    int sum = v;                                        // the classic warp reduction
    for (int s = 16; s; s >>= 1) sum += __shfl_xor_sync(0xffffffff, sum, s);
    out[(k++) * n + me] = sum;
    out[(k++) * n + me] = __match_any_sync(0xffffffff, v / 10);
    if (threadIdx.x % 2) out[k * n + me] = __activemask(); else out[k * n + me] = -1;
    wide[me] = __shfl_down_sync(0xffffffff, (long long)v << 35, 4);
    d[me] = __shfl_xor_sync(0xffffffff, v * 0.5, 1);
}
int main() {
    const int n = 4 * 64, ops = 12;
    std::vector<int> in(n); for (int i = 0; i < n; ++i) in[i] = i * 7 % 101;
    int *din = to_gpu(in), *dout = gpu<int>(ops * n); long long* dw = gpu<long long>(n); double* dd = gpu<double>(n);
    shuffles<<<4, 64>>>(din, dout, dw, dd);
    std::vector<int> o = to_cpu(dout, ops * n); std::vector<long long> w = to_cpu(dw, n); std::vector<double> d = to_cpu(dd, n);
    for (int i = 0; i < n; ++i) {
        const int* p = &in[i & ~31]; const int l = i & 31, v = in[i];
        unsigned ballot = 0, match = 0; int any = 0, all = 1, sum = 0;
        for (int k = 0; k < 32; ++k) { ballot |= (unsigned)(p[k] % 3 == 0) << k; match |= (unsigned)(p[k] / 10 == v / 10) << k; any |= p[k] == 70; all &= p[k] >= 0; sum += p[k]; }
        const int want[ops] = {l + 1 < 32 ? p[l + 1] : v, l >= 3 ? p[l - 3] : v, p[l ^ 5], p[7], (l & 7) + 2 < 8 ? p[l + 2] : v, (l & 7) >= 2 ? p[l - 2] : v, p[(l & 16) | 3], (int)ballot, any * 2 + all, sum, (int)match, i % 2 ? (int)0xaaaaaaaa : -1};
        for (int k = 0; k < ops; ++k) CHECK(o[k * n + i] == want[k], "operation %d in lane %d: got %d, expected %d", k, l, o[k * n + i], want[k]);
        CHECK(w[i] == (long long)(l + 4 < 32 ? p[l + 4] : v) << 35, "64-bit shuffle in lane %d", l);
        CHECK(d[i] == p[l ^ 1] * 0.5, "double shuffle in lane %d", l);
    }
    return finish();
}
