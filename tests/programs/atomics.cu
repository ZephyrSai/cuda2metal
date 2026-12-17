// every atomic, in global and in shared memory
#include <cuda_runtime.h>
#include "check.h"
__global__ void global_ops(int* i, unsigned* u, float* f, unsigned long long* l, int n) {
    int me = blockIdx.x * blockDim.x + threadIdx.x;
    atomicAdd(&i[0], me); atomicSub(&i[1], 2); atomicMin(&i[2], -me); atomicMax(&i[3], me); atomicOr(&i[4], 1 << (me & 31)); atomicAnd(&i[5], ~(1 << (me % 7))); atomicXor(&i[6], me);
    atomicInc(&u[0], 9); atomicDec(&u[1], 6); atomicMin(&u[2], 4000000000u - me); atomicMax(&u[3], 4000000000u + me);
    atomicAdd(&f[0], 0.5f); atomicMax(&f[1], me * 0.25f); atomicMin(&f[2], -me * 0.25f);
    atomicAdd(&l[0], 0xf0000000ull + me); atomicAdd(&l[1], (unsigned long long)-3); atomicMax(&l[2], (unsigned long long)me << 33); atomicMin(&l[3], ~0ull - ((unsigned long long)me << 33));
    // a lock-free add built on compare-and-swap, and unique tickets
    int old = i[7], seen;
    while ((seen = atomicCAS(&i[7], old, old + 3)) != old) old = seen;
    int ticket = atomicAdd(&i[8], 1);
    i[16 + ticket] = 1;
    int got = atomicExch(&i[9], me + 1);
    atomicAdd(&i[10], got);
}
__global__ void shared_ops(int* out, float* fout) {
    __shared__ int s[4];
    __shared__ float t[2];
    if (threadIdx.x == 0) { s[0] = s[1] = s[2] = 0; s[3] = 100; t[0] = 0; t[1] = -1; }
    __syncthreads();
    atomicAdd(&s[0], threadIdx.x); atomicMax(&s[1], threadIdx.x * 3); atomicInc((unsigned*)&s[2], 1000); atomicMin(&s[3], (int)(50 - threadIdx.x)); atomicAdd(&t[0], 0.25f); atomicMax(&t[1], (float)threadIdx.x);
    __syncthreads();
    if (threadIdx.x == 0) { for (int k = 0; k < 4; ++k) out[blockIdx.x * 4 + k] = s[k]; fout[blockIdx.x * 2] = t[0]; fout[blockIdx.x * 2 + 1] = t[1]; }
}
int main() {
    const int blocks = 16, per = 128, n = blocks * per;
    std::vector<int> hi(16 + n, 0); hi[5] = -1; hi[1] = 7;
    std::vector<unsigned> hu = {0, 0, 4294967295u, 0};
    std::vector<float> hf = {0, 0, 0};
    std::vector<unsigned long long> hl = {0, 5, 0, ~0ull};
    int* i = to_gpu(hi); unsigned* u = to_gpu(hu); float* f = to_gpu(hf); unsigned long long* l = to_gpu(hl);
    global_ops<<<blocks, per>>>(i, u, f, l, n);
    hi = to_cpu(i, hi.size()); hu = to_cpu(u, 4); hf = to_cpu(f, 3); hl = to_cpu(l, 4);
    int x = 0; for (int k = 0; k < n; ++k) x ^= k;
    CHECK(hi[0] == n * (n - 1) / 2, "add %d", hi[0]); CHECK(hi[1] == 7 - 2 * n, "sub %d", hi[1]); CHECK(hi[2] == 1 - n, "min %d", hi[2]); CHECK(hi[3] == n - 1, "max %d", hi[3]);
    CHECK(hi[4] == -1, "or %x", hi[4]); CHECK(hi[5] == (-1 & ~127), "and %x", hi[5]); CHECK(hi[6] == x, "xor %d", hi[6]); CHECK(hi[7] == 3 * n, "cas loop %d", hi[7]);
    for (int k = 0; k < n; ++k) CHECK(hi[16 + k] == 1, "ticket %d missing", k);
    CHECK(hi[9] + hi[10] == n * (n + 1) / 2, "exchange lost a value: %d", hi[9] + hi[10]);
    CHECK(hu[0] == (unsigned)(n % 10), "inc %u", hu[0]); CHECK(hu[1] == (unsigned)((7 - n % 7) % 7), "dec %u", hu[1]); CHECK(hu[2] == 4000000000u - (n - 1), "umin %u", hu[2]); CHECK(hu[3] == 4000000000u + (n - 1), "umax %u", hu[3]);
    CHECK(hf[0] == n * 0.5f, "fadd %g", hf[0]); CHECK(hf[1] == (n - 1) * 0.25f, "fmax %g", hf[1]); CHECK(hf[2] == -(n - 1) * 0.25f, "fmin %g", hf[2]);
    CHECK(hl[0] == 0xf0000000ull * n + (unsigned long long)n * (n - 1) / 2, "64-bit add %llx", hl[0]); CHECK(hl[1] == 5 - 3ull * n, "64-bit negative add %llx", hl[1]);
    CHECK(hl[2] == (unsigned long long)(n - 1) << 33, "64-bit max %llx", hl[2]); CHECK(hl[3] == ~0ull - ((unsigned long long)(n - 1) << 33), "64-bit min %llx", hl[3]);
    int* so = gpu<int>(4 * blocks); float* sf = gpu<float>(2 * blocks);
    shared_ops<<<blocks, per>>>(so, sf);
    std::vector<int> hs = to_cpu(so, 4 * blocks); std::vector<float> ht = to_cpu(sf, 2 * blocks);
    for (int b = 0; b < blocks; ++b) {
        CHECK(hs[b * 4] == per * (per - 1) / 2 && hs[b * 4 + 1] == 3 * (per - 1) && hs[b * 4 + 2] == per && hs[b * 4 + 3] == 51 - per, "shared block %d: %d %d %d %d", b, hs[b * 4], hs[b * 4 + 1], hs[b * 4 + 2], hs[b * 4 + 3]);
        CHECK(ht[b * 2] == per * 0.25f && ht[b * 2 + 1] == per - 1, "shared float block %d: %g %g", b, ht[b * 2], ht[b * 2 + 1]);
    }
    return finish();
}
