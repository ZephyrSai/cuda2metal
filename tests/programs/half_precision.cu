// __half and __nv_bfloat16: host conversions must match the GPU's, and storage must match on both sides
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include "check.h"
__global__ void halves(const float* x, half* h, float* back, half2* pair, __nv_bfloat16* b, float* bback) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    h[i] = __float2half(x[i]); back[i] = __half2float(h[i]);
    half2 p = __floats2half2_rn(x[i], 2.0f); pair[i] = __hfma2(p, p, __hadd2(p, p));
    b[i] = __float2bfloat16(x[i]); bback[i] = __bfloat162float(b[i]);
}
__global__ void doubled(half* h) { int i = threadIdx.x; h[i] += h[i]; h[i] = h[i] * __float2half(0.5f); }
int main() {
    const int n = 4096; std::vector<float> x(n); for (int i = 0; i < n; ++i) x[i] = ldexpf(1 + (i * 2654435761u >> 9) * 0x1p-23f, i % 28 - 13) * (i & 1 ? -1 : 1);
    float* dx = to_gpu(x); half* h = gpu<half>(n); float* back = gpu<float>(n); half2* p = gpu<half2>(n); __nv_bfloat16* b = gpu<__nv_bfloat16>(n); float* bb = gpu<float>(n);
    halves<<<n / 64, 64>>>(dx, h, back, p, b, bb);
    std::vector<half> hh = to_cpu(h, n); std::vector<float> hb = to_cpu(back, n), hbb = to_cpu(bb, n); std::vector<half2> hp = to_cpu(p, n); std::vector<__nv_bfloat16> hbf = to_cpu(b, n);
    for (int i = 0; i < n; ++i) {
        const half w(x[i]); const __nv_bfloat16 wb(x[i]);
        CHECK(__half_as_ushort(hh[i]) == __half_as_ushort(w), "half of %g: %04x, expected %04x", x[i], __half_as_ushort(hh[i]), __half_as_ushort(w));
        CHECK(hb[i] == (float)w, "back to float: %g", hb[i]);
        CHECK(__bfloat16_as_ushort(hbf[i]) == __bfloat16_as_ushort(wb) && hbb[i] == (float)wb, "bfloat16 of %g: %04x, expected %04x", x[i], __bfloat16_as_ushort(hbf[i]), __bfloat16_as_ushort(wb));
        CHECK((float)hp[i].y == 8, "half2 second lane %g", (float)hp[i].y);
    }
    doubled<<<1, 64>>>(h); std::vector<half> h2 = to_cpu(h, 64); for (int i = 2; i < 14; ++i) CHECK(__half_as_ushort(h2[i]) == __half_as_ushort(hh[i]), "half arithmetic");
    return finish();
}
