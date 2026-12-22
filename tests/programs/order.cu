// work in one stream happens in order, also when a kernel finds its memory through a struct, where Metal cannot see it
#include <cuda_runtime.h>
#include "check.h"
struct View { float *in, *out; int n; };
__global__ void slow(View v) {                                    // about 2000 steps for each thread, then the value
    int i = blockIdx.x * blockDim.x + threadIdx.x; float x = v.in[i];
    for (int k = 0; k < 2000; ++k) x = x * 0.5f + 1.0f;
    if (i < v.n) v.out[i] = v.in[i] + (x > 100.0f ? x : 1.0f);
}
int main() {
    const int n = 1 << 14, blocks = n / 256;
    float *a = gpu<float>(n), *b = gpu<float>(n), *c = gpu<float>(n), *d = gpu<float>(n);
    cudaStream_t s; OK(cudaStreamCreate(&s));
    int late_copy = 0, late_kernel = 0;
    for (int round = 0; round < 20; ++round) {
        OK(cudaMemset(a, 0, n * sizeof(float))); OK(cudaMemset(b, 0, n * sizeof(float))); OK(cudaMemset(c, 0, n * sizeof(float))); OK(cudaMemset(d, 0, n * sizeof(float)));
        slow<<<blocks, 256, 0, s>>>(View{a, b, n});               // b = 1
        slow<<<blocks, 256, 0, s>>>(View{b, c, n});               // c = 2
        OK(cudaMemcpyAsync(d, c, n * sizeof(float), cudaMemcpyDeviceToDevice, s));
        slow<<<blocks, 256, 0, s>>>(View{d, a, n});               // a = 3
        OK(cudaStreamSynchronize(s));
        std::vector<float> vc = to_cpu(c, n), vd = to_cpu(d, n), va = to_cpu(a, n);
        for (int i = 0; i < n; ++i) { late_kernel += vc[i] != 2 || va[i] != 3; late_copy += vd[i] != 2; }
    }
    CHECK(!late_kernel && !late_copy, "%d values from kernels and %d copied values were read too early", late_kernel, late_copy);
    // and between streams: through an event, and through the default stream, which waits for all others
    cudaStream_t t; OK(cudaStreamCreate(&t)); cudaEvent_t e; OK(cudaEventCreate(&e));
    int late_event = 0, late_default = 0;
    for (int round = 0; round < 10; ++round) {
        OK(cudaMemset(a, 0, n * sizeof(float))); OK(cudaMemset(b, 0, n * sizeof(float))); OK(cudaMemset(c, 0, n * sizeof(float))); OK(cudaMemset(d, 0, n * sizeof(float)));
        slow<<<blocks, 256, 0, s>>>(View{a, b, n}); slow<<<blocks, 256, 0, s>>>(View{b, a, n});
        OK(cudaEventRecord(e, s)); OK(cudaStreamWaitEvent(t, e, 0));
        slow<<<blocks, 256, 0, t>>>(View{a, c, n});               // c = 3
        slow<<<blocks, 256>>>(View{c, d, n});                     // d = 4
        std::vector<float> vc = to_cpu(c, n), vd = to_cpu(d, n);
        for (int i = 0; i < n; ++i) { late_event += vc[i] != 3; late_default += vd[i] != 4; }
    }
    CHECK(!late_event && !late_default, "%d values behind an event and %d behind the default stream were read too early", late_event, late_default);
    OK(cudaEventDestroy(e)); OK(cudaStreamDestroy(t));
    OK(cudaStreamDestroy(s));
    return finish();
}
