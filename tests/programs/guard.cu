// options: --max-steps 1000
// safe mode: loops that go on too long are stopped, others are left alone. Run with a limit of 1000 steps.
// Every loop here also ends by itself after a few thousand steps, so a broken guard fails the test and freezes nothing.
#include <cuda_runtime.h>
#include "check.h"
__device__ int spin(const int* p, int cap) { int n = 0; while (p[0] == 0 && n < cap) ++n; return n; }
__global__ void forever(int* flag, int* out) { out[threadIdx.x] = spin(flag, 5000); }
__global__ void nested(int* flag, int* out) { int n = 0; for (int i = 0; i < 100; ++i) for (int j = 0; j < 50; ++j) ++n; out[threadIdx.x] = n; }
__global__ void rounds(int* flag, int* out) {
    __shared__ int turn[64];
    int n = 0;
    do { turn[threadIdx.x] = n; __syncthreads(); if (turn[(threadIdx.x + 1) % 64] == n) ++n; __syncthreads(); } while (flag[0] == 0 && n < 500);
    out[threadIdx.x] = n;
}
__global__ void fine(int* flag, int* out) { __shared__ int s[64]; int n = 0; for (int i = 0; i < 20; ++i) { s[threadIdx.x] = i; __syncthreads(); n += s[63 - threadIdx.x]; __syncthreads(); } for (int i = 0; i < 900; ++i) ++n; out[threadIdx.x] = n; }
int main() {
    int *flag = gpu<int>(1), *out = gpu<int>(64);
    fine<<<1, 64>>>(flag, out); OK(cudaDeviceSynchronize()); for (int i = 0; i < 64; ++i) CHECK(out[i] == 190 + 900, "a kernel within the limit was disturbed: %d", out[i]);
    forever<<<1, 64>>>(flag, out); CHECK(cudaDeviceSynchronize() == cudaErrorLaunchTimeout, "the endless loop was not reported"); for (int i = 0; i < 64; ++i) CHECK(out[i] <= 1000, "thread %d went on for %d steps", i, out[i]);
    nested<<<1, 64>>>(flag, out); CHECK(cudaDeviceSynchronize() == cudaErrorLaunchTimeout, "nested loops were not reported"); for (int i = 0; i < 64; ++i) CHECK(out[i] <= 1000, "nested loops: %d steps", out[i]);
    rounds<<<1, 64>>>(flag, out); CHECK(cudaDeviceSynchronize() == cudaErrorLaunchTimeout, "the loop with a barrier was not reported"); for (int i = 0; i < 64; ++i) CHECK(out[i] <= 125 && out[i] == out[0], "barrier loop: thread %d made %d rounds, thread 0 %d", i, out[i], out[0]);
    cudaGetLastError();
    fine<<<1, 64>>>(flag, out); OK(cudaDeviceSynchronize()); CHECK(out[5] == 1090, "the next launch after a stop");
    return finish();
}
