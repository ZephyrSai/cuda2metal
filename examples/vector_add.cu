#include <cstdio>
#include <vector>
#include <cuda_runtime.h>

// c = a + b, one thread per element
__global__ void vector_add(const float* a, const float* b, float* c, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) c[i] = a[i] + b[i];
}

int main() {
    const int n = 1000000;
    std::vector<float> a(n, 1.5f), b(n, 2.0f), c(n);
    float *da, *db, *dc;
    cudaMalloc((void**)&da, n * sizeof(float));
    cudaMalloc((void**)&db, n * sizeof(float));
    cudaMalloc((void**)&dc, n * sizeof(float));
    cudaMemcpy(da, a.data(), n * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(db, b.data(), n * sizeof(float), cudaMemcpyHostToDevice);
    vector_add<<<(n + 255) / 256, 256>>>(da, db, dc, n);
    cudaMemcpy(c.data(), dc, n * sizeof(float), cudaMemcpyDeviceToHost);
    printf("%g + %g = %g\n", a[n - 1], b[n - 1], c[n - 1]);
    cudaFree(da); cudaFree(db); cudaFree(dc);
}
