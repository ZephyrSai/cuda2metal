#include "image.cuh"
#include "common_kernels.cu"

// the same kernel name as in blur.cu, on purpose
static __global__ void run(Image in, Image out, float* largest) {
    int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= in.width || y >= in.height) return;
    float gx = in.get(x + 1, y) - in.get(x - 1, y), gy = in.get(x, y + 1) - in.get(x, y - 1);
    float g = sqrtf(gx * gx + gy * gy);
    out.pixels[y * in.width + x] = g;
    atomicMax(largest, g);
}

float edges(Image in, Image out) {
    float *d, largest = 0;
    cudaMalloc((void**)&d, sizeof(float));
    cudaMemcpy(d, &largest, sizeof(float), cudaMemcpyHostToDevice);
    run<<<dim3(in.width / 16 + 1, in.height / 4 + 1), dim3(16, 4)>>>(in, out, d);
    scale<<<1, 1>>>(d, 10.0f, 1);
    cudaMemcpy(&largest, d, sizeof(float), cudaMemcpyDeviceToHost);
    cudaFree(d);
    return largest;
}
