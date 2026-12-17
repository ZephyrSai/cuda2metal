#include "image.cuh"
#include "common_kernels.cu"

__constant__ float weight;

// 3x3 blur, mixed with the original by `weight`
__global__ void run(Image in, Image out) {
    int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= in.width || y >= in.height) return;
    float sum = 0;
    for (int dy = -1; dy <= 1; ++dy)
        for (int dx = -1; dx <= 1; ++dx) sum += in.get(x + dx, y + dy);
    out.pixels[y * in.width + x] = weight * sum / 9 + (1 - weight) * in.get(x, y);
}

void blur(Image in, Image out, float strength) {
    cudaMemcpyToSymbol(weight, &strength, sizeof strength);
    dim3 block(8, 8), grid((in.width + 7) / 8, (in.height + 7) / 8);
    run<<<grid, block>>>(in, out);
    scale<<<(in.count() + 63) / 64, 64>>>(out.pixels, 2.0f, out.count());
}
