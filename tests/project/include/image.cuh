#pragma once
#include <cuda_runtime.h>

struct Image {
    float* pixels;
    int width, height;
    __host__ __device__ int count() const { return width * height; }
    __device__ float get(int x, int y) const {          // clamped to the border
        x = x < 0 ? 0 : x >= width ? width - 1 : x;
        y = y < 0 ? 0 : y >= height ? height - 1 : y;
        return pixels[y * width + x];
    }
};

void blur(Image in, Image out, float strength);
float edges(Image in, Image out);
