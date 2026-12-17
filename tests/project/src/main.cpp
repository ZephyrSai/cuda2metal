#include <cmath>
#include <cstdio>
#include <vector>
#include "image.cuh"

int main() {
    const int w = 50, h = 30;
    std::vector<float> px(w * h), got(w * h);
    for (int i = 0; i < w * h; ++i) px[i] = i * 13 % 17;
    Image in = {nullptr, w, h}, out = in, edge = in;
    cudaMalloc((void**)&in.pixels, w * h * 4); cudaMalloc((void**)&out.pixels, w * h * 4); cudaMalloc((void**)&edge.pixels, w * h * 4);
    cudaMemcpy(in.pixels, px.data(), w * h * 4, cudaMemcpyHostToDevice);
    blur(in, out, 0.75f);
    const float top = edges(in, edge);
    auto at = [&](int x, int y) { return px[(y < 0 ? 0 : y >= h ? h - 1 : y) * w + (x < 0 ? 0 : x >= w ? w - 1 : x)]; };
    int bad = 0;
    float want_top = 0;
    cudaMemcpy(got.data(), out.pixels, w * h * 4, cudaMemcpyDeviceToHost);
    for (int y = 0; y < h; ++y) for (int x = 0; x < w; ++x) {
        float s = 0; for (int dy = -1; dy <= 1; ++dy) for (int dx = -1; dx <= 1; ++dx) s += at(x + dx, y + dy);
        bad += std::fabs(got[y * w + x] - 2 * (0.75f * s / 9 + 0.25f * at(x, y))) > 1e-4f;
        want_top = std::fmax(want_top, std::sqrt(std::pow(at(x + 1, y) - at(x - 1, y), 2) + std::pow(at(x, y + 1) - at(x, y - 1), 2)));
    }
    const cudaError_t e = cudaGetLastError();
    printf("%d wrong pixels, strongest edge %g (expected %g), %s\n", bad, top, 10 * want_top, cudaGetErrorString(e));
    const bool ok = !bad && std::fabs(top - 10 * want_top) < 1e-3f && e == cudaSuccess;
    puts(ok ? "PASS" : "FAIL");
    return !ok;
}
