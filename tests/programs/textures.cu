// texture objects: filtering, addressing, formats, 1D, 2D, 3D and linear memory, against a CPU sampler
#include <cuda_runtime.h>
#include "check.h"
__global__ void sample2d(cudaTextureObject_t t, const float2* at, float* out, int n) { int i = blockIdx.x * blockDim.x + threadIdx.x; if (i < n) out[i] = tex2D<float>(t, at[i].x, at[i].y); }
__global__ void sample_other(cudaTextureObject_t color, cudaTextureObject_t bytes, cudaTextureObject_t line, cudaTextureObject_t volume, cudaTextureObject_t linear, float4* out) {
    int i = threadIdx.x;
    out[i] = tex2D<float4>(color, i % 4 + 0.5f, i / 4 + 0.5f);
    uchar4 b = tex2D<uchar4>(bytes, i % 4 + 0.5f, i / 4 + 0.5f);
    out[16 + i] = make_float4(b.x, b.y, b.z, b.w);
    out[32 + i] = make_float4(tex1D<float>(line, i + 1.0f), tex3D<float>(volume, i % 2 + 0.5f, i / 2 % 2 + 0.5f, i / 4 % 2 + 0.5f), tex1Dfetch<float>(linear, i), tex3D<float>(volume, 1, 1, 1));
}
static float texel(const std::vector<float>& v, int w, int h, int x, int y, cudaTextureAddressMode m) {
    if (m == cudaAddressModeBorder && (x < 0 || y < 0 || x >= w || y >= h)) return 0;
    if (m == cudaAddressModeWrap) { x = ((x % w) + w) % w; y = ((y % h) + h) % h; }
    if (m == cudaAddressModeMirror) { x = ((x % (2 * w)) + 2 * w) % (2 * w); if (x >= w) x = 2 * w - 1 - x; y = ((y % (2 * h)) + 2 * h) % (2 * h); if (y >= h) y = 2 * h - 1 - y; }
    x = x < 0 ? 0 : x >= w ? w - 1 : x; y = y < 0 ? 0 : y >= h ? h - 1 : y;
    return v[y * w + x];
}
int main() {
    const int w = 16, h = 8, n = 4096;
    std::vector<float> img(w * h); for (int i = 0; i < w * h; ++i) img[i] = i * 37 % 101;
    cudaChannelFormatDesc fd = cudaCreateChannelDesc<float>();
    cudaArray_t arr; OK(cudaMallocArray(&arr, &fd, w, h)); OK(cudaMemcpy2DToArray(arr, 0, 0, img.data(), w * 4, w * 4, h, cudaMemcpyHostToDevice));
    std::vector<float2> at(n); for (int i = 0; i < n; ++i) at[i] = make_float2((i * 31 % 997) / 997.0f * 3 - 1, (i * 57 % 991) / 991.0f * 3 - 1);
    float2* dat = gpu<float2>(n); float* dout = gpu<float>(n);
    const cudaTextureAddressMode modes[] = {cudaAddressModeClamp, cudaAddressModeBorder, cudaAddressModeWrap, cudaAddressModeMirror};
    for (int m = 0; m < 4; ++m) for (int linear = 0; linear < 2; ++linear) for (int norm = m > 1; norm < 2; ++norm) {
        cudaResourceDesc rd; memset(&rd, 0, sizeof rd); rd.resType = cudaResourceTypeArray; rd.res.array.array = arr;
        cudaTextureDesc td; memset(&td, 0, sizeof td); td.addressMode[0] = td.addressMode[1] = modes[m]; td.filterMode = linear ? cudaFilterModeLinear : cudaFilterModePoint; td.readMode = cudaReadModeElementType; td.normalizedCoords = norm;
        cudaTextureObject_t tex; OK(cudaCreateTextureObject(&tex, &rd, &td, nullptr));
        std::vector<float2> p(n); for (int i = 0; i < n; ++i) p[i] = norm ? at[i] : make_float2(at[i].x * w, at[i].y * h);
        OK(cudaMemcpy(dat, p.data(), n * sizeof(float2), cudaMemcpyHostToDevice));
        sample2d<<<n / 64, 64>>>(tex, dat, dout, n);
        std::vector<float> got = to_cpu(dout, n);
        double worst = 0; int bad = 0;
        for (int i = 0; i < n; ++i) {
            const double x = (double)p[i].x * (norm ? w : 1), y = (double)p[i].y * (norm ? h : 1);
            double want;
            if (linear) {
                const double fx = x - 0.5, fy = y - 0.5; const int ix = (int)floor(fx), iy = (int)floor(fy); const double a = fx - ix, b = fy - iy;
                want = (1 - a) * (1 - b) * texel(img, w, h, ix, iy, modes[m]) + a * (1 - b) * texel(img, w, h, ix + 1, iy, modes[m]) + (1 - a) * b * texel(img, w, h, ix, iy + 1, modes[m]) + a * b * texel(img, w, h, ix + 1, iy + 1, modes[m]);
                worst = fmax(worst, fabs(got[i] - want));
            } else {
                if (fabs(x - rint(x)) < 1e-3 || fabs(y - rint(y)) < 1e-3) continue;   // on the edge between two texels either is right
                bad += got[i] != texel(img, w, h, (int)floor(x), (int)floor(y), modes[m]);
            }
        }
        CHECK(!bad, "mode %d normalized %d: %d of %d nearest samples wrong", m, norm, bad, n);
        CHECK(worst < 1.0, "mode %d normalized %d: linear sample off by %g (texels span 0..100, 8-bit weights)", m, norm, worst);
        OK(cudaDestroyTextureObject(tex));
    }
    // other shapes and formats
    std::vector<float4> color(16); std::vector<uchar4> bytes(16); std::vector<float> line(16), vol(8), lin(16);
    for (int i = 0; i < 16; ++i) { color[i] = make_float4(i, -i, 0.5f * i, 1); bytes[i] = make_uchar4(i, 2 * i, 255 - i, 7); line[i] = i * i; lin[i] = 1000 + i; if (i < 8) vol[i] = i * 10; }
    cudaArray_t ac, ab, al, av; cudaChannelFormatDesc c4 = cudaCreateChannelDesc<float4>(), b4 = cudaCreateChannelDesc<uchar4>();
    OK(cudaMallocArray(&ac, &c4, 4, 4)); OK(cudaMemcpy2DToArray(ac, 0, 0, color.data(), 64, 64, 4, cudaMemcpyHostToDevice));
    OK(cudaMallocArray(&ab, &b4, 4, 4)); OK(cudaMemcpy2DToArray(ab, 0, 0, bytes.data(), 16, 16, 4, cudaMemcpyHostToDevice));
    OK(cudaMallocArray(&al, &fd, 16)); OK(cudaMemcpy2DToArray(al, 0, 0, line.data(), 64, 64, 1, cudaMemcpyHostToDevice));
    OK(cudaMalloc3DArray(&av, &fd, make_cudaExtent(2, 2, 2)));
    cudaMemcpy3DParms cp; memset(&cp, 0, sizeof cp); cp.srcPtr = make_cudaPitchedPtr(vol.data(), 8, 2, 2); cp.dstArray = av; cp.extent = make_cudaExtent(2, 2, 2); cp.kind = cudaMemcpyHostToDevice; OK(cudaMemcpy3D(&cp));
    cudaTextureObject_t t[5]; cudaArray_t as[4] = {ac, ab, al, av};
    for (int k = 0; k < 4; ++k) {
        cudaResourceDesc rd; memset(&rd, 0, sizeof rd); rd.resType = cudaResourceTypeArray; rd.res.array.array = as[k];
        cudaTextureDesc td; memset(&td, 0, sizeof td); td.addressMode[0] = td.addressMode[1] = td.addressMode[2] = cudaAddressModeClamp; td.filterMode = k >= 2 ? cudaFilterModeLinear : cudaFilterModePoint; OK(cudaCreateTextureObject(&t[k], &rd, &td, nullptr));
    }
    float* dl = to_gpu(lin); cudaResourceDesc rl; memset(&rl, 0, sizeof rl); rl.resType = cudaResourceTypeLinear; rl.res.linear.devPtr = dl; rl.res.linear.desc = fd; rl.res.linear.sizeInBytes = 64; cudaTextureDesc tl; memset(&tl, 0, sizeof tl); OK(cudaCreateTextureObject(&t[4], &rl, &tl, nullptr));
    float4* d4 = gpu<float4>(48); sample_other<<<1, 16>>>(t[0], t[1], t[2], t[3], t[4], d4);
    std::vector<float4> o = to_cpu(d4, 48);
    for (int i = 0; i < 16; ++i) {
        CHECK(o[i].x == i && o[i].y == -i && o[i].z == 0.5f * i, "float4 texel %d: %g %g", i, o[i].x, o[i].y);
        CHECK(o[16 + i].y == 2 * i && o[16 + i].z == 255 - i && o[16 + i].w == 7, "uchar4 texel %d: %g %g", i, o[16 + i].y, o[16 + i].z);
        const float mid = i < 15 ? (i * i + (i + 1) * (i + 1)) / 2.0f : 225; CHECK(fabsf(o[32 + i].x - mid) < 0.2f, "1D interpolation at %d: %g, expected %g", i, o[32 + i].x, mid);
        CHECK(fabsf(o[32 + i].y - 10 * (i % 8)) < 0.1f && fabsf(o[32 + i].w - 35) < 0.3f, "3D texel %d: %g, centre %g", i, o[32 + i].y, o[32 + i].w); CHECK(o[32 + i].z == 1000 + i, "linear texture %d: %g", i, o[32 + i].z);
    }
    for (int k = 0; k < 5; ++k) OK(cudaDestroyTextureObject(t[k]));
    for (int k = 0; k < 4; ++k) OK(cudaFreeArray(as[k]));
    OK(cudaFreeArray(arr));
    return finish();
}
