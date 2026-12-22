// the driver API: kernels and variables looked up by name in a module
#include <cuda.h>
#include <cuda_runtime.h>
#include "check.h"
#define CU(call) do { CUresult r_ = (call); const char* s_ = ""; cuGetErrorString(r_, &s_); CHECK(r_ == CUDA_SUCCESS, "%s -> %s", #call, s_); } while (0)
struct Shape { int* out; int offset; };
extern "C" __constant__ int scale[2] = {2, 3};
extern "C" __device__ int hits = 0;
extern "C" __global__ void line(int* out, int a, short b) { int i = blockIdx.x * blockDim.x + threadIdx.x; out[i] = a * i + b + scale[1]; }
extern "C" __global__ void moved(Shape s, float f) { s.out[threadIdx.x] += s.offset + (int)f; atomicAdd(&hits, 1); }
__global__ void plain(int* out) { out[threadIdx.x] = 77; }
int main() {
    CU(cuInit(0));
    int devices = 0, version = 0; CU(cuDeviceGetCount(&devices)); CU(cuDriverGetVersion(&version)); CHECK(devices == 1 && version >= 11000, "%d devices, version %d", devices, version);
    CUdevice dev; char name[100] = ""; size_t bytes = 0; int most = 0; CU(cuDeviceGet(&dev, 0)); CU(cuDeviceGetName(name, sizeof name, dev)); CU(cuDeviceTotalMem(&bytes, dev)); CU(cuDeviceGetAttribute(&most, CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_BLOCK, dev));
    CHECK(name[0] && bytes > 1000000 && most == 1024, "device %s with %zu bytes, %d threads", name, bytes, most);
    CUcontext ctx, now; CU(cuCtxCreate(&ctx, 0, dev)); CU(cuCtxGetCurrent(&now)); CHECK(now == ctx, "another context is current"); CU(cuCtxPopCurrent(&now)); CU(cuCtxPushCurrent(ctx));
    CUmodule mod; CU(cuModuleLoad(&mod, "build/driver.ptx"));
    CUfunction f, g, h, none = 0; CU(cuModuleGetFunction(&f, mod, "line")); CU(cuModuleGetFunction(&g, mod, "moved")); CU(cuModuleGetFunction(&h, mod, "_Z5plainPi"));
    CHECK(cuModuleGetFunction(&none, mod, "missing") == CUDA_ERROR_NOT_FOUND, "found a kernel that is not there"); cudaGetLastError();
    CUmodule other; CHECK(cuModuleLoad(&other, "elsewhere.cubin") == CUDA_ERROR_FILE_NOT_FOUND, "loaded a module that is not there"); cudaGetLastError();
    const int n = 256; CUdeviceptr p, q; CU(cuMemAlloc(&p, n * sizeof(int))); CU(cuMemAlloc(&q, n * sizeof(int)));
    CU(cuMemsetD32(p, 0x01020304, n)); std::vector<int> v(n); CU(cuMemcpyDtoH(v.data(), p, n * sizeof(int))); CHECK(v[0] == 0x01020304 && v[n - 1] == 0x01020304, "memset: %x %x", v[0], v[n - 1]);
    int a = 5; short b = -1; void* args[] = {&p, &a, &b};
    CUstream s; CU(cuStreamCreate(&s, CU_STREAM_DEFAULT)); CUevent t0, t1; CU(cuEventCreate(&t0, CU_EVENT_DEFAULT)); CU(cuEventCreate(&t1, CU_EVENT_DEFAULT));
    CU(cuEventRecord(t0, s)); CU(cuLaunchKernel(f, 4, 1, 1, 64, 1, 1, 0, s, args, NULL)); CU(cuEventRecord(t1, s));
    CU(cuMemcpyDtoDAsync(q, p, n * sizeof(int), s));
    Shape shape = {(int*)(q + 4 * sizeof(int)), 1000}; float x = 7.5f; void* more[] = {&shape, &x}; CU(cuLaunchKernel(g, 1, 1, 1, 8, 1, 1, 0, s, more, NULL));
    CU(cuMemcpyDtoHAsync(v.data(), q, n * sizeof(int), s)); CU(cuStreamSynchronize(s)); float ms = -1; CU(cuEventElapsedTime(&ms, t0, t1));
    int wrong = 0; for (int i = 0; i < n; ++i) wrong += v[i] != 5 * i + 2 + (i >= 4 && i < 12 ? 1007 : 0); CHECK(!wrong && ms >= 0, "%d wrong values, %g ms", wrong, ms);
    void* one[] = {&p}; CU(cuLaunchKernel(h, 1, 1, 1, n, 1, 1, 0, 0, one, NULL)); CU(cuCtxSynchronize()); CU(cuMemcpyDtoH(v.data(), p, n * sizeof(int))); CHECK(v[9] == 77, "kernel with a C++ name: %d", v[9]);
    CUdeviceptr where; size_t size; int count = 0; CU(cuModuleGetGlobal(&where, &size, mod, "hits")); CU(cuMemcpyDtoH(&count, where, sizeof count)); CHECK(size == 4 && count == 8, "hits: %zu bytes, %d", size, count);
    int fresh[2] = {0, 100}; CU(cuModuleGetGlobal(&where, &size, mod, "scale")); CU(cuMemcpyHtoD(where, fresh, sizeof fresh)); CU(cuLaunchKernel(f, 4, 1, 1, 64, 1, 1, 0, 0, args, NULL)); CU(cuMemcpyDtoH(v.data(), p, n * sizeof(int))); CHECK(v[1] == 104, "new constant: %d", v[1]);
    CU(cuEventDestroy(t0)); CU(cuEventDestroy(t1)); CU(cuStreamDestroy(s)); CU(cuMemFree(p)); CU(cuMemFree(q)); CU(cuModuleUnload(mod)); CU(cuCtxDestroy(ctx));
    return finish();
}
