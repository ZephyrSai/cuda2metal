// host API: ordering between streams, events, copies of every kind, managed memory, and errors
#include <cuda_runtime.h>
#include "check.h"
__global__ void step(int* a, int mul, int add, int n) { int i = blockIdx.x * blockDim.x + threadIdx.x; if (i < n) a[i] = a[i] * mul + add; }
__global__ void slow(int* a, int rounds) { int v = a[threadIdx.x]; for (int i = 0; i < rounds; ++i) v = v * 1664525 + 1013904223; a[threadIdx.x] = v; }
struct Work { int* data; int n; };
__global__ void by_struct(Work w) { int i = threadIdx.x; if (i < w.n) w.data[i] += 1000; }
struct Link { int value; Link* next; };
__global__ void follow(Link* head) { for (Link* p = head; p; p = p->next) p->value *= 2; }
static int g_called = 0;
static void on_host(void* p) { g_called += *(int*)p; }
int main() {
    const int n = 1000;
    int count = 0; OK(cudaGetDeviceCount(&count)); CHECK(count == 1, "%d devices", count);
    cudaDeviceProp prop; OK(cudaGetDeviceProperties(&prop, 0)); CHECK(prop.maxThreadsPerBlock == 1024 && prop.multiProcessorCount > 0 && prop.totalGlobalMem > (1u << 30), "properties of %s", prop.name);
    int* a = gpu<int>(n);
    // order inside one stream: 100 dependent steps
    int want = 0; for (int i = 0; i < 100; ++i) { step<<<n / 100 + 1, 100>>>(a, 3, i, n); want = want * 3 + i; }
    std::vector<int> h = to_cpu(a, n); for (int i = 0; i < n; ++i) CHECK(h[i] == want, "100 steps: [%d] = %d, expected %d", i, h[i], want);
    // two streams and the default stream touching the same data in turn
    cudaStream_t s1, s2; OK(cudaStreamCreate(&s1)); OK(cudaStreamCreateWithFlags(&s2, cudaStreamNonBlocking));
    OK(cudaMemset(a, 0, n * sizeof(int))); want = 0;
    cudaEvent_t e; OK(cudaEventCreate(&e));
    for (int i = 0; i < 50; ++i) {
        step<<<10, 100, 0, s1>>>(a, 5, i, n); OK(cudaEventRecord(e, s1)); OK(cudaStreamWaitEvent(s2, e, 0)); want = want * 5 + i;
        step<<<10, 100, 0, s2>>>(a, 7, 1, n); want = want * 7 + 1;
        step<<<10, 100>>>(a, 1, 2, n); want += 2;
    }
    h = to_cpu(a, n); CHECK(h[0] == want && h[n - 1] == want, "three streams: %d, expected %d", h[0], want);
    // timing and queries
    cudaEvent_t t0, t1; OK(cudaEventCreate(&t0)); OK(cudaEventCreate(&t1)); int* b = gpu<int>(256);
    OK(cudaEventRecord(t0)); slow<<<1, 256>>>(b, 1000000); OK(cudaEventRecord(t1));
    CHECK(cudaEventQuery(t1) == cudaErrorNotReady || cudaEventQuery(t1) == cudaSuccess, "event query");
    OK(cudaEventSynchronize(t1)); float ms = -1; OK(cudaEventElapsedTime(&ms, t0, t1)); CHECK(ms > 0.05f && ms < 5000, "measured %g ms", ms);
    OK(cudaStreamSynchronize(s1)); OK(cudaStreamQuery(s1));
    // copies: pinned and pageable, asynchronous, inside the GPU, pitched
    int* pinned; OK(cudaMallocHost((void**)&pinned, n * sizeof(int))); for (int i = 0; i < n; ++i) pinned[i] = i;
    int* c = gpu<int>(n);
    OK(cudaMemcpyAsync(a, pinned, n * sizeof(int), cudaMemcpyHostToDevice, s1)); step<<<10, 100, 0, s1>>>(a, 2, 0, n); OK(cudaMemcpyAsync(c, a, n * sizeof(int), cudaMemcpyDeviceToDevice, s1)); OK(cudaStreamSynchronize(s1));
    h = to_cpu(c, n); for (int i = 0; i < n; ++i) CHECK(h[i] == 2 * i, "asynchronous copy [%d] = %d", i, h[i]);
    OK(cudaMemcpy(h.data(), c + 10, 40, cudaMemcpyDefault)); CHECK(h[0] == 20, "copy from the middle of an allocation");
    char* pitched; size_t pitch; OK(cudaMallocPitch((void**)&pitched, &pitch, 7, 3)); char src[21], dst[21] = {}; for (int i = 0; i < 21; ++i) src[i] = i + 1;
    OK(cudaMemcpy2D(pitched, pitch, src, 7, 7, 3, cudaMemcpyHostToDevice)); OK(cudaMemcpy2D(dst, 7, pitched, pitch, 7, 3, cudaMemcpyDeviceToHost)); CHECK(!memcmp(src, dst, 21) && pitch >= 7, "pitched copy");
    OK(cudaMemset(c, 0x11, n * sizeof(int))); CHECK(to_cpu(c, n)[n - 1] == 0x11111111, "memset");
    // managed memory, directly and inside a struct passed by value
    int* m; OK(cudaMallocManaged(&m, n * sizeof(int))); for (int i = 0; i < n; ++i) m[i] = i;
    step<<<10, 100>>>(m, 1, 5, n); OK(cudaDeviceSynchronize()); CHECK(m[7] == 12, "managed memory %d", m[7]);
    Work w = {m, 64}; by_struct<<<1, 128>>>(w); OK(cudaDeviceSynchronize()); CHECK(m[7] == 1012 && m[64] == 69, "managed pointer in a struct: %d %d", m[7], m[64]);
    // one address for both sides: a list built by the CPU in managed and pinned memory, changed by the GPU, read by the CPU
    Link *l1, *l2, *l3; OK(cudaMallocManaged(&l1, sizeof(Link))); OK(cudaMallocHost(&l2, 3 * sizeof(Link))); OK(cudaMalloc(&l3, sizeof(Link)));
    l1->value = 1; l1->next = l2 + 2; l2[2].value = 2; l2[2].next = l3; l3->value = 3; l3->next = nullptr;
    follow<<<1, 1>>>(l1); OK(cudaDeviceSynchronize()); int total = 0; for (Link* p = l1; p; p = p->next) total = total * 10 + p->value; CHECK(total == 246, "list through managed, pinned and device memory: %d", total);
    OK(cudaFree(l1)); OK(cudaFreeHost(l2)); OK(cudaFree(l3));
    for (int i = 0; i < 300; ++i) { char* t; OK(cudaMalloc(&t, 1 + i * 997)); t[i * 997] = 7; OK(cudaMemset(t, 1, 1)); CHECK(t[0] == 1, "allocation %d", i); OK(cudaFree(t)); }   // addresses get reused
    std::vector<int> mine(5000, 4); OK(cudaHostRegister(mine.data(), mine.size() * 4, 0)); step<<<10, 100>>>(mine.data(), 2, 1, n); OK(cudaDeviceSynchronize()); CHECK(mine[999] == 9 && mine[1000] == 4, "registered memory %d %d", mine[999], mine[1000]); OK(cudaHostUnregister(mine.data()));
    // registered memory through its GPU address; what lies next to it is not touched
    std::vector<int> ours(5000, 4); int* view = nullptr; OK(cudaHostRegister(ours.data() + 100, 1000 * 4, cudaHostRegisterMapped)); OK(cudaHostGetDevicePointer((void**)&view, ours.data() + 100, 0));
    step<<<10, 100>>>(view, 2, 1, 1000); OK(cudaDeviceSynchronize()); CHECK(ours[99] == 4 && ours[100] == 9 && ours[1099] == 9 && ours[1100] == 4, "registered memory through its GPU address %d %d %d %d", ours[99], ours[100], ours[1099], ours[1100]);
    OK(cudaHostUnregister(ours.data() + 100)); CHECK(cudaHostUnregister(ours.data() + 100) == cudaErrorInvalidValue, "unregistered twice"); cudaGetLastError();
    CHECK(cudaMemset(c, 0, n * sizeof(int) + 1) == cudaErrorInvalidValue, "a memset past the end was accepted"); cudaGetLastError();
    int arg = 3; OK(cudaLaunchHostFunc(s1, on_host, &arg)); OK(cudaStreamSynchronize(s1)); CHECK(g_called == 3, "host function");
    // mistakes are reported, not ignored
    int on_stack[4]; step<<<1, 4>>>(on_stack, 1, 1, 4); CHECK(cudaGetLastError() == cudaErrorIllegalAddress, "a CPU pointer was accepted"); CHECK(cudaGetLastError() == cudaSuccess, "the error was not cleared");
    step<<<1, 2048>>>(a, 1, 1, n); CHECK(cudaGetLastError() == cudaErrorInvalidConfiguration, "2048 threads per block were accepted");
    CHECK(cudaFree(on_stack) == cudaErrorInvalidDevicePointer, "freeing a CPU pointer"); CHECK(cudaSetDevice(3) == cudaErrorInvalidDevice, "device 3"); cudaGetLastError();
    void* huge = &huge; CHECK(cudaMalloc(&huge, (size_t)1 << 50) == cudaErrorMemoryAllocation && !huge, "a petabyte"); cudaGetLastError();
    OK(cudaFree(a)); OK(cudaFree(b)); OK(cudaFree(c)); OK(cudaFree(m)); OK(cudaFreeHost(pinned)); OK(cudaFree(nullptr)); OK(cudaStreamDestroy(s1)); OK(cudaStreamDestroy(s2)); OK(cudaEventDestroy(e));
    return finish();
}
