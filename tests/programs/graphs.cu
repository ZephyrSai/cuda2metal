// kernels as values: cudaLaunchKernel, graphs built by hand, graphs captured from streams; and memory pools
#include <cuda_runtime.h>
#include "check.h"
struct Step { int* where; int by; };
__global__ void add(int* a, int v) { a[threadIdx.x] = a[threadIdx.x] + v; }
__global__ void times(Step s) { s.where[threadIdx.x] *= s.by; }
template <class T, int N> __global__ void fill(T* a, T v) { a[threadIdx.x] = v * N + threadIdx.x; }
static void note(void* p) { ((std::vector<int>*)p)->push_back((int)((std::vector<int>*)p)->size()); }
struct Look { int* a; int seen; };
static void look(void* p) { Look* l = (Look*)p; cudaMemcpy(&l->seen, l->a, sizeof(int), cudaMemcpyDeviceToHost); }
const int n = 64;
static bool all(const std::vector<int>& v, int first, int step) { for (int i = 0; i < n; ++i) if (v[i] != first + step * i) return false; return true; }

static void by_handle() {
    int* a = gpu<int>(n); int v = 5; void* args[] = {&a, &v};
    OK(cudaLaunchKernel((const void*)add, dim3(1), dim3(n), args, 0, 0));
    float* f = gpu<float>(n); float x = 0.5f; void* more[] = {&f, &x};
    OK(cudaLaunchKernel((void*)&fill<float, 4>, dim3(1), dim3(n), more, 0, 0));
    std::vector<int> h = to_cpu(a, n); std::vector<float> g = to_cpu(f, n);
    CHECK(all(h, 5, 0) && g[0] == 2 && g[63] == 65, "by handle: %d, %g %g", h[0], g[0], g[63]);
    CHECK(cudaLaunchKernel((const void*)by_handle, dim3(1), dim3(n), args, 0, 0) == cudaErrorInvalidDeviceFunction, "a host function was launched"); cudaGetLastError();
}
static void by_hand() {
    int* a = gpu<int>(n); int* b = gpu<int>(n); std::vector<int> out(n), calls; int three = 3, one = 1;
    cudaGraph_t graph; OK(cudaGraphCreate(&graph, 0));
    cudaGraphNode_t set, plus, mul, copy, back, host, empty;
    cudaMemsetParams zero = {}; zero.dst = a; zero.value = 0; zero.elementSize = 4; zero.width = n; zero.height = 1;
    // added in another order than they have to run in
    cudaKernelNodeParams p = {}; void* args[] = {&a, &three}; p.func = (void*)add; p.gridDim = dim3(1); p.blockDim = dim3(n); p.kernelParams = args;
    OK(cudaGraphAddKernelNode(&plus, graph, NULL, 0, &p));
    three = 1000;                                                 // the values are taken when the node is added
    OK(cudaGraphAddMemsetNode(&set, graph, NULL, 0, &zero));
    OK(cudaGraphAddDependencies(graph, &set, &plus, 1));
    Step s = {a, 7}; void* margs[] = {&s}; cudaKernelNodeParams q = {}; q.func = (void*)times; q.gridDim = dim3(1); q.blockDim = dim3(n); q.kernelParams = margs;
    OK(cudaGraphAddKernelNode(&mul, graph, &plus, 1, &q));
    OK(cudaGraphAddMemcpyNode1D(&copy, graph, &mul, 1, b, a, n * sizeof(int), cudaMemcpyDeviceToDevice));
    OK(cudaGraphAddMemcpyNode1D(&back, graph, &copy, 1, out.data(), b, n * sizeof(int), cudaMemcpyDeviceToHost));
    cudaHostNodeParams hp = {}; hp.fn = note; hp.userData = &calls;
    OK(cudaGraphAddHostNode(&host, graph, &back, 1, &hp));
    cudaGraphNode_t both[] = {copy, host}; OK(cudaGraphAddEmptyNode(&empty, graph, both, 2));
    size_t count = 0; OK(cudaGraphGetNodes(graph, NULL, &count)); CHECK(count == 7, "%zu nodes", count);
    size_t roots = 0; OK(cudaGraphGetRootNodes(graph, NULL, &roots)); CHECK(roots == 1, "%zu roots", roots);
    cudaGraphExec_t run; OK(cudaGraphInstantiate(&run, graph, 0));
    cudaStream_t stream; OK(cudaStreamCreate(&stream));
    for (int i = 0; i < 3; ++i) OK(cudaGraphLaunch(run, stream));
    OK(cudaStreamSynchronize(stream));
    CHECK(all(out, 21, 0) && calls.size() == 3, "graph: %d, %zu calls", out[0], calls.size());
    void* fresh[] = {&a, &one}; p.kernelParams = fresh; OK(cudaGraphExecKernelNodeSetParams(run, plus, &p));
    OK(cudaGraphLaunch(run, stream)); OK(cudaStreamSynchronize(stream)); CHECK(all(out, 7, 0), "changed graph: %d", out[0]);
    cudaGraphAddDependencies(graph, &mul, &set, 1); CHECK(cudaGraphInstantiate(&run, graph, 0) == cudaErrorInvalidValue, "a graph that goes in circles"); cudaGetLastError();
    OK(cudaGraphExecDestroy(run)); OK(cudaGraphDestroy(graph)); OK(cudaStreamDestroy(stream));
}
static void captured() {
    int* a = gpu<int>(n); int* b = gpu<int>(n); std::vector<int> out(n), calls; Look l = {a, -1};
    cudaStream_t s, t; OK(cudaStreamCreate(&s)); OK(cudaStreamCreate(&t));
    cudaEvent_t e; OK(cudaEventCreate(&e));
    cudaStreamCaptureStatus status;
    OK(cudaStreamBeginCapture(s, cudaStreamCaptureModeGlobal));
    OK(cudaMemsetAsync(a, 0, n * sizeof(int), s));
    for (int i = 1; i <= 3; ++i) add<<<1, n, 0, s>>>(a, i);       // a value for each turn of the loop
    OK(cudaEventRecord(e, s)); OK(cudaStreamWaitEvent(t, e, 0));  // the other stream joins in
    fill<int, 2><<<1, n, 0, t>>>(b, 10);
    times<<<1, n, 0, s>>>(Step{a, 5});
    OK(cudaLaunchHostFunc(s, look, &l));
    OK(cudaMemcpyAsync(out.data(), b, n * sizeof(int), cudaMemcpyDeviceToHost, t));
    OK(cudaLaunchHostFunc(t, note, &calls));
    OK(cudaStreamIsCapturing(t, &status)); CHECK(status == cudaStreamCaptureStatusActive, "stream t is not capturing");
    cudaGraph_t graph; OK(cudaStreamEndCapture(s, &graph));
    OK(cudaStreamIsCapturing(s, &status)); CHECK(status == cudaStreamCaptureStatusNone, "stream s is still capturing");
    CHECK(calls.empty() && l.seen == -1 && out[5] == 0 && to_cpu(a, n)[0] == 0, "something ran during the capture");
    cudaGraphExec_t run; OK(cudaGraphInstantiate(&run, graph, 0)); OK(cudaGraphDestroy(graph));
    for (int i = 0; i < 2; ++i) OK(cudaGraphLaunch(run, s));
    OK(cudaStreamSynchronize(s));
    CHECK(all(to_cpu(a, n), 30, 0) && all(out, 20, 1) && calls.size() == 2 && l.seen == 30, "captured: %d %d %zu %d", to_cpu(a, n)[0], out[1], calls.size(), l.seen);
    add<<<1, n, 0, s>>>(a, 1); OK(cudaStreamSynchronize(s)); CHECK(to_cpu(a, n)[0] == 31, "after the capture: %d", to_cpu(a, n)[0]);
    OK(cudaGraphExecDestroy(run)); OK(cudaEventDestroy(e)); OK(cudaStreamDestroy(s)); OK(cudaStreamDestroy(t));
}
static void pools() {
    cudaMemPool_t pool, other; OK(cudaDeviceGetDefaultMemPool(&pool, 0));
    uint64_t keep = 1 << 20, got = 0; OK(cudaMemPoolSetAttribute(pool, cudaMemPoolAttrReleaseThreshold, &keep)); OK(cudaMemPoolGetAttribute(pool, cudaMemPoolAttrReleaseThreshold, &got));
    CHECK(got == keep, "threshold %llu", (unsigned long long)got);
    cudaMemPoolProps props = {}; props.allocType = cudaMemAllocationTypePinned; props.location.type = cudaMemLocationTypeDevice; props.location.id = 0;
    OK(cudaMemPoolCreate(&other, &props));
    int *a, *b; OK(cudaMallocAsync(&a, n * sizeof(int), 0)); OK(cudaMallocFromPoolAsync(&b, n * sizeof(int), other, 0));
    uint64_t used = 0, high = 0; OK(cudaMemPoolGetAttribute(other, cudaMemPoolAttrUsedMemCurrent, &used)); CHECK(used == n * sizeof(int), "%llu bytes used", (unsigned long long)used);
    OK(cudaMemsetAsync(b, 0, n * sizeof(int), 0)); add<<<1, n>>>(b, 9); CHECK(to_cpu(b, n)[3] == 9, "memory from a pool");
    OK(cudaFreeAsync(b, 0)); OK(cudaFreeAsync(a, 0)); OK(cudaMemPoolGetAttribute(other, cudaMemPoolAttrUsedMemCurrent, &used)); OK(cudaMemPoolGetAttribute(other, cudaMemPoolAttrUsedMemHigh, &high));
    CHECK(used == 0 && high == n * sizeof(int), "%llu bytes used, %llu at most", (unsigned long long)used, (unsigned long long)high);
    OK(cudaMemPoolTrimTo(other, 0)); OK(cudaMemPoolDestroy(other));
}
int main() { by_handle(); by_hand(); captured(); pools(); return finish(); }
