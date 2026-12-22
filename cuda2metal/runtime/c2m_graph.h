/* Kernels as values, graphs, stream capture and memory pools. Part of cuda2metal (MIT License). Included by cuda_runtime.h.
 * A graph is kept as a list of steps in an order that respects its dependencies, and launched into a stream one by one. */
#pragma once
C2M_API cudaError_t cudaLaunchKernel(const void* f, struct dim3 grid, struct dim3 block, void** args, size_t shared, cudaStream_t stream);
C2M_API cudaError_t cudaLaunchCooperativeKernel(const void* f, struct dim3 grid, struct dim3 block, void** args, size_t shared, cudaStream_t stream);

enum cudaLaunchAttributeID { cudaLaunchAttributeIgnore = 0, cudaLaunchAttributeClusterDimension = 1, cudaLaunchAttributeCooperative = 2 };
typedef union { char pad[64]; struct dim3Pod { unsigned int x, y, z; } clusterDim; int cooperative; } cudaLaunchAttributeValue;
typedef struct { enum cudaLaunchAttributeID id; cudaLaunchAttributeValue val; } cudaLaunchAttribute;
typedef struct { struct dim3 gridDim, blockDim; size_t dynamicSmemBytes; cudaStream_t stream; cudaLaunchAttribute* attrs; unsigned int numAttrs; } cudaLaunchConfig_t;
C2M_API cudaError_t c2mCheckLaunchAttributes(const cudaLaunchConfig_t* config);
#ifdef C2M_PARSE
template <class... E, class... A> __host__ cudaError_t cudaLaunchKernelEx(const cudaLaunchConfig_t* config, void (*kernel)(E...), A&&... args);
#endif

typedef struct c2mGraph* cudaGraph_t;
typedef struct c2mGraphNode* cudaGraphNode_t;
typedef struct c2mGraphExec* cudaGraphExec_t;
enum cudaGraphNodeType { cudaGraphNodeTypeKernel, cudaGraphNodeTypeMemcpy, cudaGraphNodeTypeMemset, cudaGraphNodeTypeHost, cudaGraphNodeTypeGraph, cudaGraphNodeTypeEmpty, cudaGraphNodeTypeWaitEvent, cudaGraphNodeTypeEventRecord };
enum cudaStreamCaptureMode { cudaStreamCaptureModeGlobal, cudaStreamCaptureModeThreadLocal, cudaStreamCaptureModeRelaxed };
enum cudaStreamCaptureStatus { cudaStreamCaptureStatusNone, cudaStreamCaptureStatusActive, cudaStreamCaptureStatusInvalidated };
struct cudaKernelNodeParams { void* func; struct dim3 gridDim, blockDim; unsigned int sharedMemBytes; void** kernelParams; void** extra; };
struct cudaMemsetParams { void* dst; size_t pitch; unsigned int value, elementSize; size_t width, height; };
struct cudaHostNodeParams { cudaHostFn_t fn; void* userData; };
C2M_API cudaError_t cudaGraphCreate(cudaGraph_t* graph, unsigned int flags);
C2M_API cudaError_t cudaGraphDestroy(cudaGraph_t graph);
C2M_API cudaError_t cudaGraphClone(cudaGraph_t* clone, cudaGraph_t original);
C2M_API cudaError_t cudaGraphAddKernelNode(cudaGraphNode_t* node, cudaGraph_t graph, const cudaGraphNode_t* after, size_t n, const struct cudaKernelNodeParams* params);
C2M_API cudaError_t cudaGraphAddMemcpyNode(cudaGraphNode_t* node, cudaGraph_t graph, const cudaGraphNode_t* after, size_t n, const struct cudaMemcpy3DParms* params);
C2M_API cudaError_t cudaGraphAddMemcpyNode1D(cudaGraphNode_t* node, cudaGraph_t graph, const cudaGraphNode_t* after, size_t n, void* dst, const void* src, size_t bytes, enum cudaMemcpyKind kind);
C2M_API cudaError_t cudaGraphAddMemsetNode(cudaGraphNode_t* node, cudaGraph_t graph, const cudaGraphNode_t* after, size_t n, const struct cudaMemsetParams* params);
C2M_API cudaError_t cudaGraphAddHostNode(cudaGraphNode_t* node, cudaGraph_t graph, const cudaGraphNode_t* after, size_t n, const struct cudaHostNodeParams* params);
C2M_API cudaError_t cudaGraphAddChildGraphNode(cudaGraphNode_t* node, cudaGraph_t graph, const cudaGraphNode_t* after, size_t n, cudaGraph_t child);
C2M_API cudaError_t cudaGraphAddEmptyNode(cudaGraphNode_t* node, cudaGraph_t graph, const cudaGraphNode_t* after, size_t n);
C2M_API cudaError_t cudaGraphAddDependencies(cudaGraph_t graph, const cudaGraphNode_t* from, const cudaGraphNode_t* to, size_t n);
C2M_API cudaError_t cudaGraphRemoveDependencies(cudaGraph_t graph, const cudaGraphNode_t* from, const cudaGraphNode_t* to, size_t n);
C2M_API cudaError_t cudaGraphGetNodes(cudaGraph_t graph, cudaGraphNode_t* nodes, size_t* n);
C2M_API cudaError_t cudaGraphGetRootNodes(cudaGraph_t graph, cudaGraphNode_t* nodes, size_t* n);
C2M_API cudaError_t cudaGraphNodeGetType(cudaGraphNode_t node, enum cudaGraphNodeType* type);
C2M_API cudaError_t cudaGraphKernelNodeSetParams(cudaGraphNode_t node, const struct cudaKernelNodeParams* params);
C2M_API cudaError_t cudaGraphInstantiateWithFlags(cudaGraphExec_t* exec, cudaGraph_t graph, unsigned int flags);
C2M_API cudaError_t cudaGraphExecKernelNodeSetParams(cudaGraphExec_t exec, cudaGraphNode_t node, const struct cudaKernelNodeParams* params);
C2M_API cudaError_t cudaGraphExecUpdate(cudaGraphExec_t exec, cudaGraph_t graph, void* info);
C2M_API cudaError_t cudaGraphUpload(cudaGraphExec_t exec, cudaStream_t stream);
C2M_API cudaError_t cudaGraphLaunch(cudaGraphExec_t exec, cudaStream_t stream);
C2M_API cudaError_t cudaGraphExecDestroy(cudaGraphExec_t exec);
C2M_API cudaError_t cudaStreamBeginCapture(cudaStream_t stream, enum cudaStreamCaptureMode mode);
C2M_API cudaError_t cudaStreamEndCapture(cudaStream_t stream, cudaGraph_t* graph);
C2M_API cudaError_t cudaStreamIsCapturing(cudaStream_t stream, enum cudaStreamCaptureStatus* status);
__host__ inline cudaError_t cudaStreamBeginCapture(cudaStream_t stream) { return cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal); }
__host__ inline cudaError_t cudaGraphInstantiate(cudaGraphExec_t* exec, cudaGraph_t graph, unsigned int flags = 0) { return cudaGraphInstantiateWithFlags(exec, graph, flags); }
__host__ inline cudaError_t cudaGraphInstantiate(cudaGraphExec_t* exec, cudaGraph_t graph, cudaGraphNode_t* /*error node*/, char* log, size_t size) { if (log && size) *log = 0; return cudaGraphInstantiateWithFlags(exec, graph, 0); }

/* one memory, and freeing waits for the work that uses it: a pool only keeps count */
typedef struct c2mMemPool* cudaMemPool_t;
enum cudaMemAllocationType { cudaMemAllocationTypeInvalid = 0, cudaMemAllocationTypePinned = 1, cudaMemAllocationTypeManaged = 2 };
enum cudaMemAllocationHandleType { cudaMemHandleTypeNone = 0, cudaMemHandleTypePosixFileDescriptor = 1 };
enum cudaMemLocationType { cudaMemLocationTypeInvalid = 0, cudaMemLocationTypeDevice = 1, cudaMemLocationTypeHost = 2, cudaMemLocationTypeHostNuma = 3, cudaMemLocationTypeHostNumaCurrent = 4 };
enum cudaMemPoolAttr {
    cudaMemPoolReuseFollowEventDependencies = 1, cudaMemPoolReuseAllowOpportunistic, cudaMemPoolReuseAllowInternalDependencies, cudaMemPoolAttrReleaseThreshold,
    cudaMemPoolAttrReservedMemCurrent, cudaMemPoolAttrReservedMemHigh, cudaMemPoolAttrUsedMemCurrent, cudaMemPoolAttrUsedMemHigh
};
struct cudaMemLocation { enum cudaMemLocationType type; int id; };
struct cudaMemPoolProps { enum cudaMemAllocationType allocType; enum cudaMemAllocationHandleType handleTypes; struct cudaMemLocation location; void* win32SecurityAttributes; size_t maxSize; unsigned short usage; unsigned char reserved[54]; };
C2M_API cudaError_t cudaDeviceGetDefaultMemPool(cudaMemPool_t* pool, int device);
C2M_API cudaError_t cudaDeviceGetMemPool(cudaMemPool_t* pool, int device);
C2M_API cudaError_t cudaDeviceSetMemPool(int device, cudaMemPool_t pool);
C2M_API cudaError_t cudaMemPoolCreate(cudaMemPool_t* pool, const struct cudaMemPoolProps* props);
C2M_API cudaError_t cudaMemPoolDestroy(cudaMemPool_t pool);
C2M_API cudaError_t cudaMemPoolTrimTo(cudaMemPool_t pool, size_t keep);
C2M_API cudaError_t cudaMemPoolSetAttribute(cudaMemPool_t pool, enum cudaMemPoolAttr attr, void* value);
C2M_API cudaError_t cudaMemPoolGetAttribute(cudaMemPool_t pool, enum cudaMemPoolAttr attr, void* value);
C2M_API cudaError_t cudaMallocFromPoolAsync(void** p, size_t n, cudaMemPool_t pool, cudaStream_t stream);
C2M_API cudaError_t cudaFreeAsync(void* p, cudaStream_t stream);
C2M_API cudaError_t cudaMallocAsync(void** p, size_t n, cudaStream_t stream);
template <class T> __host__ inline cudaError_t cudaMallocAsync(T** p, size_t n, cudaStream_t stream) { return cudaMallocAsync((void**)p, n, stream); }
template <class T> __host__ inline cudaError_t cudaMallocAsync(T** p, size_t n, cudaMemPool_t pool, cudaStream_t stream) { return cudaMallocFromPoolAsync((void**)p, n, pool, stream); }
template <class T> __host__ inline cudaError_t cudaMallocFromPoolAsync(T** p, size_t n, cudaMemPool_t pool, cudaStream_t stream) { return cudaMallocFromPoolAsync((void**)p, n, pool, stream); }

#ifndef C2M_PARSE
#include <functional>
#include <utility>
namespace c2m {
/* what cudaLaunchKernel and graphs need to know about a kernel. The translator writes entry(k) where a program uses a kernel as a value */
struct entry_t { std::vector<unsigned> sizes; void (*call)(const void* f, const launch& at, void** args); };
void enter(const void* f, const entry_t& e);
template <class... A, size_t... I> void call_with(const void* f, const launch& at, void** args, std::index_sequence<I...>) { ((void (*)(const launch&, A...))f)(at, *(typename std::remove_cv<A>::type*)args[I]...); }
template <class... A> auto entry(void (&f)(const launch&, A...)) -> void (&)(const launch&, A...) {
    enter((const void*)&f, {{(unsigned)sizeof(A)...}, [](const void* g, const launch& at, void** args) { call_with<A...>(g, at, args, std::index_sequence_for<A...>()); }});
    return f;
}
/* p<<<cfg>>>(a) with a pointer p is written c2m::at(c2m::launch(cfg), p)(a): what p points to picks the launch up again with here() */
launch& here();
template <class... E> struct at_pointer { launch at; void (*f)(E...); void operator()(E... a) const { here() = at; f(a...); } };
template <class... E> struct at_kernel { launch at; void (*f)(const launch&, E...); void operator()(E... a) const { f(at, a...); } };
template <class... E> at_pointer<E...> at(const launch& l, void (*f)(E...)) { return {l, f}; }
template <class... E> at_kernel<E...> at(const launch& l, void (*f)(const launch&, E...)) { return {l, f}; }
/* a kernel as a value: a function that takes what the kernel takes, as in CUDA */
template <class F, F K> struct kernel_value;
template <class... E, void (*K)(const launch&, E...)> struct kernel_value<void (*)(const launch&, E...), K> {
    static const bool known;
    static void of(E... a) { (void)known; const launch l = here(); K(l, a...); }
    static void call(const void*, const launch& l, void** args) { call_with<E...>((const void*)K, l, args, std::index_sequence_for<E...>()); }
};
template <class... E, void (*K)(const launch&, E...)> const bool kernel_value<void (*)(const launch&, E...), K>::known = (enter((const void*)&of, {{(unsigned)sizeof(E)...}, call}), true);
/* while a stream is captured its launches become steps of a graph; `again` does the same launch in another stream */
bool captured(const launch& at, std::function<void(const launch&)> again);
/* n values of 1, 2 or 4 bytes, in a stream */
cudaError_t set_elements(void* p, unsigned value, unsigned size, size_t n, cudaStream_t stream);

/* for programs that load modules: each kernel and file-scope variable, under the name of its .cu file and its own name */
struct module_item {
    template <class... A> module_item(const char* module, const char* name, void (&f)(const launch&, A...)) { add(module, name, (const void*)&entry(f), 0); }
    template <class T, class = typename std::enable_if<!std::is_function<T>::value>::type> module_item(const char* module, const char* name, T& v) { add(module, name, (const void*)&v, sizeof(T)); }
    static const void* find(const char* module, const char* name, size_t* size);
private:
    void add(const char* module, const char* name, const void* p, size_t size);
};
/* the module that "path/name.ptx" (or .cubin, .fatbin) was made from; null if name.cu is not part of the program */
const char* module(const char* file);
}
template <class... E, class... A> inline cudaError_t cudaLaunchKernelEx(const cudaLaunchConfig_t* c, void (*kernel)(E...), A&&... args) {
    if (cudaError_t e = c2mCheckLaunchAttributes(c)) return e;
    c2m::at(c2m::launch(c->gridDim, c->blockDim, c->dynamicSmemBytes, c->stream), kernel)(std::forward<A>(args)...);
    return cudaPeekAtLastError();
}
#endif
