/* cuda_runtime.h for macOS: the CUDA runtime API implemented on Metal.
 * Part of cuda2metal (MIT License, https://github.com/ZephyrSai/cuda2metal).
 *
 * Host code keeps calling cudaMalloc, cudaMemcpy, cudaStreamCreate... unchanged. The calls land in
 * c2m_runtime.mm, which is plain Objective-C++ on top of Metal. Copy both files into your project and edit
 * them freely: nothing here depends on the translator.
 *
 * Pointers: everything cudaMalloc, cudaMallocManaged and cudaMallocHost return is valid on the CPU and on the GPU,
 * at the same address, also when stored in structs or in memory that kernels read. Wait for the GPU
 * (cudaDeviceSynchronize) before touching memory a kernel is working on. */
#pragma once
#include <float.h>
#include <limits.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <string.h>

/* ------------------------------------------------------------------ CUDA keywords */
#ifdef C2M_PARSE /* the translator reads sources with real CUDA attributes */
#define __host__ __attribute__((host))
#define __device__ __attribute__((device))
#define __global__ __attribute__((global))
#define __shared__ __attribute__((shared))
#define __constant__ __attribute__((constant))
#define __managed__ __attribute__((managed))
#define __launch_bounds__(...) __attribute__((launch_bounds(__VA_ARGS__)))
#else
#define __host__
#define __device__
#define __global__
#ifdef C2M_CHECK
#define __shared__ static thread_local /* the checker runs one block at a time on each CPU thread */
#else
#define __shared__
#endif
#define __constant__
#define __managed__
#define __launch_bounds__(...)
#define __noinline__ /* empty, because the C++ library writes __attribute__((__noinline__)) */
#endif
#define __forceinline__ __inline__ __attribute__((always_inline))
#define __align__(n) __attribute__((aligned(n)))
#define __cdecl
#define CUDA_VERSION 12040
#define CUDART_VERSION 12040
#define C2M_HD __host__ __device__ inline
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

typedef unsigned int uint;      /* Linux C headers define these */
typedef unsigned long ulong;
typedef unsigned short ushort;

/* ------------------------------------------------------------------ vector types (same size and alignment as CUDA) */
#define C2M_VEC(T, S, A2, A4)                              \
    struct T##1 { S x; };                                  \
    struct __attribute__((aligned(A2))) T##2 { S x, y; };  \
    struct T##3 { S x, y, z; };                            \
    struct __attribute__((aligned(A4))) T##4 { S x, y, z, w; }; \
    C2M_HD T##1 make_##T##1(S x) { T##1 r; r.x = x; return r; } \
    C2M_HD T##2 make_##T##2(S x, S y) { T##2 r; r.x = x; r.y = y; return r; } \
    C2M_HD T##3 make_##T##3(S x, S y, S z) { T##3 r; r.x = x; r.y = y; r.z = z; return r; } \
    C2M_HD T##4 make_##T##4(S x, S y, S z, S w) { T##4 r; r.x = x; r.y = y; r.z = z; r.w = w; return r; }
C2M_VEC(char, signed char, 2, 4)
C2M_VEC(uchar, unsigned char, 2, 4)
C2M_VEC(short, short, 4, 8)
C2M_VEC(ushort, unsigned short, 4, 8)
C2M_VEC(int, int, 8, 16)
C2M_VEC(uint, unsigned int, 8, 16)
C2M_VEC(long, long, 16, 16)
C2M_VEC(ulong, unsigned long, 16, 16)
C2M_VEC(longlong, long long, 16, 16)
C2M_VEC(ulonglong, unsigned long long, 16, 16)
C2M_VEC(float, float, 8, 16)
C2M_VEC(double, double, 16, 16)
#undef C2M_VEC

struct dim3 {
    unsigned int x, y, z;
    constexpr __host__ __device__ dim3(unsigned int vx = 1, unsigned int vy = 1, unsigned int vz = 1) : x(vx), y(vy), z(vz) {}
    constexpr __host__ __device__ dim3(uint3 v) : x(v.x), y(v.y), z(v.z) {}
    __host__ __device__ operator uint3() const { uint3 r; r.x = x; r.y = y; r.z = z; return r; }
};

/* ------------------------------------------------------------------ enums and handles */
enum cudaError {
    cudaSuccess = 0,
    cudaErrorInvalidValue = 1,
    cudaErrorMemoryAllocation = 2,
    cudaErrorInitializationError = 3,
    cudaErrorInvalidConfiguration = 9,
    cudaErrorInvalidPitchValue = 12,
    cudaErrorInvalidSymbol = 13,
    cudaErrorInvalidDevicePointer = 17,
    cudaErrorInvalidMemcpyDirection = 21,
    cudaErrorInvalidDeviceFunction = 98,
    cudaErrorNoDevice = 100,
    cudaErrorInvalidDevice = 101,
    cudaErrorInvalidKernelImage = 200,
    cudaErrorInvalidResourceHandle = 400,
    cudaErrorSymbolNotFound = 500,
    cudaErrorNotReady = 600,
    cudaErrorIllegalAddress = 700,
    cudaErrorLaunchOutOfResources = 701,
    cudaErrorLaunchTimeout = 702,
    cudaErrorAssert = 710,
    cudaErrorLaunchFailure = 719,
    cudaErrorNotSupported = 801,
    cudaErrorStreamCaptureUnsupported = 900,
    cudaErrorUnknown = 999
};
typedef enum cudaError cudaError_t;

enum cudaMemcpyKind { cudaMemcpyHostToHost, cudaMemcpyHostToDevice, cudaMemcpyDeviceToHost, cudaMemcpyDeviceToDevice, cudaMemcpyDefault };
enum cudaFuncCache { cudaFuncCachePreferNone, cudaFuncCachePreferShared, cudaFuncCachePreferL1, cudaFuncCachePreferEqual };
enum cudaFuncAttribute { cudaFuncAttributeMaxDynamicSharedMemorySize = 1, cudaFuncAttributePreferredSharedMemoryCarveout = 2 };
enum cudaComputeMode { cudaComputeModeDefault, cudaComputeModeExclusive, cudaComputeModeProhibited, cudaComputeModeExclusiveProcess };
enum cudaMemoryAdvise {
    cudaMemAdviseSetReadMostly = 1, cudaMemAdviseUnsetReadMostly, cudaMemAdviseSetPreferredLocation, cudaMemAdviseUnsetPreferredLocation,
    cudaMemAdviseSetAccessedBy, cudaMemAdviseUnsetAccessedBy
};
enum cudaDeviceAttr {
    cudaDevAttrMaxThreadsPerBlock = 1, cudaDevAttrMaxBlockDimX, cudaDevAttrMaxBlockDimY, cudaDevAttrMaxBlockDimZ,
    cudaDevAttrMaxGridDimX, cudaDevAttrMaxGridDimY, cudaDevAttrMaxGridDimZ, cudaDevAttrMaxSharedMemoryPerBlock,
    cudaDevAttrTotalConstantMemory, cudaDevAttrWarpSize, cudaDevAttrMaxPitch, cudaDevAttrMaxRegistersPerBlock, cudaDevAttrClockRate,
    cudaDevAttrMultiProcessorCount = 16, cudaDevAttrIntegrated = 18, cudaDevAttrCanMapHostMemory = 19, cudaDevAttrComputeMode = 20,
    cudaDevAttrConcurrentKernels = 31, cudaDevAttrMemoryClockRate = 36, cudaDevAttrUnifiedAddressing = 41,
    cudaDevAttrComputeCapabilityMajor = 75, cudaDevAttrComputeCapabilityMinor = 76, cudaDevAttrManagedMemory = 83,
    cudaDevAttrPageableMemoryAccess = 88, cudaDevAttrConcurrentManagedAccess = 89, cudaDevAttrMaxSharedMemoryPerBlockOptin = 97,
    cudaDevAttrMemoryPoolsSupported = 119
};
#define cudaHostAllocDefault 0x00
#define cudaHostAllocPortable 0x01
#define cudaHostAllocMapped 0x02
#define cudaHostAllocWriteCombined 0x04
#define cudaHostRegisterDefault 0x00
#define cudaHostRegisterMapped 0x02
#define cudaMemAttachGlobal 0x01
#define cudaMemAttachHost 0x02
#define cudaEventDefault 0x00
#define cudaEventBlockingSync 0x01
#define cudaEventDisableTiming 0x02
#define cudaStreamDefault 0x00
#define cudaStreamNonBlocking 0x01
#define cudaStreamLegacy ((cudaStream_t)0)
#define cudaStreamPerThread ((cudaStream_t)0)
#define cudaDeviceScheduleAuto 0x00
#define cudaDeviceScheduleSpin 0x01
#define cudaDeviceScheduleYield 0x02
#define cudaDeviceScheduleBlockingSync 0x04
#define cudaDeviceMapHost 0x08
#define cudaCpuDeviceId ((int)-1)

typedef struct c2mStream* cudaStream_t;
typedef struct c2mEvent* cudaEvent_t;
typedef int cudaDevice_t;
typedef void (*cudaHostFn_t)(void* userData);
typedef void (*cudaStreamCallback_t)(cudaStream_t stream, cudaError_t status, void* userData);

struct cudaDeviceProp {
    char name[256];
    size_t totalGlobalMem, sharedMemPerBlock, sharedMemPerMultiprocessor, sharedMemPerBlockOptin, reservedSharedMemPerBlock, totalConstMem, memPitch;
    int regsPerBlock, warpSize, maxThreadsPerBlock, maxThreadsDim[3], maxGridSize[3], clockRate, memoryClockRate, memoryBusWidth, l2CacheSize;
    int major, minor, textureAlignment, deviceOverlap, multiProcessorCount, kernelExecTimeoutEnabled, integrated, canMapHostMemory, computeMode;
    int maxTexture1D, maxTexture2D[2], maxTexture3D[3], concurrentKernels, ECCEnabled, pciBusID, pciDeviceID, pciDomainID, tccDriver;
    int asyncEngineCount, unifiedAddressing, managedMemory, isMultiGpuBoard, maxThreadsPerMultiProcessor, hostNativeAtomicSupported;
    int pageableMemoryAccess, concurrentManagedAccess;
};
struct cudaFuncAttributes {
    size_t sharedSizeBytes, constSizeBytes, localSizeBytes;
    int maxThreadsPerBlock, numRegs, ptxVersion, binaryVersion, cacheModeCA, maxDynamicSharedSizeBytes, preferredShmemCarveout;
};

/* ------------------------------------------------------------------ textures */
enum cudaChannelFormatKind { cudaChannelFormatKindSigned, cudaChannelFormatKindUnsigned, cudaChannelFormatKindFloat, cudaChannelFormatKindNone };
enum cudaTextureAddressMode { cudaAddressModeWrap, cudaAddressModeClamp, cudaAddressModeMirror, cudaAddressModeBorder };
enum cudaTextureFilterMode { cudaFilterModePoint, cudaFilterModeLinear };
enum cudaTextureReadMode { cudaReadModeElementType, cudaReadModeNormalizedFloat };
enum cudaResourceType { cudaResourceTypeArray, cudaResourceTypeMipmappedArray, cudaResourceTypeLinear, cudaResourceTypePitch2D };
#define cudaArrayDefault 0x00
#define cudaArrayLayered 0x01
#define cudaArraySurfaceLoadStore 0x02
#define cudaArrayCubemap 0x04
struct cudaChannelFormatDesc { int x, y, z, w; enum cudaChannelFormatKind f; };
struct cudaExtent { size_t width, height, depth; };
struct cudaPos { size_t x, y, z; };
struct cudaPitchedPtr { void* ptr; size_t pitch, xsize, ysize; };
typedef struct c2mArray* cudaArray_t;
typedef const struct c2mArray* cudaArray_const_t;
struct cudaMemcpy3DParms {
    cudaArray_t srcArray; struct cudaPos srcPos; struct cudaPitchedPtr srcPtr;
    cudaArray_t dstArray; struct cudaPos dstPos; struct cudaPitchedPtr dstPtr;
    struct cudaExtent extent; enum cudaMemcpyKind kind;
};
struct cudaResourceDesc {
    enum cudaResourceType resType;
    union {
        struct { cudaArray_t array; } array;
        struct { void* devPtr; struct cudaChannelFormatDesc desc; size_t sizeInBytes; } linear;
        struct { void* devPtr; struct cudaChannelFormatDesc desc; size_t width, height, pitchInBytes; } pitch2D;
    } res;
};
struct cudaTextureDesc {
    enum cudaTextureAddressMode addressMode[3];
    enum cudaTextureFilterMode filterMode;
    enum cudaTextureReadMode readMode;
    int sRGB;
    float borderColor[4];
    int normalizedCoords;
    unsigned int maxAnisotropy;
    enum cudaTextureFilterMode mipmapFilterMode;
    float mipmapLevelBias, minMipmapLevelClamp, maxMipmapLevelClamp;
};
struct cudaResourceViewDesc { int format; size_t width, height, depth; };
typedef unsigned long long cudaTextureObject_t;
typedef unsigned long long cudaSurfaceObject_t;

/* ------------------------------------------------------------------ runtime API */
#ifdef C2M_PARSE
#define C2M_API extern "C" __host__
#else
#define C2M_API extern "C"
#endif
C2M_API cudaError_t cudaMalloc(void** p, size_t size);
C2M_API cudaError_t cudaFree(void* p);
C2M_API cudaError_t cudaMallocManaged(void** p, size_t size, unsigned int flags);
C2M_API cudaError_t cudaHostAlloc(void** p, size_t size, unsigned int flags);
C2M_API cudaError_t cudaFreeHost(void* p);
C2M_API cudaError_t cudaHostGetDevicePointer(void** device, void* host, unsigned int flags);
C2M_API cudaError_t cudaHostRegister(void* p, size_t size, unsigned int flags);
C2M_API cudaError_t cudaHostUnregister(void* p);
C2M_API cudaError_t cudaMallocPitch(void** p, size_t* pitch, size_t width, size_t height);
C2M_API cudaError_t cudaMemcpy(void* dst, const void* src, size_t n, enum cudaMemcpyKind kind);
C2M_API cudaError_t cudaMemcpyAsync(void* dst, const void* src, size_t n, enum cudaMemcpyKind kind, cudaStream_t stream);
C2M_API cudaError_t cudaMemcpy2D(void* dst, size_t dpitch, const void* src, size_t spitch, size_t width, size_t height, enum cudaMemcpyKind kind);
C2M_API cudaError_t cudaMemcpy2DAsync(void* dst, size_t dpitch, const void* src, size_t spitch, size_t width, size_t height, enum cudaMemcpyKind kind, cudaStream_t stream);
C2M_API cudaError_t cudaMemset(void* p, int value, size_t n);
C2M_API cudaError_t cudaMemsetAsync(void* p, int value, size_t n, cudaStream_t stream);
C2M_API cudaError_t cudaMemset2D(void* p, size_t pitch, int value, size_t width, size_t height);
C2M_API cudaError_t cudaMemGetInfo(size_t* free, size_t* total);
C2M_API cudaError_t cudaMemPrefetchAsync(const void* p, size_t n, int device, cudaStream_t stream);
C2M_API cudaError_t cudaMemAdvise(const void* p, size_t n, enum cudaMemoryAdvise advice, int device);

C2M_API cudaError_t cudaDeviceSynchronize(void);
C2M_API cudaError_t cudaDeviceReset(void);
C2M_API cudaError_t cudaSetDevice(int device);
C2M_API cudaError_t cudaGetDevice(int* device);
C2M_API cudaError_t cudaGetDeviceCount(int* count);
C2M_API cudaError_t cudaGetDeviceProperties(struct cudaDeviceProp* prop, int device);
C2M_API cudaError_t cudaDeviceGetAttribute(int* value, enum cudaDeviceAttr attr, int device);
C2M_API cudaError_t cudaSetDeviceFlags(unsigned int flags);
C2M_API cudaError_t cudaDeviceSetCacheConfig(enum cudaFuncCache config);
C2M_API cudaError_t cudaDeviceCanAccessPeer(int* can, int device, int peer);

C2M_API cudaError_t cudaStreamCreate(cudaStream_t* stream);
C2M_API cudaError_t cudaStreamCreateWithFlags(cudaStream_t* stream, unsigned int flags);
C2M_API cudaError_t cudaStreamCreateWithPriority(cudaStream_t* stream, unsigned int flags, int priority);
C2M_API cudaError_t cudaStreamDestroy(cudaStream_t stream);
C2M_API cudaError_t cudaStreamSynchronize(cudaStream_t stream);
C2M_API cudaError_t cudaStreamQuery(cudaStream_t stream);
C2M_API cudaError_t cudaStreamWaitEvent(cudaStream_t stream, cudaEvent_t event, unsigned int flags);
C2M_API cudaError_t cudaLaunchHostFunc(cudaStream_t stream, cudaHostFn_t fn, void* userData);
C2M_API cudaError_t cudaStreamAddCallback(cudaStream_t stream, cudaStreamCallback_t fn, void* userData, unsigned int flags);

C2M_API cudaError_t cudaEventCreate(cudaEvent_t* event);
C2M_API cudaError_t cudaEventCreateWithFlags(cudaEvent_t* event, unsigned int flags);
C2M_API cudaError_t cudaEventRecord(cudaEvent_t event, cudaStream_t stream);
C2M_API cudaError_t cudaEventSynchronize(cudaEvent_t event);
C2M_API cudaError_t cudaEventQuery(cudaEvent_t event);
C2M_API cudaError_t cudaEventElapsedTime(float* ms, cudaEvent_t start, cudaEvent_t end);
C2M_API cudaError_t cudaEventDestroy(cudaEvent_t event);

C2M_API const char* cudaGetErrorString(cudaError_t e);
C2M_API const char* cudaGetErrorName(cudaError_t e);
C2M_API cudaError_t cudaGetLastError(void);
C2M_API cudaError_t cudaPeekAtLastError(void);

C2M_API struct cudaChannelFormatDesc cudaCreateChannelDesc(int x, int y, int z, int w, enum cudaChannelFormatKind f);
C2M_API cudaError_t cudaMallocArray(cudaArray_t* array, const struct cudaChannelFormatDesc* desc, size_t width, size_t height, unsigned int flags);
C2M_API cudaError_t cudaMalloc3DArray(cudaArray_t* array, const struct cudaChannelFormatDesc* desc, struct cudaExtent extent, unsigned int flags);
C2M_API cudaError_t cudaFreeArray(cudaArray_t array);
C2M_API cudaError_t cudaMemcpy2DToArray(cudaArray_t dst, size_t wOffset, size_t hOffset, const void* src, size_t spitch, size_t width, size_t height, enum cudaMemcpyKind kind);
C2M_API cudaError_t cudaMemcpyToArray(cudaArray_t dst, size_t wOffset, size_t hOffset, const void* src, size_t n, enum cudaMemcpyKind kind);
C2M_API cudaError_t cudaMemcpy3D(const struct cudaMemcpy3DParms* p);
C2M_API cudaError_t cudaMemcpy3DAsync(const struct cudaMemcpy3DParms* p, cudaStream_t stream);
C2M_API cudaError_t cudaMalloc3D(struct cudaPitchedPtr* p, struct cudaExtent extent);
C2M_API cudaError_t cudaMemset3D(struct cudaPitchedPtr p, int value, struct cudaExtent extent);
C2M_API cudaError_t cudaMemcpy2DFromArray(void* dst, size_t dpitch, cudaArray_const_t src, size_t wOffset, size_t hOffset, size_t width, size_t height, enum cudaMemcpyKind kind);
C2M_API cudaError_t cudaCreateTextureObject(cudaTextureObject_t* tex, const struct cudaResourceDesc* res, const struct cudaTextureDesc* desc, const struct cudaResourceViewDesc* view);
C2M_API cudaError_t cudaDestroyTextureObject(cudaTextureObject_t tex);

/* C++ conveniences declared by CUDA's own headers */
template <class T> __host__ inline cudaError_t cudaMalloc(T** p, size_t n) { return cudaMalloc((void**)p, n); }
template <class T> __host__ inline cudaError_t cudaMallocManaged(T** p, size_t n, unsigned int f = cudaMemAttachGlobal) { return cudaMallocManaged((void**)p, n, f); }
template <class T> __host__ inline cudaError_t cudaHostAlloc(T** p, size_t n, unsigned int f) { return cudaHostAlloc((void**)p, n, f); }
template <class T> __host__ inline cudaError_t cudaMallocHost(T** p, size_t n, unsigned int f = 0) { return cudaHostAlloc((void**)p, n, f); }
template <class T> __host__ inline cudaError_t cudaMallocPitch(T** p, size_t* pitch, size_t w, size_t h) { return cudaMallocPitch((void**)p, pitch, w, h); }
template <class T> __host__ inline cudaError_t cudaHostGetDevicePointer(T** d, void* h, unsigned int f) { return cudaHostGetDevicePointer((void**)d, h, f); }
__host__ inline cudaError_t cudaMemcpyAsync(void* d, const void* s, size_t n, enum cudaMemcpyKind k) { return cudaMemcpyAsync(d, s, n, k, 0); }
__host__ inline cudaError_t cudaMemsetAsync(void* p, int v, size_t n) { return cudaMemsetAsync(p, v, n, 0); }
__host__ inline cudaError_t cudaEventRecord(cudaEvent_t e) { return cudaEventRecord(e, 0); }
__host__ inline cudaError_t cudaStreamWaitEvent(cudaStream_t s, cudaEvent_t e) { return cudaStreamWaitEvent(s, e, 0); }
__host__ inline cudaError_t cudaMemPrefetchAsync(const void* p, size_t n, int d) { return cudaMemPrefetchAsync(p, n, d, 0); }
__host__ inline cudaError_t cudaMallocArray(cudaArray_t* a, const struct cudaChannelFormatDesc* d, size_t w, size_t h = 0) { return cudaMallocArray(a, d, w, h, 0); }
__host__ inline cudaError_t cudaMalloc3DArray(cudaArray_t* a, const struct cudaChannelFormatDesc* d, struct cudaExtent e) { return cudaMalloc3DArray(a, d, e, 0); }
__host__ inline struct cudaExtent make_cudaExtent(size_t w, size_t h, size_t d) { struct cudaExtent e = {w, h, d}; return e; }
__host__ inline struct cudaPos make_cudaPos(size_t x, size_t y, size_t z) { struct cudaPos p = {x, y, z}; return p; }
__host__ inline struct cudaPitchedPtr make_cudaPitchedPtr(void* d, size_t p, size_t x, size_t y) { struct cudaPitchedPtr r = {d, p, x, y}; return r; }
__host__ inline cudaError_t cudaDeviceEnablePeerAccess(int, unsigned) { return cudaErrorInvalidDevice; }
__host__ inline cudaError_t cudaDeviceDisablePeerAccess(int) { return cudaErrorInvalidDevice; }
__host__ inline cudaError_t cudaDeviceGetStreamPriorityRange(int* least, int* greatest) { *least = *greatest = 0; return cudaSuccess; }
template <class F> __host__ inline cudaError_t cudaOccupancyMaxActiveBlocksPerMultiprocessor(int* blocks, F*, int threads, size_t) { *blocks = threads > 0 && threads <= 1024 ? 1024 / threads : 0; return cudaSuccess; }
template <class F> __host__ inline cudaError_t cudaFuncSetAttribute(F*, enum cudaFuncAttribute, int) { return cudaSuccess; }
template <class F> __host__ inline cudaError_t cudaFuncSetCacheConfig(F*, enum cudaFuncCache) { return cudaSuccess; }

template <class T> struct c2mChannel;
#define C2M_CHANNEL(S, KIND)                                                                                                        \
    template <> struct c2mChannel<S> { static const int bits = sizeof(S) * 8, n = 1; static const cudaChannelFormatKind kind = KIND; };
#define C2M_CHANNELV(S, V, KIND) C2M_CHANNEL(S, KIND)                                                                               \
    template <> struct c2mChannel<V##2> { static const int bits = sizeof(S) * 8, n = 2; static const cudaChannelFormatKind kind = KIND; }; \
    template <> struct c2mChannel<V##4> { static const int bits = sizeof(S) * 8, n = 4; static const cudaChannelFormatKind kind = KIND; };
C2M_CHANNELV(float, float, cudaChannelFormatKindFloat)
C2M_CHANNELV(unsigned char, uchar, cudaChannelFormatKindUnsigned)
C2M_CHANNELV(signed char, char, cudaChannelFormatKindSigned)
C2M_CHANNELV(unsigned short, ushort, cudaChannelFormatKindUnsigned)
C2M_CHANNELV(short, short, cudaChannelFormatKindSigned)
C2M_CHANNELV(unsigned int, uint, cudaChannelFormatKindUnsigned)
C2M_CHANNELV(int, int, cudaChannelFormatKindSigned)
C2M_CHANNEL(char, cudaChannelFormatKindSigned)
#undef C2M_CHANNEL
#undef C2M_CHANNELV
template <class T> __host__ inline struct cudaChannelFormatDesc cudaCreateChannelDesc() {
    const int b = c2mChannel<T>::bits, n = c2mChannel<T>::n;
    return cudaCreateChannelDesc(b, n > 1 ? b : 0, n > 2 ? b : 0, n > 3 ? b : 0, c2mChannel<T>::kind);
}

/* ------------------------------------------------------------------ what generated host code calls */
#ifndef C2M_PARSE
namespace c2m {
/* double to float with the last bit set if anything was lost: rounding that to half or bfloat16 gives what rounding once would */
inline float odd(double x) {
    float f = (float)x;
    unsigned r;
    memcpy(&r, &f, 4);
    if ((double)f == x || (r & 0x7fffffffu) >= 0x7f800000u) return f;
    if (__builtin_fabs((double)f) > __builtin_fabs(x)) r -= 1;
    r |= 1u;
    memcpy(&f, &r, 4);
    return f;
}
}
namespace c2m {

/* grid, block, dynamic shared memory, stream: the contents of <<< >>> */
struct launch {
    dim3 grid, block;
    size_t shared;
    cudaStream_t stream;
    launch(dim3 g, dim3 b, size_t s = 0, cudaStream_t st = 0) : grid(g), block(b), shared(s), stream(st) {}
};

/* one kernel argument: a pointer (bound as a buffer), a file-scope __constant__/__device__ variable, or plain bytes */
struct arg {
    enum kind_t { pointer, symbol, bytes, runaway } kind;
    const void* p;
    size_t size;
    const unsigned* pointer_fields; /* byte offsets of pointers inside a struct passed by value */
    unsigned n_pointer_fields;
};
template <class T> arg make_arg(const T& v) {
    if constexpr (std::is_pointer<T>::value) return {arg::pointer, (const void*)v, sizeof(T), nullptr, 0};
    else return {arg::bytes, (const void*)&v, sizeof(T), nullptr, 0};
}
inline arg make_arg(const arg& a) { return a; }
/* a lambda for a kernel. The compiler's own name for its type cannot be written in a Metal file, so the translator numbers it.
 * T: the arguments of the templates around it; P: where in it there are pointers */
template <class... T> struct types {};
[[noreturn]] inline void gpu_only() { fputs("cuda2metal: this lambda uses __device__ functions, so only a kernel can call it\n", stderr); abort(); }
template <class L, int N, class T, unsigned... P> struct lambda_t : L { lambda_t(L l) : L(std::move(l)) {} };
template <int N, class T = types<>, unsigned... P, class L> lambda_t<L, N, T, P...> lambda(L l) { return lambda_t<L, N, T, P...>(std::move(l)); }
template <class L, int N, class T, unsigned... P> arg make_arg(const lambda_t<L, N, T, P...>& v) { static const unsigned at[] = {P..., 0}; return {arg::bytes, (const void*)&v, sizeof(L), at, (unsigned)sizeof...(P)}; }
template <unsigned N, class T> arg with_pointers(const T& v, const unsigned (&fields)[N]) { return {arg::bytes, (const void*)&v, sizeof(T), fields, N}; }
template <class T> arg symbol(T& v) { return {arg::symbol, (const void*)&v, sizeof(T), nullptr, 0}; }

/* more arguments than Metal has buffers: all of them in one block of memory, laid out like a C struct */
struct packed { std::vector<char> bytes; std::vector<unsigned> pointers; };
template <class... A> packed pack(const A&... args) {
    packed p;
    size_t widest = 8;
    auto add = [&](const void* v, size_t size, size_t align, bool pointer) {
        const size_t at = (p.bytes.size() + align - 1) / align * align;
        if (align > widest) widest = align;
        p.bytes.resize(at + size);
        memcpy(&p.bytes[at], v, size);
        if (pointer) p.pointers.push_back((unsigned)at);
    };
    (add((const void*)&args, sizeof(A), alignof(A), std::is_pointer<A>::value), ...);
    p.bytes.resize((p.bytes.size() + widest - 1) / widest * widest);
    return p;
}
inline arg make_arg(const packed& p) { return {arg::bytes, p.bytes.data(), p.bytes.size(), p.pointers.data(), (unsigned)p.pointers.size()}; }
/* where a kernel built in safe mode reports that it had to be stopped */
inline arg runaway() { return {arg::runaway, nullptr, 0, nullptr, 0}; }

/* looks up <library>.metallib or <library>.metal once, then binds arguments to buffer(0), buffer(1)... in order */
class kernel {
public:
    kernel(const char* library, std::string function) : library_(library), function_(std::move(function)), state_(nullptr) {}
    /* can the GPU run it with so many threads per block, in warps of `lanes`? Leaves no error behind */
    bool fits(unsigned threads, unsigned lanes);
    template <class... A> void dispatch(const launch& at, const A&... args) {
        const arg a[sizeof...(A) + 1] = {make_arg(args)...};
        run(at, a, sizeof...(A));
    }
private:
    void run(const launch& at, const arg* args, unsigned n);
    const char* library_;
    std::string function_;
    void* state_;
};

/* names of kernel template instantiations: variant("scale", {type_name<float>(), value_name(4)}) is "scale_float_4" */
template <class T> struct name_of {
    static std::string get() {
        const std::string s = __PRETTY_FUNCTION__;
        const size_t a = s.rfind("[T = ");
        return s.substr(a + 5, s.size() - a - 6);
    }
};
template <class V, V v> struct name_of<std::integral_constant<V, v>> { static std::string get() { return std::to_string((long long)v); } };
template <class L, int N, class... T, unsigned... P> struct name_of<lambda_t<L, N, types<T...>, P...>> {
    static std::string get() { std::string s = "lambda_" + std::to_string(N); ((s += "_" + name_of<T>::get()), ...); return s; }
};
template <class T> std::string type_name() { return name_of<T>::get(); }
template <class V> std::string value_name(V v) { return std::to_string((long long)v); }
inline std::string variant(const char* base, std::initializer_list<std::string> args) {
    std::string s = base, out;
    for (const std::string& a : args) s += "_" + a;
    for (char c : s) {
        const bool word = isalnum((unsigned char)c) || c == '_';
        if (word) out += c; else if (out.empty() || out.back() != '\1') out += '\1';   /* a run of punctuation is one underscore */
    }
    for (char& c : out) if (c == '\1') c = '_';
    while (!out.empty() && out.back() == '_') out.pop_back();
    return out;
}

cudaError_t symbol_copy(const void* symbol, size_t symbol_size, size_t offset, const void* src, void* dst, size_t n);
void* symbol_address(const void* symbol, size_t symbol_size);
/* for tools: every allocation, and raising an error as a failed launch would */
void visit_memory(void (*f)(void* context, void* p, size_t size), void* context);
bool cpu_sees_everything();
void report_error(cudaError_t e);
/* the id<MTLBuffer> behind a CUDA pointer, as an unretained void*, for mixing in your own Metal code */
void* metal_buffer(const void* pointer, size_t* offset);
/* is name.metallib or name.metal where the kernels are looked for? */
bool have_library(const char* name);

}  // namespace c2m
#endif

#include "c2m_graph.h"

/* file-scope __constant__ and __device__ variables */
#ifdef C2M_PARSE
template <class T> __host__ cudaError_t cudaMemcpyToSymbol(T& symbol, const void* src, size_t n, size_t offset = 0, enum cudaMemcpyKind kind = cudaMemcpyHostToDevice);
template <class T> __host__ cudaError_t cudaMemcpyFromSymbol(void* dst, const T& symbol, size_t n, size_t offset = 0, enum cudaMemcpyKind kind = cudaMemcpyDeviceToHost);
template <class T> __host__ cudaError_t cudaGetSymbolAddress(void** p, const T& symbol);
template <class T> __host__ cudaError_t cudaGetSymbolSize(size_t* n, const T& symbol);
template <class F> __host__ cudaError_t cudaFuncGetAttributes(struct cudaFuncAttributes* a, F* f);
extern "C" __host__ cudaError_t cudaConfigureCall(dim3 grid, dim3 block, size_t shared = 0, cudaStream_t stream = 0);
extern "C" __host__ unsigned __cudaPushCallConfiguration(dim3 grid, dim3 block, size_t shared = 0, cudaStream_t stream = 0);
#include "c2m_intrinsics.h"
#include "c2m_device_api.h"
#else
template <class T> inline cudaError_t cudaMemcpyToSymbol(T& symbol, const void* src, size_t n, size_t offset = 0, enum cudaMemcpyKind = cudaMemcpyHostToDevice) {
    return c2m::symbol_copy(&symbol, sizeof(T), offset, src, nullptr, n);
}
template <class T> inline cudaError_t cudaMemcpyFromSymbol(void* dst, const T& symbol, size_t n, size_t offset = 0, enum cudaMemcpyKind = cudaMemcpyDeviceToHost) {
    return c2m::symbol_copy(&symbol, sizeof(T), offset, nullptr, dst, n);
}
template <class T> inline cudaError_t cudaGetSymbolAddress(void** p, const T& symbol) { *p = c2m::symbol_address(&symbol, sizeof(T)); return cudaSuccess; }
template <class T> inline cudaError_t cudaGetSymbolSize(size_t* n, const T&) { *n = sizeof(T); return cudaSuccess; }
template <class F> inline cudaError_t cudaFuncGetAttributes(struct cudaFuncAttributes* a, F*) { memset(a, 0, sizeof *a); a->maxThreadsPerBlock = 1024; return cudaSuccess; }
/* device functions that shared __host__ __device__ code also calls on the CPU */
#include "c2m_intrinsics.h"
/* templates, so that a program's own version wins */
template <class T> inline float rsqrtf(T x) { return 1.0f / sqrtf((float)x); }
template <class T> inline T rsqrt(T x) { return T(1) / sqrt(x); }
/* NVIDIA's additions to math.h, in double, for shared code and for the CPU half of `cuda2metal check` */
namespace c2m {
/* erfc(z) = q for q in (0, 1/2], or erf(z) = 1 - q near the middle: Halley's method from a rough start */
inline double inverse_erfc(double q, double rest) {
    if (!(q > 0)) return q == 0 ? INFINITY : NAN;
    double z = q > 0.1 ? rest * 0.886 : sqrt(fmax(-log(q) - 0.5 * log(-3.2 * log(q)), 0.5));
    for (int i = 0; i < 30; ++i) {
        const double d = (q > 0.5 ? rest - erf(z) : erfc(z) - q) / (-1.12837916709551257390 * exp(-z * z)), next = z - d / (1 + z * d);
        if (next == z || !(next == next)) break;
        z = next;
    }
    return z;
}
}
template <class T> inline double erfinv(T x) { const double a = fabs((double)x); return copysign(c2m::inverse_erfc(1 - a, a), (double)x); }
template <class T> inline double erfcinv(T y) { const double v = (double)y; return v > 1 ? -c2m::inverse_erfc(2 - v, v - 1) : c2m::inverse_erfc(v, 1 - v); }
template <class T> inline double erfcx(T x) {
    const double v = (double)x, s = v * v;
    if (v < 20) return exp(s) * (1 + fma(v, v, -s)) * erfc(v);      /* x*x in two parts, so that exp keeps its digits */
    double sum = 0;
    for (int n = 10; n > 0; --n) sum = (1 + sum) * -(2 * n - 1) / (2 * s);
    return 0.56418958354775628695 / v * (1 + sum);
}
template <class T> inline double normcdf(T x) {
    const double v = (double)x, a = v * -0.70710678118654752440, e = fma(v, -0.70710678118654752440, -a) + v * 4.8336466567264567e-17;
    return 0.5 * (erfc(a) - (a > 1 ? 1.12837916709551257390 * exp(-a * a) * e : 0));
}
template <class T> inline double normcdfinv(T p) { return -1.41421356237309504880 * erfcinv(2 * (double)p); }
template <class T> inline float erfinvf(T x) { return (float)erfinv((float)x); }
template <class T> inline float erfcinvf(T x) { return (float)erfcinv((float)x); }
template <class T> inline float erfcxf(T x) { return (float)erfcx((float)x); }
template <class T> inline float normcdff(T x) { return (float)normcdf((float)x); }
template <class T> inline float normcdfinvf(T x) { return (float)normcdfinv((float)x); }
template <class T0, class T1> inline double rhypot(T0 x, T1 y) { return 1 / hypot((double)x, (double)y); }
template <class T0, class T1, class T2> inline double norm3d(T0 a, T1 b, T2 c) { return hypot(hypot((double)a, (double)b), (double)c); }
template <class T0, class T1, class T2, class T3> inline double norm4d(T0 a, T1 b, T2 c, T3 d) { return hypot(hypot((double)a, (double)b), hypot((double)c, (double)d)); }
template <class T0, class T1, class T2> inline double rnorm3d(T0 a, T1 b, T2 c) { return 1 / norm3d(a, b, c); }
template <class T0, class T1, class T2, class T3> inline double rnorm4d(T0 a, T1 b, T2 c, T3 d) { return 1 / norm4d(a, b, c, d); }
template <class T0, class T1> inline float rhypotf(T0 x, T1 y) { return (float)rhypot(x, y); }
template <class T0, class T1, class T2> inline float norm3df(T0 a, T1 b, T2 c) { return (float)norm3d(a, b, c); }
template <class T0, class T1, class T2, class T3> inline float norm4df(T0 a, T1 b, T2 c, T3 d) { return (float)norm4d(a, b, c, d); }
template <class T0, class T1, class T2> inline float rnorm3df(T0 a, T1 b, T2 c) { return (float)rnorm3d(a, b, c); }
template <class T0, class T1, class T2, class T3> inline float rnorm4df(T0 a, T1 b, T2 c, T3 d) { return (float)rnorm4d(a, b, c, d); }
template <class A, class B> constexpr typename std::common_type<A, B>::type min(A a, B b) { typedef typename std::common_type<A, B>::type T; return (T)b < (T)a ? (T)b : (T)a; }
template <class A, class B> constexpr typename std::common_type<A, B>::type max(A a, B b) { typedef typename std::common_type<A, B>::type T; return (T)a < (T)b ? (T)b : (T)a; }
template <class T> inline void sincosf(T x, float* s, float* c) { *s = sinf((float)x); *c = cosf((float)x); }
template <class T> inline void sincos(T x, double* s, double* c) { *s = sin((double)x); *c = cos((double)x); }
inline int __popc(unsigned int x) { return __builtin_popcount(x); }
inline int __clz(unsigned int x) { return x ? __builtin_clz(x) : 32; }
inline int __ffs(int x) { return __builtin_ffs(x); }
inline int __popcll(unsigned long long x) { return __builtin_popcountll(x); }
inline int __clzll(long long x) { return x ? __builtin_clzll(x) : 64; }
inline int __ffsll(long long x) { return __builtin_ffsll(x); }
inline float __uint_as_float(unsigned int x) { float r; memcpy(&r, &x, 4); return r; }
inline float __int_as_float(int x) { float r; memcpy(&r, &x, 4); return r; }
inline unsigned int __float_as_uint(float x) { unsigned int r; memcpy(&r, &x, 4); return r; }
inline int __float_as_int(float x) { int r; memcpy(&r, &x, 4); return r; }
#endif
#ifdef C2M_CHECK
#include "c2m_cpu.h"
#endif
