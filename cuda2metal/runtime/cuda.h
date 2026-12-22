/* The CUDA driver API on top of the runtime. Part of cuda2metal (MIT License).
 * There is one device and one context. cuModuleLoad("path/name.ptx") finds the kernels of name.cu, translated with the program:
 * no PTX is read. Everything else is the runtime call with the same meaning. */
#pragma once
#include "cuda_runtime.h"

typedef enum cudaError_enum {
    CUDA_SUCCESS = 0, CUDA_ERROR_INVALID_VALUE = 1, CUDA_ERROR_OUT_OF_MEMORY = 2, CUDA_ERROR_NOT_INITIALIZED = 3, CUDA_ERROR_DEINITIALIZED = 4,
    CUDA_ERROR_NO_DEVICE = 100, CUDA_ERROR_INVALID_DEVICE = 101, CUDA_ERROR_INVALID_IMAGE = 200, CUDA_ERROR_INVALID_CONTEXT = 201, CUDA_ERROR_INVALID_PTX = 218,
    CUDA_ERROR_FILE_NOT_FOUND = 301, CUDA_ERROR_INVALID_HANDLE = 400, CUDA_ERROR_NOT_FOUND = 500, CUDA_ERROR_NOT_READY = 600, CUDA_ERROR_ILLEGAL_ADDRESS = 700,
    CUDA_ERROR_LAUNCH_OUT_OF_RESOURCES = 701, CUDA_ERROR_LAUNCH_TIMEOUT = 702, CUDA_ERROR_ASSERT = 710, CUDA_ERROR_LAUNCH_FAILED = 719, CUDA_ERROR_NOT_SUPPORTED = 801, CUDA_ERROR_UNKNOWN = 999
} CUresult;
typedef unsigned long long CUdeviceptr;
typedef int CUdevice;
typedef struct c2mContext* CUcontext;
typedef struct c2mModule* CUmodule;
typedef struct c2mFunction* CUfunction;
typedef cudaStream_t CUstream;
typedef cudaEvent_t CUevent;
typedef cudaHostFn_t CUhostFn;
typedef enum { CU_CTX_SCHED_AUTO = 0, CU_CTX_SCHED_SPIN = 1, CU_CTX_SCHED_YIELD = 2, CU_CTX_SCHED_BLOCKING_SYNC = 4, CU_CTX_MAP_HOST = 8 } CUctx_flags;
typedef enum { CU_STREAM_DEFAULT = 0, CU_STREAM_NON_BLOCKING = 1 } CUstream_flags;
typedef enum { CU_EVENT_DEFAULT = 0, CU_EVENT_BLOCKING_SYNC = 1, CU_EVENT_DISABLE_TIMING = 2 } CUevent_flags;
typedef enum { CU_JIT_MAX_REGISTERS = 0, CU_JIT_THREADS_PER_BLOCK, CU_JIT_WALL_TIME, CU_JIT_INFO_LOG_BUFFER, CU_JIT_INFO_LOG_BUFFER_SIZE_BYTES, CU_JIT_ERROR_LOG_BUFFER, CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES, CU_JIT_OPTIMIZATION_LEVEL, CU_JIT_TARGET = 9 } CUjit_option;
typedef enum {
    CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_BLOCK = 1, CU_DEVICE_ATTRIBUTE_MAX_BLOCK_DIM_X, CU_DEVICE_ATTRIBUTE_MAX_BLOCK_DIM_Y, CU_DEVICE_ATTRIBUTE_MAX_BLOCK_DIM_Z,
    CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_X, CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_Y, CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_Z, CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK,
    CU_DEVICE_ATTRIBUTE_TOTAL_CONSTANT_MEMORY, CU_DEVICE_ATTRIBUTE_WARP_SIZE, CU_DEVICE_ATTRIBUTE_MAX_PITCH, CU_DEVICE_ATTRIBUTE_MAX_REGISTERS_PER_BLOCK, CU_DEVICE_ATTRIBUTE_CLOCK_RATE,
    CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT = 16, CU_DEVICE_ATTRIBUTE_INTEGRATED = 18, CU_DEVICE_ATTRIBUTE_CAN_MAP_HOST_MEMORY = 19, CU_DEVICE_ATTRIBUTE_CONCURRENT_KERNELS = 31,
    CU_DEVICE_ATTRIBUTE_UNIFIED_ADDRESSING = 41, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR = 75, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR = 76, CU_DEVICE_ATTRIBUTE_MANAGED_MEMORY = 83
} CUdevice_attribute;
typedef enum { CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK = 0, CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES, CU_FUNC_ATTRIBUTE_CONST_SIZE_BYTES, CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES, CU_FUNC_ATTRIBUTE_NUM_REGS } CUfunction_attribute;
#define CU_MEMHOSTALLOC_PORTABLE 1
#define CU_MEMHOSTALLOC_DEVICEMAP 2
#define CU_MEMHOSTALLOC_WRITECOMBINED 4
#define CU_MEM_ATTACH_GLOBAL 1
#define CU_LAUNCH_PARAM_END ((void*)0)
#define CU_LAUNCH_PARAM_BUFFER_POINTER ((void*)1)
#define CU_LAUNCH_PARAM_BUFFER_SIZE ((void*)2)

#ifdef C2M_PARSE
#define C2M_CU(declaration, ...) extern "C" __host__ CUresult declaration;
#else
#define C2M_CU(declaration, ...) inline CUresult declaration { __VA_ARGS__ }
namespace c2m {
inline CUresult cu(cudaError_t e) {
    if (e == cudaSuccess) return CUDA_SUCCESS;
    if (e != cudaErrorNotReady) cudaGetLastError();             /* the driver API does not leave errors behind for the runtime API */
    return e == cudaErrorInvalidDeviceFunction ? CUDA_ERROR_INVALID_HANDLE : e == cudaErrorInvalidConfiguration || e == cudaErrorInvalidPitchValue || e == cudaErrorInvalidDevicePointer ? CUDA_ERROR_INVALID_VALUE : (CUresult)e;
}
inline CUcontext one_context() { static int c; return (CUcontext)&c; }
inline CUresult no_ptx() { fputs("cuda2metal: this program loads PTX or cubin code from memory. Metal cannot run it: load the module by file name, and translate its .cu file with the program\n", stderr); return CUDA_ERROR_INVALID_IMAGE; }
}
#endif
#define C2M_PTR(p) ((void*)(p))

C2M_CU(cuInit(unsigned int), int n; return c2m::cu(cudaGetDeviceCount(&n));)
C2M_CU(cuDriverGetVersion(int* v), *v = 12000; return CUDA_SUCCESS;)
C2M_CU(cuGetErrorString(CUresult e, const char** s), *s = cudaGetErrorString((cudaError_t)e); return CUDA_SUCCESS;)
C2M_CU(cuGetErrorName(CUresult e, const char** s), *s = cudaGetErrorName((cudaError_t)e); return CUDA_SUCCESS;)
C2M_CU(cuDeviceGet(CUdevice* d, int n), if (n) return CUDA_ERROR_INVALID_DEVICE; *d = 0; return CUDA_SUCCESS;)
C2M_CU(cuDeviceGetCount(int* n), return c2m::cu(cudaGetDeviceCount(n));)
C2M_CU(cuDeviceGetName(char* s, int n, CUdevice d), cudaDeviceProp p; CUresult r = c2m::cu(cudaGetDeviceProperties(&p, d)); if (!r) snprintf(s, n, "%s", p.name); return r;)
C2M_CU(cuDeviceTotalMem(size_t* n, CUdevice d), cudaDeviceProp p; CUresult r = c2m::cu(cudaGetDeviceProperties(&p, d)); if (!r) *n = p.totalGlobalMem; return r;)
C2M_CU(cuDeviceGetAttribute(int* v, CUdevice_attribute a, CUdevice d), return c2m::cu(cudaDeviceGetAttribute(v, (enum cudaDeviceAttr)a, d));)
C2M_CU(cuDeviceComputeCapability(int* major, int* minor, CUdevice), *major = 8; *minor = 0; return CUDA_SUCCESS;)
C2M_CU(cuDevicePrimaryCtxRetain(CUcontext* c, CUdevice), *c = c2m::one_context(); return CUDA_SUCCESS;)
C2M_CU(cuDevicePrimaryCtxRelease(CUdevice), return CUDA_SUCCESS;)
C2M_CU(cuCtxCreate(CUcontext* c, unsigned int, CUdevice), *c = c2m::one_context(); return CUDA_SUCCESS;)
C2M_CU(cuCtxDestroy(CUcontext), return c2m::cu(cudaDeviceSynchronize());)
C2M_CU(cuCtxSetCurrent(CUcontext), return CUDA_SUCCESS;)
C2M_CU(cuCtxGetCurrent(CUcontext* c), *c = c2m::one_context(); return CUDA_SUCCESS;)
C2M_CU(cuCtxPushCurrent(CUcontext), return CUDA_SUCCESS;)
C2M_CU(cuCtxPopCurrent(CUcontext* c), if (c) *c = c2m::one_context(); return CUDA_SUCCESS;)
C2M_CU(cuCtxDetach(CUcontext), return CUDA_SUCCESS;)
C2M_CU(cuCtxGetDevice(CUdevice* d), *d = 0; return CUDA_SUCCESS;)
C2M_CU(cuCtxSynchronize(void), return c2m::cu(cudaDeviceSynchronize());)

C2M_CU(cuModuleLoad(CUmodule* m, const char* file), *m = (CUmodule)c2m::module(file); return *m ? CUDA_SUCCESS : CUDA_ERROR_FILE_NOT_FOUND;)
C2M_CU(cuModuleLoadData(CUmodule*, const void*), return c2m::no_ptx();)
C2M_CU(cuModuleLoadDataEx(CUmodule*, const void*, unsigned int, CUjit_option*, void**), return c2m::no_ptx();)
C2M_CU(cuModuleLoadFatBinary(CUmodule*, const void*), return c2m::no_ptx();)
C2M_CU(cuModuleUnload(CUmodule), return c2m::cu(cudaDeviceSynchronize());)
C2M_CU(cuModuleGetFunction(CUfunction* f, CUmodule m, const char* name), size_t n; *f = (CUfunction)c2m::module_item::find((const char*)m, name, &n); return *f && !n ? CUDA_SUCCESS : CUDA_ERROR_NOT_FOUND;)
C2M_CU(cuModuleGetGlobal(CUdeviceptr* p, size_t* size, CUmodule m, const char* name), size_t n; const void* v = c2m::module_item::find((const char*)m, name, &n); if (!v || !n) return CUDA_ERROR_NOT_FOUND; if (p) *p = (CUdeviceptr)c2m::symbol_address(v, n); if (size) *size = n; return CUDA_SUCCESS;)
C2M_CU(cuFuncGetAttribute(int* v, CUfunction_attribute a, CUfunction), *v = a == CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK ? 1024 : 0; return CUDA_SUCCESS;)
C2M_CU(cuLaunchKernel(CUfunction f, unsigned int gx, unsigned int gy, unsigned int gz, unsigned int bx, unsigned int by, unsigned int bz, unsigned int shared, CUstream s, void** args, void** extra),
       if (extra && extra[0]) return CUDA_ERROR_NOT_SUPPORTED;
       return c2m::cu(cudaLaunchKernel((const void*)f, dim3(gx, gy, gz), dim3(bx, by, bz), args, shared, s));)

C2M_CU(cuMemAlloc(CUdeviceptr* p, size_t n), return c2m::cu(n ? cudaMalloc((void**)p, n) : cudaErrorInvalidValue);)
C2M_CU(cuMemAllocManaged(CUdeviceptr* p, size_t n, unsigned int f), return c2m::cu(cudaMallocManaged((void**)p, n, f));)
C2M_CU(cuMemAllocHost(void** p, size_t n), return c2m::cu(cudaHostAlloc(p, n, 0));)
C2M_CU(cuMemHostAlloc(void** p, size_t n, unsigned int f), return c2m::cu(cudaHostAlloc(p, n, f));)
C2M_CU(cuMemHostGetDevicePointer(CUdeviceptr* d, void* p, unsigned int f), return c2m::cu(cudaHostGetDevicePointer((void**)d, p, f));)
C2M_CU(cuMemAllocPitch(CUdeviceptr* p, size_t* pitch, size_t w, size_t h, unsigned int), return c2m::cu(cudaMallocPitch((void**)p, pitch, w, h));)
C2M_CU(cuMemFree(CUdeviceptr p), return c2m::cu(cudaFree(C2M_PTR(p)));)
C2M_CU(cuMemFreeHost(void* p), return c2m::cu(cudaFreeHost(p));)
C2M_CU(cuMemGetInfo(size_t* f, size_t* t), return c2m::cu(cudaMemGetInfo(f, t));)
C2M_CU(cuMemcpy(CUdeviceptr d, CUdeviceptr s, size_t n), return c2m::cu(cudaMemcpy(C2M_PTR(d), C2M_PTR(s), n, cudaMemcpyDefault));)
C2M_CU(cuMemcpyHtoD(CUdeviceptr d, const void* s, size_t n), return c2m::cu(cudaMemcpy(C2M_PTR(d), s, n, cudaMemcpyHostToDevice));)
C2M_CU(cuMemcpyDtoH(void* d, CUdeviceptr s, size_t n), return c2m::cu(cudaMemcpy(d, C2M_PTR(s), n, cudaMemcpyDeviceToHost));)
C2M_CU(cuMemcpyDtoD(CUdeviceptr d, CUdeviceptr s, size_t n), return c2m::cu(cudaMemcpy(C2M_PTR(d), C2M_PTR(s), n, cudaMemcpyDeviceToDevice));)
C2M_CU(cuMemcpyAsync(CUdeviceptr d, CUdeviceptr s, size_t n, CUstream t), return c2m::cu(cudaMemcpyAsync(C2M_PTR(d), C2M_PTR(s), n, cudaMemcpyDefault, t));)
C2M_CU(cuMemcpyHtoDAsync(CUdeviceptr d, const void* s, size_t n, CUstream t), return c2m::cu(cudaMemcpyAsync(C2M_PTR(d), s, n, cudaMemcpyHostToDevice, t));)
C2M_CU(cuMemcpyDtoHAsync(void* d, CUdeviceptr s, size_t n, CUstream t), return c2m::cu(cudaMemcpyAsync(d, C2M_PTR(s), n, cudaMemcpyDeviceToHost, t));)
C2M_CU(cuMemcpyDtoDAsync(CUdeviceptr d, CUdeviceptr s, size_t n, CUstream t), return c2m::cu(cudaMemcpyAsync(C2M_PTR(d), C2M_PTR(s), n, cudaMemcpyDeviceToDevice, t));)
C2M_CU(cuMemsetD8(CUdeviceptr p, unsigned char v, size_t n), return c2m::cu(c2m::set_elements(C2M_PTR(p), v, 1, n, 0));)
C2M_CU(cuMemsetD16(CUdeviceptr p, unsigned short v, size_t n), return c2m::cu(c2m::set_elements(C2M_PTR(p), v, 2, n, 0));)
C2M_CU(cuMemsetD32(CUdeviceptr p, unsigned int v, size_t n), return c2m::cu(c2m::set_elements(C2M_PTR(p), v, 4, n, 0));)
C2M_CU(cuMemsetD8Async(CUdeviceptr p, unsigned char v, size_t n, CUstream s), return c2m::cu(c2m::set_elements(C2M_PTR(p), v, 1, n, s));)
C2M_CU(cuMemsetD32Async(CUdeviceptr p, unsigned int v, size_t n, CUstream s), return c2m::cu(c2m::set_elements(C2M_PTR(p), v, 4, n, s));)

C2M_CU(cuStreamCreate(CUstream* s, unsigned int f), return c2m::cu(cudaStreamCreateWithFlags(s, f));)
C2M_CU(cuStreamDestroy(CUstream s), return c2m::cu(cudaStreamDestroy(s));)
C2M_CU(cuStreamSynchronize(CUstream s), return c2m::cu(cudaStreamSynchronize(s));)
C2M_CU(cuStreamQuery(CUstream s), return c2m::cu(cudaStreamQuery(s));)
C2M_CU(cuStreamWaitEvent(CUstream s, CUevent e, unsigned int f), return c2m::cu(cudaStreamWaitEvent(s, e, f));)
C2M_CU(cuLaunchHostFunc(CUstream s, CUhostFn f, void* u), return c2m::cu(cudaLaunchHostFunc(s, f, u));)
C2M_CU(cuEventCreate(CUevent* e, unsigned int f), return c2m::cu(cudaEventCreateWithFlags(e, f));)
C2M_CU(cuEventRecord(CUevent e, CUstream s), return c2m::cu(cudaEventRecord(e, s));)
C2M_CU(cuEventQuery(CUevent e), return c2m::cu(cudaEventQuery(e));)
C2M_CU(cuEventSynchronize(CUevent e), return c2m::cu(cudaEventSynchronize(e));)
C2M_CU(cuEventElapsedTime(float* ms, CUevent a, CUevent b), return c2m::cu(cudaEventElapsedTime(ms, a, b));)
C2M_CU(cuEventDestroy(CUevent e), return c2m::cu(cudaEventDestroy(e));)
#undef C2M_CU
#undef C2M_PTR
