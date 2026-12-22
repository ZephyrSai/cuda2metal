/* nvToolsExt.h for macOS: names for a profiler that is not there, so nothing happens. Part of cuda2metal (MIT License). */
#pragma once
#include <stdint.h>
#ifdef __CUDACC__
#define C2M_NVTX __attribute__((host)) inline
#else
#define C2M_NVTX inline
#endif
#define NVTX_VERSION 3
enum { NVTX_COLOR_UNKNOWN = 0, NVTX_COLOR_ARGB = 1, NVTX_MESSAGE_UNKNOWN = 0, NVTX_MESSAGE_TYPE_ASCII = 1, NVTX_MESSAGE_TYPE_UNICODE = 2, NVTX_PAYLOAD_UNKNOWN = 0, NVTX_PAYLOAD_TYPE_UNSIGNED_INT64 = 1, NVTX_PAYLOAD_TYPE_INT64 = 2, NVTX_PAYLOAD_TYPE_DOUBLE = 3 };
typedef union { const char* ascii; const wchar_t* unicode; } nvtxMessageValue_t;
typedef struct { uint16_t version, size; uint32_t category; int32_t colorType; uint32_t color; int32_t payloadType, reserved0; union { uint64_t ullValue; int64_t llValue; double dValue; } payload; int32_t messageType; nvtxMessageValue_t message; } nvtxEventAttributes_t;
#define NVTX_EVENT_ATTRIB_STRUCT_SIZE ((uint16_t)sizeof(nvtxEventAttributes_t))
typedef uint64_t nvtxRangeId_t;
typedef struct c2mNvtxDomain* nvtxDomainHandle_t;
C2M_NVTX int nvtxRangePushA(const char*) { return 0; }
C2M_NVTX int nvtxRangePushEx(const nvtxEventAttributes_t*) { return 0; }
C2M_NVTX int nvtxRangePop() { return 0; }
C2M_NVTX nvtxRangeId_t nvtxRangeStartA(const char*) { return 0; }
C2M_NVTX nvtxRangeId_t nvtxRangeStartEx(const nvtxEventAttributes_t*) { return 0; }
C2M_NVTX void nvtxRangeEnd(nvtxRangeId_t) {}
C2M_NVTX void nvtxMarkA(const char*) {}
C2M_NVTX void nvtxMarkEx(const nvtxEventAttributes_t*) {}
C2M_NVTX void nvtxNameOsThreadA(uint32_t, const char*) {}
C2M_NVTX void nvtxNameCategoryA(uint32_t, const char*) {}
C2M_NVTX nvtxDomainHandle_t nvtxDomainCreateA(const char*) { return 0; }
C2M_NVTX void nvtxDomainDestroy(nvtxDomainHandle_t) {}
C2M_NVTX int nvtxDomainRangePushEx(nvtxDomainHandle_t, const nvtxEventAttributes_t*) { return 0; }
C2M_NVTX int nvtxDomainRangePop(nvtxDomainHandle_t) { return 0; }
#define nvtxRangePush nvtxRangePushA
#define nvtxRangeStart nvtxRangeStartA
#define nvtxMark nvtxMarkA
