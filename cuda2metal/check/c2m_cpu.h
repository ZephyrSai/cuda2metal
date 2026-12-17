/* Runs CUDA kernels on the CPU, to compare with the GPU. Part of cuda2metal (MIT License).
 *
 * Only `make check` and `cuda2metal check` use this. The kernel's original source is compiled as ordinary C++. Each
 * thread of a block is a fiber (a stack of its own, switched by hand), so barriers, shared memory and warp
 * operations behave as they do on a GPU. */
#pragma once
#include <functional>
#include <initializer_list>
#include <math.h>
#include <stdio.h>
#include <string.h>

namespace c2m { namespace cpu {
struct Fiber {
    void* sp;
    uint3 thread;
    int lane, state;             /* 0 ready, 1 at a barrier, 2 at a warp operation, 3 finished */
    unsigned site, peers;        /* where the warp operation is in the source; which lanes arrived together */
    const void* value;
    size_t size;
    int vote, votes;
};
extern thread_local Fiber* me;
extern thread_local uint3 block;
extern thread_local dim3 block_dim, grid_dim;
extern thread_local char* shared_memory;
extern thread_local bool running;
void barrier(int vote);
/* all lanes of the warp that get here together swap values; returns 32 slots of 64 bytes */
struct slot { char b[64]; };
const slot* meet(const void* value, size_t size, unsigned site);
template <class T> T from_lane(const slot* all, int l) { T v; memcpy(&v, all[l].b, sizeof v); return v; }
/* in source order, because lanes that are behind have to catch up first */
inline unsigned site(const char* file, int line) { unsigned h = 0; while (*file) h = h * 31 + (unsigned char)*file++; return (unsigned)line << 10 | (h & 1023); }
}}
#define threadIdx (c2m::cpu::me->thread)
#define blockIdx (c2m::cpu::block)
#define blockDim (c2m::cpu::block_dim)
#define gridDim (c2m::cpu::grid_dim)
#define warpSize 32
#define C2M_SITE const char *f_ = __builtin_FILE(), int l_ = __builtin_LINE()
#define C2M_HERE c2m::cpu::site(f_, l_)

inline void __syncthreads() { c2m::cpu::barrier(0); }
inline int __syncthreads_count(int v) { c2m::cpu::barrier(v != 0); return c2m::cpu::me->votes; }
inline int __syncthreads_and(int v) { return __syncthreads_count(!v) == 0; }
inline int __syncthreads_or(int v) { return __syncthreads_count(v) != 0; }
inline void __threadfence() { __atomic_thread_fence(__ATOMIC_SEQ_CST); }
inline void __threadfence_block() { __threadfence(); }
inline void __threadfence_system() { __threadfence(); }
inline void __syncwarp(unsigned = ~0u, C2M_SITE) { char c = 0; c2m::cpu::meet(&c, 1, C2M_HERE); }

/* shuffles: a partner outside the segment, or not there, gives the caller's own value */
namespace c2m { namespace cpu {
template <class T> T fetch(T v, int from, bool ok, unsigned s) { const slot* all = meet(&v, sizeof v, s); return ok && (me->peers >> from & 1) ? from_lane<T>(all, from) : v; }
}}
template <class T> T __shfl_sync(unsigned, T v, int src, int w = 32, C2M_SITE) { const int at = c2m::cpu::me->lane; return c2m::cpu::fetch(v, (at & ~(w - 1)) | (src & (w - 1)), true, C2M_HERE); }
template <class T> T __shfl_down_sync(unsigned, T v, unsigned d, int w = 32, C2M_SITE) { const int at = c2m::cpu::me->lane, to = at + (int)d; return c2m::cpu::fetch(v, to & 31, to <= (at | (w - 1)), C2M_HERE); }
template <class T> T __shfl_up_sync(unsigned, T v, unsigned d, int w = 32, C2M_SITE) { const int at = c2m::cpu::me->lane, to = at - (int)d; return c2m::cpu::fetch(v, to & 31, to >= (at & ~(w - 1)), C2M_HERE); }
template <class T> T __shfl_xor_sync(unsigned, T v, unsigned x, int w = 32, C2M_SITE) { const int at = c2m::cpu::me->lane, to = at ^ (int)x; return c2m::cpu::fetch(v, to & 31, to <= (at | (w - 1)), C2M_HERE); }
template <class T> T __shfl(T v, int s, int w = 32, C2M_SITE) { return __shfl_sync(~0u, v, s, w, f_, l_); }
template <class T> T __shfl_down(T v, unsigned d, int w = 32, C2M_SITE) { return __shfl_down_sync(~0u, v, d, w, f_, l_); }
template <class T> T __shfl_up(T v, unsigned d, int w = 32, C2M_SITE) { return __shfl_up_sync(~0u, v, d, w, f_, l_); }
template <class T> T __shfl_xor(T v, unsigned x, int w = 32, C2M_SITE) { return __shfl_xor_sync(~0u, v, x, w, f_, l_); }
inline unsigned __ballot_sync(unsigned m, int p, C2M_SITE) { const char yes = p != 0; const c2m::cpu::slot* all = c2m::cpu::meet(&yes, 1, C2M_HERE); unsigned r = 0; for (int i = 0; i < 32; ++i) if ((c2m::cpu::me->peers >> i & 1) && all[i].b[0]) r |= 1u << i; return r & m; }
inline int __any_sync(unsigned m, int p, C2M_SITE) { return __ballot_sync(m, p, f_, l_) != 0; }
inline int __all_sync(unsigned m, int p, C2M_SITE) { const unsigned b = __ballot_sync(~0u, p, f_, l_); m &= c2m::cpu::me->peers; return (b & m) == m; }
inline unsigned __ballot(int p, C2M_SITE) { return __ballot_sync(~0u, p, f_, l_); }
inline int __any(int p, C2M_SITE) { return __any_sync(~0u, p, f_, l_); }
inline int __all(int p, C2M_SITE) { return __all_sync(~0u, p, f_, l_); }
inline unsigned __activemask(C2M_SITE) { __ballot_sync(~0u, 1, f_, l_); return c2m::cpu::me->peers; }
template <class T> unsigned __match_any_sync(unsigned m, T v, C2M_SITE) { const c2m::cpu::slot* all = c2m::cpu::meet(&v, sizeof v, C2M_HERE); unsigned r = 0; for (int i = 0; i < 32; ++i) if ((c2m::cpu::me->peers >> i & 1) && c2m::cpu::from_lane<T>(all, i) == v) r |= 1u << i; return r & m; }
template <class T> unsigned __match_all_sync(unsigned m, T v, int* same, C2M_SITE) { const unsigned r = __match_any_sync(~0u, v, f_, l_); m &= c2m::cpu::me->peers; *same = (r & m) == m; return *same ? m : 0; }

/* atomics: blocks run on several CPU cores at once, so these are real ones */
namespace c2m { namespace cpu {
template <class T, class F> T update(volatile T* p, F change) {
    T old, next;
    __atomic_load((T*)p, &old, __ATOMIC_RELAXED);
    do next = change(old); while (!__atomic_compare_exchange((T*)p, &old, &next, true, __ATOMIC_RELAXED, __ATOMIC_RELAXED));
    return old;
}
template <class T> struct same { typedef T type; };
}}
#define C2M_RMW(N, E)                                                                                                                         \
    template <class T> T N(T* p, typename c2m::cpu::same<T>::type v) { return c2m::cpu::update((volatile T*)p, [=](T old) { return (T)(E); }); } \
    template <class T> T N(volatile T* p, typename c2m::cpu::same<T>::type v) { return c2m::cpu::update(p, [=](T old) { return (T)(E); }); }
C2M_RMW(atomicAdd, old + v) C2M_RMW(atomicSub, old - v) C2M_RMW(atomicMin, v < old ? v : old) C2M_RMW(atomicMax, old < v ? v : old) C2M_RMW(atomicAnd, old & v) C2M_RMW(atomicOr, old | v) C2M_RMW(atomicXor, old ^ v)
C2M_RMW(atomicExch, ((void)old, v)) C2M_RMW(atomicInc, old >= v ? 0 : old + 1) C2M_RMW(atomicDec, old == 0 || old > v ? v : old - 1)
#undef C2M_RMW
template <class T> T atomicCAS(T* p, typename c2m::cpu::same<T>::type c, typename c2m::cpu::same<T>::type v) { __atomic_compare_exchange(p, &c, &v, false, __ATOMIC_RELAXED, __ATOMIC_RELAXED); return c; }
#define atomicAdd_system atomicAdd
#define atomicAdd_block atomicAdd
#define atomicExch_system atomicExch
#define atomicCAS_system atomicCAS
#define atomicMax_system atomicMax
#define atomicMin_system atomicMin
template <class T> T __nv_atomic_load_n(T* p, int) { T v; __atomic_load(p, &v, __ATOMIC_RELAXED); return v; }
template <class T> void __nv_atomic_store_n(T* p, T v, int) { __atomic_store(p, &v, __ATOMIC_RELAXED); }
#define __NV_ATOMIC_RELAXED 0
#define __NV_ATOMIC_ACQUIRE 2
#define __NV_ATOMIC_RELEASE 3
#define __NV_ATOMIC_ACQ_REL 4
#define __NV_ATOMIC_SEQ_CST 5

/* bits and numbers (the ones shared host code also uses are in cuda_runtime.h) */
inline int __popcll(unsigned long long x) { return __builtin_popcountll(x); }
inline int __clzll(long long x) { return x ? __builtin_clzll(x) : 64; }
inline int __ffsll(long long x) { return __builtin_ffsll(x); }
inline unsigned __brev(unsigned x) { return __builtin_bitreverse32(x); }
inline unsigned long long __brevll(unsigned long long x) { return __builtin_bitreverse64(x); }
inline int __mul24(int a, int b) { return (int)((unsigned)((int)((unsigned)a << 8) >> 8) * (unsigned)((int)((unsigned)b << 8) >> 8)); }
inline unsigned __umul24(unsigned a, unsigned b) { return (a & 0xffffff) * (b & 0xffffff); }
inline int __mulhi(int a, int b) { return (int)((long long)a * b >> 32); }
inline unsigned __umulhi(unsigned a, unsigned b) { return (unsigned)((unsigned long long)a * b >> 32); }
inline unsigned long long __umul64hi(unsigned long long a, unsigned long long b) { return (unsigned long long)((unsigned __int128)a * b >> 64); }
inline long long __mul64hi(long long a, long long b) { return (long long)((__int128)a * b >> 64); }
inline unsigned __sad(int a, int b, unsigned c) { return c + (a > b ? (unsigned)a - (unsigned)b : (unsigned)b - (unsigned)a); }
inline unsigned __usad(unsigned a, unsigned b, unsigned c) { return c + (a > b ? a - b : b - a); }
inline unsigned __byte_perm(unsigned x, unsigned y, unsigned s) { const unsigned long long v = (unsigned long long)y << 32 | x; unsigned r = 0; for (int i = 0; i < 4; ++i) r |= (unsigned)(v >> ((s >> (4 * i) & 7) * 8) & 255) << (8 * i); return r; }
inline unsigned __funnelshift_l(unsigned lo, unsigned hi, unsigned s) { s &= 31; return s ? hi << s | lo >> (32 - s) : hi; }
inline unsigned __funnelshift_r(unsigned lo, unsigned hi, unsigned s) { s &= 31; return s ? lo >> s | hi << (32 - s) : lo; }
inline int __float2int_rz(float x) { return (int)x; }
inline int __float2int_rn(float x) { return (int)rintf(x); }
inline int __float2int_rd(float x) { return (int)floorf(x); }
inline int __float2int_ru(float x) { return (int)ceilf(x); }
inline unsigned __float2uint_rz(float x) { return (unsigned)x; }
inline unsigned __float2uint_rn(float x) { return (unsigned)rintf(x); }
inline int __double2int_rz(double x) { return (int)x; }
inline int __double2int_rn(double x) { return (int)rint(x); }
inline int __double2int_rd(double x) { return (int)floor(x); }
inline int __double2int_ru(double x) { return (int)ceil(x); }
inline long long __double_as_longlong(double x) { long long r; memcpy(&r, &x, 8); return r; }
inline double __longlong_as_double(long long x) { double r; memcpy(&r, &x, 8); return r; }
inline int __double2hiint(double x) { return (int)(__double_as_longlong(x) >> 32); }
inline int __double2loint(double x) { return (int)__double_as_longlong(x); }
inline double __hiloint2double(int h, int l) { return __longlong_as_double((long long)((unsigned long long)(unsigned)h << 32 | (unsigned)l)); }
template <class T> T __ldg(const T* p) { return *p; }
template <class T> T __ldcg(const T* p) { return *p; }
template <class T> T __ldcs(const T* p) { return *p; }
template <class T> void __stcg(T* p, T v) { *p = v; }
template <class T> void __stcs(T* p, T v) { *p = v; }
/* macOS has its own __sinf and friends, so the quick versions get CUDA's names by macro */
#define __sinf sinf
#define __cosf cosf
#define __tanf tanf
#define __expf expf
#define __logf logf
#define __log2f log2f
#define __log10f log10f
#define __powf powf
inline float __fdividef(float x, float y) { return x / y; }
inline float __saturatef(float x) { return x > 0 ? x < 1 ? x : 1 : 0; }
inline float __fadd_rn(float x, float y) { return x + y; }
inline float __fsub_rn(float x, float y) { return x - y; }
inline float __fmul_rn(float x, float y) { return x * y; }
inline float __fdiv_rn(float x, float y) { return x / y; }
inline float __fsqrt_rn(float x) { return sqrtf(x); }
inline float __frsqrt_rn(float x) { return 1 / sqrtf(x); }
inline float __frcp_rn(float x) { return 1 / x; }
inline double __drcp_rn(double x) { return 1 / x; }
inline float __fmaf_rn(float x, float y, float z) { return fmaf(x, y, z); }
inline float rcbrtf(float x) { return 1 / cbrtf(x); }
inline float exp10f(float x) { return __exp10f(x); }
inline double exp10(double x) { return __exp10(x); }
inline float sinpif(float x) { return __sinpif(x); }
inline float cospif(float x) { return __cospif(x); }
inline void sincospif(float x, float* s, float* c) { *s = __sinpif(x); *c = __cospif(x); }
inline long long clock64() { return 0; }
/* a kernel's printf would otherwise appear twice */
#define printf(...) (c2m::cpu::running ? 0 : ::printf(__VA_ARGS__))

/* kernels that read textures are not checked; these only let the file compile */
template <class T> T tex1D(cudaTextureObject_t, float) { abort(); }
template <class T> T tex1Dfetch(cudaTextureObject_t, int) { abort(); }
template <class T> T tex2D(cudaTextureObject_t, float, float) { abort(); }
template <class T> T tex2DLod(cudaTextureObject_t, float, float, float) { abort(); }
template <class T> T tex3D(cudaTextureObject_t, float, float, float) { abort(); }

/* ------------------------------------------------------------------ comparing */
namespace c2m { namespace check {
/* how to compare what a pointer leads to: "stride:kind offset kind offset ..." with f float, d double, h half, b bfloat, l a 64-bit integer, i anything else */
template <class T> struct kind { static const char* of() { return ""; } };
#define C2M_KIND(T, S) template <> struct kind<T> { static const char* of() { return S; } };
C2M_KIND(float, "4:f0") C2M_KIND(float2, "8:f0f4") C2M_KIND(float3, "12:f0f4f8") C2M_KIND(float4, "16:f0f4f8f12") C2M_KIND(double, "8:d0") C2M_KIND(double2, "16:d0d8") C2M_KIND(double3, "24:d0d8d16") C2M_KIND(double4, "32:d0d8d16d24")
C2M_KIND(int, "4:i") C2M_KIND(unsigned, "4:i") C2M_KIND(char, "1:i") C2M_KIND(signed char, "1:i") C2M_KIND(unsigned char, "1:i") C2M_KIND(short, "2:i") C2M_KIND(unsigned short, "2:i") C2M_KIND(long, "8:l") C2M_KIND(unsigned long, "8:l")
C2M_KIND(long long, "8:l") C2M_KIND(unsigned long long, "8:l") C2M_KIND(bool, "1:i") C2M_KIND(int2, "8:i") C2M_KIND(int3, "12:i") C2M_KIND(int4, "16:i") C2M_KIND(uint2, "8:i") C2M_KIND(uint3, "12:i") C2M_KIND(uint4, "16:i") C2M_KIND(uchar4, "4:i")
#undef C2M_KIND
struct watched { const void* p; const char *name, *spec; };
template <class T> watched watch(const T* p, const char* name, const char* spec = nullptr) { return {p, name, spec ? spec : kind<typename std::remove_const<T>::type>::of()}; }

/* runs the CPU version and puts the memory back; false if the GPU should not be given this launch */
bool before(const std::string& kernel, const launch& at, const std::function<void()>& thread, std::initializer_list<arg> symbols);
/* waits for the GPU and compares */
void after(const std::string& kernel, std::initializer_list<watched> pointers);
bool skipped(const std::string& kernel, const char* why);
}}
