/* CUDA's built-in device functions for the Metal Shading Language.
 * Part of cuda2metal (MIT License, https://github.com/ZephyrSai/cuda2metal).
 *
 * Translated kernels include this so that names such as __syncthreads, atomicAdd and sqrtf keep CUDA's meaning.
 * Most entries are one line; docs/porting-guide.md lists the native Metal spelling of each if you want to
 * replace them. Copy the file into your project and delete what you do not use.
 *
 * Compile with -fno-fast-math: CUDA keeps NaN, infinity and evaluation order unless told otherwise. */
#pragma once
#include <metal_stdlib>
using namespace metal;

/* ------------------------------------------------------------------ constants */
#define warpSize 32
#ifndef NULL
#define NULL nullptr
#endif
#undef assert
#define assert(x) ((void)0)
#define printf(...) os_log_default.log(__VA_ARGS__)
#define __restrict__ __restrict
#undef M_PI
#undef M_E
#undef M_SQRT2
#undef M_PI_2
#undef M_PI_4
#undef M_1_PI
#undef M_2_PI
#undef M_LN2
#undef M_LN10
#undef M_SQRT1_2
#undef M_2_SQRTPI
#undef M_LOG2E
#undef M_LOG10E
#define M_E 2.71828182845904523536
#define M_LOG2E 1.44269504088896340736
#define M_LOG10E 0.434294481903251827651
#define M_LN2 0.693147180559945309417
#define M_LN10 2.30258509299404568402
#define M_PI 3.14159265358979323846
#define M_PI_2 1.57079632679489661923
#define M_PI_4 0.785398163397448309616
#define M_1_PI 0.318309886183790671538
#define M_2_PI 0.636619772367581343076
#define M_2_SQRTPI 1.12837916709551257390
#define M_SQRT2 1.41421356237309504880
#define M_SQRT1_2 0.707106781186547524401
#define CUDART_PI_F 3.141592654f
#ifndef HUGE_VALF
#define HUGE_VALF INFINITY
#endif
#ifndef UINT64_C
#define UINT64_C(x) x##ul
#define INT64_C(x) x##l
#define UINT32_C(x) x##u
#define INT32_C(x) x
#endif
#ifndef UINT32_MAX
#define UINT32_MAX 4294967295u
#endif
#ifndef INT32_MAX
#define INT32_MAX 2147483647
#endif
#ifndef UINT64_MAX
#define UINT64_MAX 18446744073709551615ul
#endif
#ifndef INT64_MAX
#define INT64_MAX 9223372036854775807l
#endif
#ifndef RAND_MAX
#define RAND_MAX 2147483647
#endif

/* ------------------------------------------------------------------ types */
typedef half __half;
typedef half2 __half2;
typedef bfloat __nv_bfloat16;
typedef bfloat2 __nv_bfloat162;
typedef bfloat nv_bfloat16;
typedef bfloat2 nv_bfloat162;
typedef long longlong;
typedef ulong ulonglong;
typedef long2 longlong2;
typedef ulong2 ulonglong2;
typedef uint u_int32_t;
typedef ulong u_int64_t;
#define C2M_ONE(T, S) struct T##1 { S x; }; inline T##1 make_##T##1(S x) { T##1 r; r.x = x; return r; }
C2M_ONE(char, char) C2M_ONE(uchar, uchar) C2M_ONE(short, short) C2M_ONE(ushort, ushort) C2M_ONE(int, int) C2M_ONE(uint, uint) C2M_ONE(float, float)
C2M_ONE(long, long) C2M_ONE(ulong, ulong) C2M_ONE(longlong, long) C2M_ONE(ulonglong, ulong)
#undef C2M_ONE
/* CUDA's 3-component vectors are tightly packed, so they become Metal's packed_ types */
#define C2M_MAKE(T, S)                                                                   \
    inline T##2 make_##T##2(S x, S y) { return T##2(x, y); }                             \
    inline packed_##T##3 make_##T##3(S x, S y, S z) { return packed_##T##3(x, y, z); }   \
    inline T##4 make_##T##4(S x, S y, S z, S w) { return T##4(x, y, z, w); }
C2M_MAKE(char, char) C2M_MAKE(uchar, uchar) C2M_MAKE(short, short) C2M_MAKE(ushort, ushort) C2M_MAKE(int, int) C2M_MAKE(uint, uint) C2M_MAKE(float, float)
C2M_MAKE(long, long) C2M_MAKE(ulong, ulong)
#undef C2M_MAKE
inline long2 make_longlong2(long x, long y) { return long2(x, y); }
inline ulong2 make_ulonglong2(ulong x, ulong y) { return ulong2(x, y); }
inline packed_long3 make_longlong3(long x, long y, long z) { return packed_long3(x, y, z); }
inline packed_ulong3 make_ulonglong3(ulong x, ulong y, ulong z) { return packed_ulong3(x, y, z); }
inline long4 make_longlong4(long x, long y, long z, long w) { return long4(x, y, z, w); }
inline ulong4 make_ulonglong4(ulong x, ulong y, ulong z, ulong w) { return ulong4(x, y, z, w); }

namespace c2m {
template <class T> struct remove_space { typedef T type; };
template <class T> struct remove_space<device T> { typedef T type; };
template <class T> struct remove_space<threadgroup T> { typedef T type; };
template <class T> struct remove_space<constant T> { typedef T type; };
/* a pointer kept in a buffer (Metal refuses device T* device* there, but takes a struct with a pointer in it) */
template <class P> struct ptr {
    P p;
    ptr() thread = default;
    ptr(P q) : p(q) {}
    operator P() const thread { return p; }
    operator P() const device { return p; }
    operator P() const constant { return p; }
};
}

/* ------------------------------------------------------------------ synchronisation */
inline void __syncthreads() { threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup); }
inline void __syncwarp(uint = 0xffffffffu) { simdgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup); }
inline void __threadfence() { atomic_thread_fence(mem_flags::mem_device | mem_flags::mem_threadgroup, memory_order_seq_cst, thread_scope_device); }
inline void __threadfence_system() { __threadfence(); }
inline void __threadfence_block() { atomic_thread_fence(mem_flags::mem_device | mem_flags::mem_threadgroup, memory_order_seq_cst, thread_scope_threadgroup); }

/* Safe mode (cuda2metal run, or port --guard): every loop counts its steps and ends when a thread has made too many.
 * The GPU also draws the screen, and macOS does not reliably stop a kernel that never ends: without this, one endless
 * loop can freeze the whole Mac. Loops that contain a barrier are counted in rounds, the same for every thread, so that
 * no thread is left waiting for one that has gone. The runtime reports a stopped kernel as cudaErrorLaunchTimeout. */
#ifndef C2M_MAX_STEPS
#define C2M_MAX_STEPS 2000000
#endif
namespace c2m {
struct guard {
    device atomic_uint* flag;
    uint steps, rounds;
    bool tripped() const thread { return flag && atomic_load_explicit(flag, memory_order_relaxed) != 0; }
    void trip() thread { if (flag) atomic_store_explicit(flag, 1u, memory_order_relaxed); }
    /* one thread looks, so that the whole block agrees */
    bool stopped(threadgroup uint& shared, uint index) const thread {
        if (index == 0) shared = tripped();
        threadgroup_barrier(mem_flags::mem_threadgroup);
        return shared != 0;
    }
    bool stop() thread {
        if (steps >= C2M_MAX_STEPS) return true;
        ++steps;
        if (steps == C2M_MAX_STEPS) trip();
        else if ((steps & 1023) == 0 && tripped()) steps = C2M_MAX_STEPS;      /* another thread got there first */
        return steps >= C2M_MAX_STEPS;
    }
    bool round() thread {
        if (rounds >= C2M_MAX_STEPS / 8) return true;
        if (++rounds < C2M_MAX_STEPS / 8) return false;
        trip();
        return true;
    }
};
}

/* barriers that also count votes; the translator passes one shared counter */
inline int __syncthreads_count(threadgroup atomic_uint* votes, int vote) {
    __syncthreads();
    atomic_store_explicit(votes, 0u, memory_order_relaxed);
    __syncthreads();
    if (vote) atomic_fetch_add_explicit(votes, 1u, memory_order_relaxed);
    __syncthreads();
    const int n = (int)atomic_load_explicit(votes, memory_order_relaxed);
    __syncthreads();
    return n;
}
inline int __syncthreads_and(threadgroup atomic_uint* votes, int vote) { return __syncthreads_count(votes, !vote) == 0; }
inline int __syncthreads_or(threadgroup atomic_uint* votes, int vote) { return __syncthreads_count(votes, vote) != 0; }

/* ------------------------------------------------------------------ atomics: relaxed, return the old value */
#define C2M_ATOMIC32(AS, T, AT)                                                                                                        \
    inline T atomicAdd(AS T* p, T v) { return atomic_fetch_add_explicit((AS AT*)p, v, memory_order_relaxed); }                          \
    inline T atomicSub(AS T* p, T v) { return atomic_fetch_sub_explicit((AS AT*)p, v, memory_order_relaxed); }                          \
    inline T atomicMin(AS T* p, T v) { return atomic_fetch_min_explicit((AS AT*)p, v, memory_order_relaxed); }                          \
    inline T atomicMax(AS T* p, T v) { return atomic_fetch_max_explicit((AS AT*)p, v, memory_order_relaxed); }                          \
    inline T atomicAnd(AS T* p, T v) { return atomic_fetch_and_explicit((AS AT*)p, v, memory_order_relaxed); }                          \
    inline T atomicOr(AS T* p, T v) { return atomic_fetch_or_explicit((AS AT*)p, v, memory_order_relaxed); }                            \
    inline T atomicXor(AS T* p, T v) { return atomic_fetch_xor_explicit((AS AT*)p, v, memory_order_relaxed); }                          \
    inline T atomicExch(AS T* p, T v) { return atomic_exchange_explicit((AS AT*)p, v, memory_order_relaxed); }                          \
    inline T atomicCAS(AS T* p, T expect, T v) {                                                                                        \
        T e = expect;                                                                                                                  \
        while (!atomic_compare_exchange_weak_explicit((AS AT*)p, &e, v, memory_order_relaxed, memory_order_relaxed) && e == expect) {}  \
        return e;                                                                                                                      \
    }
/* CUDA's wrapping counters, and float operations Metal does not have, are compare-and-swap loops */
#define C2M_ATOMIC_LOOP(AS, T, NAME, EXPR)                                                                                             \
    inline T NAME(AS T* p, T v) {                                                                                                      \
        uint e = atomic_load_explicit((AS atomic_uint*)p, memory_order_relaxed);                                                        \
        for (;;) {                                                                                                                     \
            const T old = as_type<T>(e);                                                                                               \
            const T next = EXPR;                                                                                                       \
            if (atomic_compare_exchange_weak_explicit((AS atomic_uint*)p, &e, as_type<uint>(next), memory_order_relaxed, memory_order_relaxed)) return old; \
        }                                                                                                                              \
    }
#define C2M_ATOMIC_SPACE(AS)                                                                                                           \
    C2M_ATOMIC32(AS, int, atomic_int)                                                                                                  \
    C2M_ATOMIC32(AS, uint, atomic_uint)                                                                                                \
    C2M_ATOMIC_LOOP(AS, uint, atomicInc, old >= v ? 0u : old + 1u)                                                                     \
    C2M_ATOMIC_LOOP(AS, uint, atomicDec, old == 0u || old > v ? v : old - 1u)                                                          \
    C2M_ATOMIC_LOOP(AS, float, atomicMin, min(old, v))                                                                                 \
    C2M_ATOMIC_LOOP(AS, float, atomicMax, max(old, v))                                                                                 \
    inline float atomicExch(AS float* p, float v) { return as_type<float>(atomic_exchange_explicit((AS atomic_uint*)p, as_type<uint>(v), memory_order_relaxed)); }
C2M_ATOMIC_SPACE(device)
C2M_ATOMIC_SPACE(threadgroup)
inline float atomicAdd(device float* p, float v) { return atomic_fetch_add_explicit((device atomic_float*)p, v, memory_order_relaxed); }
inline float atomicSub(device float* p, float v) { return atomic_fetch_sub_explicit((device atomic_float*)p, v, memory_order_relaxed); }
C2M_ATOMIC_LOOP(threadgroup, float, atomicAdd, old + v)
C2M_ATOMIC_LOOP(threadgroup, float, atomicSub, old - v)
#undef C2M_ATOMIC32
#undef C2M_ATOMIC_LOOP
#undef C2M_ATOMIC_SPACE
/* 64-bit add as two 32-bit adds with carry. The final sum is exact. There is no returned value because another
 * thread can be between the two halves: the translator rejects code that uses one. */
#define C2M_ATOMIC64(AS, T)                                                                                                            \
    inline void atomicAdd(AS T* p, T v) {                                                                                              \
        AS atomic_uint* w = (AS atomic_uint*)p;                                                                                        \
        const uint lo = uint(ulong(v)), hi = uint(ulong(v) >> 32);                                                                     \
        const uint old = atomic_fetch_add_explicit(w, lo, memory_order_relaxed);                                                       \
        const uint carry = old + lo < old ? 1u : 0u;                                                                                   \
        if (hi + carry) atomic_fetch_add_explicit(w + 1, hi + carry, memory_order_relaxed);                                            \
    }
inline void atomicSub(device ulong* p, ulong v);
inline void atomicSub(device long* p, long v);
C2M_ATOMIC64(device, long) C2M_ATOMIC64(device, ulong) C2M_ATOMIC64(threadgroup, long) C2M_ATOMIC64(threadgroup, ulong)
#undef C2M_ATOMIC64
inline void atomicSub(device ulong* p, ulong v) { atomicAdd(p, 0ul - v); }
inline void atomicSub(device long* p, long v) { atomicAdd(p, -v); }
/* 64-bit min and max exist in hardware from M2 on (Apple family 8), also without a returned value */
inline void atomicMin(device ulong* p, ulong v) { atomic_min_explicit((device atomic_ulong*)p, v, memory_order_relaxed); }
inline void atomicMax(device ulong* p, ulong v) { atomic_max_explicit((device atomic_ulong*)p, v, memory_order_relaxed); }
#define __NV_ATOMIC_RELAXED 0
#define __NV_ATOMIC_ACQUIRE 2
#define __NV_ATOMIC_RELEASE 3
#define __NV_ATOMIC_ACQ_REL 4
#define __NV_ATOMIC_SEQ_CST 5
#define C2M_LOADSTORE(AS, T, AT)                                                                                          \
    inline T __nv_atomic_load_n(AS T* p, int) { return atomic_load_explicit((AS AT*)p, memory_order_relaxed); }            \
    inline void __nv_atomic_store_n(AS T* p, T v, int) { atomic_store_explicit((AS AT*)p, v, memory_order_relaxed); }
C2M_LOADSTORE(device, int, atomic_int) C2M_LOADSTORE(device, uint, atomic_uint) C2M_LOADSTORE(threadgroup, int, atomic_int) C2M_LOADSTORE(threadgroup, uint, atomic_uint)
#undef C2M_LOADSTORE
/* aligned 64-bit reads and writes are single accesses */
#define C2M_LOADSTORE(AS)                                                                                                  \
    inline float __nv_atomic_load_n(AS float* p, int) { return as_type<float>(atomic_load_explicit((AS atomic_uint*)p, memory_order_relaxed)); }      \
    inline void __nv_atomic_store_n(AS float* p, float v, int) { atomic_store_explicit((AS atomic_uint*)p, as_type<uint>(v), memory_order_relaxed); } \
    inline float atomicCAS(AS float* p, float expect, float v) { return as_type<float>(atomicCAS((AS uint*)p, as_type<uint>(expect), as_type<uint>(v))); } \
    inline long __nv_atomic_load_n(AS long* p, int) { return *(AS volatile long*)p; }                                       \
    inline ulong __nv_atomic_load_n(AS ulong* p, int) { return *(AS volatile ulong*)p; }                                    \
    inline void __nv_atomic_store_n(AS long* p, long v, int) { *(AS volatile long*)p = v; }                                 \
    inline void __nv_atomic_store_n(AS ulong* p, ulong v, int) { *(AS volatile ulong*)p = v; }
C2M_LOADSTORE(device) C2M_LOADSTORE(threadgroup)
#undef C2M_LOADSTORE
#define atomicAdd_block atomicAdd
#define atomicAdd_system atomicAdd
#define atomicSub_block atomicSub
#define atomicSub_system atomicSub
#define atomicExch_block atomicExch
#define atomicExch_system atomicExch
#define atomicMin_block atomicMin
#define atomicMin_system atomicMin
#define atomicMax_block atomicMax
#define atomicMax_system atomicMax
#define atomicAnd_block atomicAnd
#define atomicAnd_system atomicAnd
#define atomicOr_block atomicOr
#define atomicOr_system atomicOr
#define atomicXor_block atomicXor
#define atomicXor_system atomicXor
#define atomicInc_block atomicInc
#define atomicInc_system atomicInc
#define atomicDec_block atomicDec
#define atomicDec_system atomicDec
#define atomicCAS_block atomicCAS
#define atomicCAS_system atomicCAS

/* ------------------------------------------------------------------ warp operations
 * A warp is a 32-lane SIMD group. simdLane is the kernel's [[thread_index_in_simdgroup]]; the translator passes it
 * to every function that needs it. Out-of-range partners return the caller's own value, as on NVIDIA GPUs. */
namespace c2m {
template <class T> inline enable_if_t<is_arithmetic<T>::value || is_vector<T>::value, T> take(T v, uint lane) { return simd_shuffle(v, (ushort)lane); }
inline bool take(bool v, uint lane) { return simd_shuffle((uint)v, (ushort)lane) != 0; }
/* any other struct, word by word */
template <class T> inline enable_if_t<!is_arithmetic<T>::value && !is_vector<T>::value, T> take(T v, uint lane) {
    for (uint i = 0; i < sizeof(T) / 4; ++i) { const uint w = ((thread const uint*)&v)[i]; ((thread uint*)&v)[i] = simd_shuffle(w, (ushort)lane); }
    return v;
}
inline long take(long v, uint lane) { return as_type<long>(simd_shuffle(as_type<uint2>(v), (ushort)lane)); }
inline ulong take(ulong v, uint lane) { return as_type<ulong>(simd_shuffle(as_type<uint2>(v), (ushort)lane)); }
template <class T> inline T shfl(uint me, T v, uint src, uint w = 32) { return take(v, (me & ~(w - 1)) | (src & (w - 1))); }
template <class T> inline T shfl_down(uint me, T v, uint d, uint w = 32) { return take(v, me + d <= (me | (w - 1)) ? me + d : me); }
template <class T> inline T shfl_up(uint me, T v, uint d, uint w = 32) { return take(v, me >= (me & ~(w - 1)) + d ? me - d : me); }
template <class T> inline T shfl_xor(uint me, T v, uint x, uint w = 32) { return take(v, (me ^ x) <= (me | (w - 1)) ? me ^ x : me); }
inline uint lanes(bool p) { return (uint)(ulong)simd_ballot(p); }
inline uint active() { return (uint)(ulong)simd_active_threads_mask(); }
template <class T> inline uint match_any(T v) {
    uint m = 0;
    const uint on = active();
    for (uint i = 0; i < 32; ++i) if (on >> i & 1) { const T o = take(v, i); if (o == v) m |= 1u << i; }
    return m;
}
}
#define __shfl_sync(mask, ...) c2m::shfl(simdLane, __VA_ARGS__)
#define __shfl_down_sync(mask, ...) c2m::shfl_down(simdLane, __VA_ARGS__)
#define __shfl_up_sync(mask, ...) c2m::shfl_up(simdLane, __VA_ARGS__)
#define __shfl_xor_sync(mask, ...) c2m::shfl_xor(simdLane, __VA_ARGS__)
#define __shfl(...) c2m::shfl(simdLane, __VA_ARGS__)
#define __shfl_down(...) c2m::shfl_down(simdLane, __VA_ARGS__)
#define __shfl_up(...) c2m::shfl_up(simdLane, __VA_ARGS__)
#define __shfl_xor(...) c2m::shfl_xor(simdLane, __VA_ARGS__)
inline uint __ballot_sync(uint mask, bool p) { return c2m::lanes(p) & mask; }
inline int __any_sync(uint mask, bool p) { return (c2m::lanes(p) & mask) != 0; }
inline int __all_sync(uint mask, bool p) { const uint m = mask & c2m::active(); return (c2m::lanes(p) & m) == m; }
inline uint __ballot(bool p) { return c2m::lanes(p); }
inline int __any(bool p) { return simd_any(p); }
inline int __all(bool p) { return simd_all(p); }
inline uint __activemask() { return c2m::active(); }
template <class T> inline uint __match_any_sync(uint mask, T v) { return c2m::match_any(v) & mask; }
template <class T> inline uint __match_all_sync(uint mask, T v, thread int* same) { const uint m = mask & c2m::active(); *same = (c2m::match_any(v) & m) == m; return *same ? m : 0; }

/* ------------------------------------------------------------------ CUB, the functions used inside kernels */
namespace cub {
enum BlockReduceAlgorithm { BLOCK_REDUCE_RAKING, BLOCK_REDUCE_RAKING_COMMUTATIVE_ONLY, BLOCK_REDUCE_WARP_REDUCTIONS };
enum BlockScanAlgorithm { BLOCK_SCAN_RAKING, BLOCK_SCAN_RAKING_MEMOIZE, BLOCK_SCAN_WARP_SCANS };
struct Sum { template <class T> T operator()(T a, T b) const { return a + b; } };
struct Max { template <class T> T operator()(T a, T b) const { return a < b ? b : a; } };
struct Min { template <class T> T operator()(T a, T b) const { return b < a ? b : a; } };
/* lane l ends up with lanes l, l+1 ... of its group of w combined, in order */
template <class T, class Op> inline T c2m_gather(uint lane, uint w, T v, Op op) {
    for (uint d = 1; d < w; d <<= 1) { const bool there = lane % w + d < w; const T o = c2m::take(v, there ? lane + d : lane); if (there) v = op(v, o); }
    return v;
}
template <class T, int X, BlockReduceAlgorithm A = BLOCK_REDUCE_RAKING, int Y = 1, int Z = 1> struct BlockReduce {
    struct TempStorage { T v[(X * Y * Z + 31) / 32]; };
    threadgroup TempStorage* t;
    BlockReduce(threadgroup TempStorage& s) : t(&s) {}
    template <class Op> T Reduce(uint3 threadIdx, uint3 blockDim, uint simdLane, T v, Op op) const {
        const uint rank = threadIdx.x + blockDim.x * (threadIdx.y + blockDim.y * threadIdx.z), n = blockDim.x * blockDim.y * blockDim.z;
        v = c2m_gather(simdLane, min(32u, n - (rank - simdLane)), v, op);
        if (simdLane == 0) t->v[rank / 32] = v;
        __syncthreads();
        if (rank == 0) for (uint w = 1; w < (n + 31) / 32; ++w) v = op(v, T(t->v[w]));
        __syncthreads();
        return v;
    }
    T Sum(uint3 threadIdx, uint3 blockDim, uint simdLane, T v) const { return Reduce(threadIdx, blockDim, simdLane, v, cub::Sum()); }
};
template <class T, int N = 32> struct WarpReduce {
    struct TempStorage { T v[1]; };
    WarpReduce(threadgroup TempStorage&) {}
    template <class Op> T Reduce(uint3, uint3, uint simdLane, T v, Op op) const { return c2m_gather(simdLane, (uint)N, v, op); }
    T Sum(uint3, uint3, uint simdLane, T v) const { return c2m_gather(simdLane, (uint)N, v, cub::Sum()); }
};
template <class T, int X, BlockScanAlgorithm A = BLOCK_SCAN_RAKING, int Y = 1, int Z = 1> struct BlockScan {
    struct TempStorage { T v[X * Y * Z]; };
    threadgroup TempStorage* t;
    BlockScan(threadgroup TempStorage& s) : t(&s) {}
    /* each warp scans itself, then adds what came before it */
    template <class Op> void run(uint3 threadIdx, uint3 blockDim, uint simdLane, T v, thread T& inclusive, thread T& before, thread bool& first, Op op) const {
        const uint rank = threadIdx.x + blockDim.x * (threadIdx.y + blockDim.y * threadIdx.z);
        for (uint d = 1; d < 32; d <<= 1) { const T left = c2m::take(v, simdLane >= d ? simdLane - d : simdLane); if (simdLane >= d) v = op(left, v); }
        t->v[rank] = v;
        __syncthreads();
        bool any = false;
        T sum = v;
        for (uint e = 31; e < rank - simdLane; e += 32) { sum = any ? op(sum, T(t->v[e])) : T(t->v[e]); any = true; }
        inclusive = any ? op(sum, v) : v;
        first = rank == 0;
        if (simdLane) { const T left = t->v[rank - 1]; before = any ? op(sum, left) : left; } else before = sum;
        __syncthreads();
    }
    template <class Op> void InclusiveScan(uint3 i, uint3 d, uint l, T v, thread T& out, Op op) const { T a, b; bool f; run(i, d, l, v, a, b, f, op); out = a; }
    template <class Op> void ExclusiveScan(uint3 i, uint3 d, uint l, T v, thread T& out, T start, Op op) const { T a, b; bool f; run(i, d, l, v, a, b, f, op); out = f ? start : op(start, b); }
    void InclusiveSum(uint3 i, uint3 d, uint l, T v, thread T& out) const { InclusiveScan(i, d, l, v, out, cub::Sum()); }
    void ExclusiveSum(uint3 i, uint3 d, uint l, T v, thread T& out) const { ExclusiveScan(i, d, l, v, out, T(0), cub::Sum()); }
};
}

/* ------------------------------------------------------------------ cuRAND inside kernels: PCG, not NVIDIA's sequences */
struct curandState { ulong state, step; float spare; int has_spare; };
typedef curandState curandState_t; typedef curandState curandStateXORWOW_t; typedef curandState curandStatePhilox4_32_10_t; typedef curandState curandStateMRG32k3a_t;
#define C2M_RANDOM(AS)                                                                                                                  \
    /* n steps at once, in 64 rounds at most */                                                                                         \
    inline void c2m_skip(ulong n, AS curandState* s) { ulong m = 6364136223846793005ul, p = s->step, M = 1, P = 0; for (int i = 0; i < 64 && n; ++i, n >>= 1) { if (n & 1) { M *= m; P = P * m + p; } p *= m + 1; m *= m; } s->state = M * s->state + P; } \
    inline uint curand(AS curandState* s) { const ulong o = s->state; s->state = o * 6364136223846793005ul + s->step; const uint x = uint(((o >> 18) ^ o) >> 27), r = uint(o >> 59); return x >> r | x << (-r & 31); } \
    inline void curand_init(ulong seed, ulong stream, ulong offset, AS curandState* s) { s->step = stream * 2 + 1; s->state = (seed + s->step) * 6364136223846793005ul + s->step; s->has_spare = 0; s->spare = 0; curand(s); c2m_skip(offset, s); } \
    inline float curand_uniform(AS curandState* s) { return float((curand(s) >> 9) + 1) * 0x1p-23f; }                                    \
    inline float2 curand_normal2(AS curandState* s) { const float r = precise::sqrt(-2 * precise::log(curand_uniform(s))), a = 6.2831853f * curand_uniform(s); return float2(r * precise::cos(a), r * precise::sin(a)); } \
    inline float curand_normal(AS curandState* s) { if (s->has_spare) { s->has_spare = 0; return s->spare; } const float2 n = curand_normal2(s); s->spare = n.y; s->has_spare = 1; return n.x; } \
    inline float4 curand_uniform4(AS curandState* s) { const float a = curand_uniform(s), b = curand_uniform(s), c = curand_uniform(s); return float4(a, b, c, curand_uniform(s)); } \
    inline uint4 curand4(AS curandState* s) { const uint a = curand(s), b = curand(s), c = curand(s); return uint4(a, b, c, curand(s)); }
C2M_RANDOM(device) C2M_RANDOM(thread) C2M_RANDOM(threadgroup)
#undef C2M_RANDOM

/* ------------------------------------------------------------------ bits */
inline int __popc(uint x) { return popcount(x); }
inline int __popcll(ulong x) { return popcount((uint)x) + popcount((uint)(x >> 32)); }
inline int __clz(uint x) { return clz(x); }
inline int __clzll(ulong x) { const uint h = (uint)(x >> 32); return h ? clz(h) : 32 + clz((uint)x); }
inline int __ffs(int x) { return x ? (int)ctz((uint)x) + 1 : 0; }
inline int __ffsll(long x) { const uint l = (uint)x, h = (uint)((ulong)x >> 32); return l ? (int)ctz(l) + 1 : h ? (int)ctz(h) + 33 : 0; }
inline uint __brev(uint x) { return reverse_bits(x); }
inline ulong __brevll(ulong x) { return (ulong)reverse_bits((uint)x) << 32 | reverse_bits((uint)(x >> 32)); }
inline int __mul24(int a, int b) { return ((a << 8) >> 8) * ((b << 8) >> 8); }
inline uint __umul24(uint a, uint b) { return (a & 0xffffff) * (b & 0xffffff); }
inline int __mulhi(int a, int b) { return mulhi(a, b); }
inline uint __umulhi(uint a, uint b) { return mulhi(a, b); }
inline ulong __umul64hi(ulong a, ulong b) { return mulhi(a, b); }
inline long __mul64hi(long a, long b) { return mulhi(a, b); }
inline uint __sad(int a, int b, uint c) { return c + absdiff(a, b); }
inline uint __usad(uint a, uint b, uint c) { return c + absdiff(a, b); }
inline uint __byte_perm(uint x, uint y, uint s) {
    const ulong v = (ulong)y << 32 | x;
    uint r = 0;
    for (uint i = 0; i < 4; ++i) r |= (uint)(v >> ((s >> (4 * i) & 7) * 8) & 0xff) << (8 * i);
    return r;
}
inline uint __funnelshift_l(uint lo, uint hi, uint s) { s &= 31; return s ? hi << s | lo >> (32 - s) : hi; }
inline uint __funnelshift_r(uint lo, uint hi, uint s) { s &= 31; return s ? lo >> s | hi << (32 - s) : lo; }
inline long labs(long x) { return abs(x); }
inline long llabs(long x) { return abs(x); }
inline int __float_as_int(float x) { return as_type<int>(x); }
inline uint __float_as_uint(float x) { return as_type<uint>(x); }
inline float __int_as_float(int x) { return as_type<float>(x); }
inline float __uint_as_float(uint x) { return as_type<float>(x); }
#define C2M_LDG(AS) template <class T> inline T __ldg(AS const T* p) { return *p; }                                   \
    template <class T> inline T __ldcg(AS const T* p) { return *p; } template <class T> inline T __ldcs(AS const T* p) { return *p; }
template <class T> inline void __stcg(device T* p, T v) { *p = v; }
template <class T> inline void __stcs(device T* p, T v) { *p = v; }
C2M_LDG(device) C2M_LDG(constant) C2M_LDG(threadgroup)
#undef C2M_LDG

#include "c2m_intrinsics.h"
#include "c2m_groups.h"

/* ------------------------------------------------------------------ float math */
#define C2M_F1(N, E) inline float N(float x) { return E; }
#define C2M_F2(N, E) inline float N(float x, float y) { return E; }
C2M_F1(fabsf, fabs(x)) C2M_F1(sqrtf, precise::sqrt(x)) C2M_F1(rsqrtf, precise::rsqrt(x))
C2M_F1(expf, precise::exp(x)) C2M_F1(exp2f, precise::exp2(x)) C2M_F1(exp10f, precise::exp10(x))
C2M_F1(logf, precise::log(x)) C2M_F1(log2f, precise::log2(x)) C2M_F1(log10f, precise::log10(x))
C2M_F1(sinf, precise::sin(x)) C2M_F1(cosf, precise::cos(x)) C2M_F1(tanf, precise::tan(x))
C2M_F1(sinpif, precise::sinpi(x)) C2M_F1(cospif, precise::cospi(x))
C2M_F1(asinf, precise::asin(x)) C2M_F1(acosf, precise::acos(x)) C2M_F1(atanf, precise::atan(x))
C2M_F1(sinhf, precise::sinh(x)) C2M_F1(coshf, precise::cosh(x)) C2M_F1(tanhf, precise::tanh(x))
C2M_F1(asinhf, precise::asinh(x)) C2M_F1(acoshf, precise::acosh(x)) C2M_F1(atanhf, precise::atanh(x))
C2M_F1(floorf, floor(x)) C2M_F1(ceilf, ceil(x)) C2M_F1(truncf, trunc(x)) C2M_F1(roundf, round(x)) C2M_F1(rintf, rint(x)) C2M_F1(nearbyintf, rint(x))
C2M_F2(powf, precise::pow(x, y)) C2M_F2(atan2f, precise::atan2(x, y)) C2M_F2(fminf, precise::fmin(x, y)) C2M_F2(fmaxf, precise::fmax(x, y))
C2M_F2(copysignf, copysign(x, y)) C2M_F2(fdimf, fdim(x, y)) C2M_F2(__fdividef, x / y)
C2M_F1(__frsqrt_rn, precise::rsqrt(x)) C2M_F1(__saturatef, saturate(x))
/* CUDA's __sinf family trades accuracy for speed, like Metal's fast:: */
C2M_F1(__sinf, fast::sin(x)) C2M_F1(__cosf, fast::cos(x)) C2M_F1(__tanf, fast::tan(x)) C2M_F1(__expf, fast::exp(x)) C2M_F1(__exp10f, fast::exp10(x))
C2M_F1(__logf, fast::log(x)) C2M_F1(__log2f, fast::log2(x)) C2M_F1(__log10f, fast::log10(x)) C2M_F2(__powf, fast::pow(x, y))
inline float fmaf(float x, float y, float z) { return fma(x, y, z); }
inline long lrintf(float x) { return (long)rint(x); }
inline long lroundf(float x) { return (long)round(x); }
inline float ldexpf(float x, int e) { return ldexp(x, e); }
inline float scalbnf(float x, int e) { return ldexp(x, e); }
inline float nanf(constant char*) { return NAN; }
inline float frexpf(float x, thread int* e) { int i; const float m = frexp(x, i); *e = i; return m; }
inline float modff(float x, thread float* i) { float w; const float f = modf(x, w); *i = w; return f; }
#define C2M_SINCOS(AS)                                                                                        \
    inline void sincosf(float x, AS float* s, AS float* c) { *s = precise::sin(x); *c = precise::cos(x); }     \
    inline void sincospif(float x, AS float* s, AS float* c) { *s = precise::sinpi(x); *c = precise::cospi(x); } \
    inline void __sincosf(float x, AS float* s, AS float* c) { *s = fast::sin(x); *c = fast::cos(x); }
C2M_SINCOS(thread) C2M_SINCOS(device) C2M_SINCOS(threadgroup)
#undef C2M_SINCOS
/* Metal's fmod subtracts a rounded quotient; C's is exact */
inline float fmodf(float x, float y) {
    const float ax = fabs(x), ay = fabs(y);
    if (!(ay > 0.0f) || !isfinite(x) || isnan(y)) return NAN;
    if (ax < ay) return x;
    int ex, ey;
    uint mx = (uint)ldexp(frexp(ax, ex), 24), my = (uint)ldexp(frexp(ay, ey), 24);
    for (int i = ex - ey; i > 0; --i) { if (mx >= my) mx -= my; mx <<= 1; }
    if (mx >= my) mx -= my;
    return copysign(ldexp((float)mx, ey - 24), x);
}
inline float hypotf(float x, float y) {
    const float a = fmax(fabs(x), fabs(y)), b = fmin(fabs(x), fabs(y));
    if (isinf(x) || isinf(y)) return INFINITY;
    if (a == 0.0f || isnan(a)) return a + b;
    const float r = b / a;
    return a * precise::sqrt(fma(r, r, 1.0f));
}
inline float cbrtf(float x) {
    if (x == 0.0f || !isfinite(x)) return x;
    const float a = fabs(x);
    float y = precise::exp2(precise::log2(a) * (1.0f / 3.0f));
    y -= (y * y * y - a) / (3.0f * y * y);
    return copysign(y, x);
}
inline float rcbrtf(float x) { return 1.0f / cbrtf(x); }
inline float expm1f(float x) {
    if (fabs(x) > 0.5f) return precise::exp(x) - 1.0f;
    const float p = fma(fma(fma(fma(fma(fma(x, 2.48015873e-5f, 1.98412698e-4f), x, 1.38888889e-3f), x, 8.33333333e-3f), x, 4.16666667e-2f), x, 1.66666667e-1f), x, 0.5f);
    return fma(x * x, p, x);
}
inline float log1pf(float x) {
    const float u = 1.0f + x, d = u - 1.0f;
    if (d == 0.0f || isinf(x)) return x;
    return precise::log(u) * (x / d);
}
/* minimax fits made for this file (tests/gpu/math.cu checks them against libm) */
inline float erff(float x) {
    const float a = fabs(x);
    if (a < 1.0f) {
        const float z = x * x;
        float p = -9.641519735e-06f;
        p = fma(p, z, 1.125694919e-04f); p = fma(p, z, -8.482829021e-04f); p = fma(p, z, 5.220945445e-03f); p = fma(p, z, -2.686540005e-02f);
        p = fma(p, z, 1.128378197e-01f); p = fma(p, z, -3.761263843e-01f); p = fma(p, z, 1.283791671e-01f);
        return fma(p, x, x);
    }
    if (isnan(x)) return x;
    if (a > 4.0f) return copysign(1.0f, x);
    float p = -7.845229051e-07f;
    p = fma(p, a, 1.245281821e-05f); p = fma(p, a, -6.434168234e-05f); p = fma(p, a, -1.017594728e-04f); p = fma(p, a, 3.360268674e-03f); p = fma(p, a, -2.383650793e-02f);
    p = fma(p, a, 1.069614972e-01f); p = fma(p, a, 6.341961243e-01f); p = fma(p, a, 1.129203854e+00f); p = fma(p, a, -1.252934770e-04f);
    return copysign(1.0f - precise::exp(-p), x);
}
namespace c2m {
/* exp(x*x) * erfc(x) for 0.5 <= x <= 10.5 */
inline float erfcx_part(float x) {
    const float t = 1.0f / fma(x, 0.5f, 1.0f);
    float p = -3.199266415e-02f;
    p = fma(p, t, 7.410276834e-02f); p = fma(p, t, 4.901496626e-02f); p = fma(p, t, -2.565823195e-01f); p = fma(p, t, 1.417281993e-01f); p = fma(p, t, 2.314441223e-02f);
    p = fma(p, t, 1.917115687e-01f); p = fma(p, t, 2.444574032e-01f); p = fma(p, t, 2.822987904e-01f); p = fma(p, t, 2.820873203e-01f);
    return p * t;
}
}
inline float erfcf(float x) {
    if (x < 0.5f) return 1.0f - erff(x);
    if (isnan(x)) return x;
    if (x > 10.5f) return 0.0f;
    const float s = x * x, e = fma(x, x, -s);      /* x*x in two parts, so exp(-x*x) keeps its digits */
    return c2m::erfcx_part(x) * precise::exp(-s) * (1.0f - e);
}
/* gamma: 1/gamma(1+t) = 1 + gamma_part(t) for t in -1/2..1/2 */
namespace c2m {
inline float gamma_part(float t) { float p = -0.00110136776f; p = fma(p, t, 0.00710791955f); p = fma(p, t, -0.00963192899f); p = fma(p, t, -0.0421802253f); p = fma(p, t, 0.166539103f); p = fma(p, t, -0.0420035124f); p = fma(p, t, -0.655878067f); p = fma(p, t, 0.577215672f); return p * t; }
/* for x >= 8: log(gamma(x)), Stirling's series */
inline float stirling(float x) { const float r = 1.0f / x, z = r * r; return fma(x - 0.5f, precise::log(x) - 1.0f, 0.418938547f + r * fma(fma(7.93650794e-4f, z, -2.77777778e-3f), z, 8.33333333e-2f)); }
/* erfinv(x) / x, from w = -log(1 - x*x) */
inline float erfinv_part(float w) {
    if (w < 5.0f) { const float u = w - 2.5f; float p = -8.93192631e-09f; p = fma(p, u, 2.33359678e-08f); p = fma(p, u, 4.68131361e-07f); p = fma(p, u, -3.46398519e-06f); p = fma(p, u, -4.9724199e-06f); p = fma(p, u, 0.000218349393f); p = fma(p, u, -0.00125272642f); p = fma(p, u, -0.00417739293f); p = fma(p, u, 0.24664028f); p = fma(p, u, 1.50140941f); return p; }
    const float s = precise::sqrt(w);
    if (w < 20.0f) { const float u = s - 3.3499999f; float p = -2.79319302e-05f; p = fma(p, u, 5.70351986e-05f); p = fma(p, u, 5.72991412e-05f); p = fma(p, u, -0.00034545231f); p = fma(p, u, 0.00072216097f); p = fma(p, u, -0.00117468322f); p = fma(p, u, 0.00177663192f); p = fma(p, u, -0.00290857139f); p = fma(p, u, 0.00437962497f); p = fma(p, u, 1.00623f); p = fma(p, u, 3.18446159f); return p; }
    const float u = 1.0f / s - 0.129999995f;
    float p = -1180.5929f; p = fma(p, u, 230.50293f); p = fma(p, u, -24.6244564f); p = fma(p, u, 6.49479151f); p = fma(p, u, -2.56557226f); p = fma(p, u, 1.24773836f); p = fma(p, u, -0.221494079f); p = fma(p, u, -0.186052293f); p = fma(p, u, 0.98371464f); return p * s;
}
/* sum of squares without overflow: the largest, and the root of the rest over it */
inline float norm4(float a, float b, float c, float d) {
    a = fabs(a); b = fabs(b); c = fabs(c); d = fabs(d);
    const float m = fmax(fmax(a, b), fmax(c, d));
    if (isinf(a) || isinf(b) || isinf(c) || isinf(d)) return INFINITY;
    if (!(m > 0.0f)) return a + b + c + d;
    int e; frexp(m, e);
    a = ldexp(a, -e); b = ldexp(b, -e); c = ldexp(c, -e); d = ldexp(d, -e);
    return ldexp(precise::sqrt(fma(a, a, fma(b, b, fma(c, c, d * d)))), e);
}
}
inline float tgammaf(float x) {
    if (isnan(x) || x == INFINITY) return x;
    if (x == 0.0f) return copysign(INFINITY, x);
    if (x < 0.0f && x == rint(x)) return NAN;
    if (x > 36.0f) return INFINITY;
    if (x < -44.0f) return ((int)floor(x) & 1) ? -0.0f : 0.0f;
    const int k = (int)rint(x);
    const float g = 1.0f + c2m::gamma_part(x - (float)k);
    float p = k > 0 ? 1.0f / g : 1.0f, e = 0.0f;
    for (int j = k > 0 ? 1 : 0; j < (k > 0 ? k : 1 - k); ++j) { const float f = k > 0 ? x - (float)j : x + (float)j, q = p * f; e = fma(e, f, fma(p, f, -q)); p = q; }
    if (k > 0) return isinf(p) ? p : p + e;
    return 1.0f / ((p + e) * g);
}
inline float lgammaf(float x) {
    if (isnan(x)) return x;
    if (isinf(x) || (x <= 0.0f && x == rint(x))) return INFINITY;
    if (x >= 8.0f) return c2m::stirling(x);
    if (x < -8.0f) return -precise::log(fabs(x * precise::sinpi(x - rint(x)))) + 1.14472985f - c2m::stirling(-x);
    const int k = (int)rint(x);
    const float t = x - (float)k, part = c2m::gamma_part(t);
    if (k == 2) return -log1pf((part - t) / (1.0f + t));
    const float g = log1pf(part);
    if (k == 1) return -g;
    float p = 1.0f;
    for (int j = k > 0 ? 1 : 0; j < (k > 0 ? k : 1 - k); ++j) p *= k > 0 ? x - (float)j : x + (float)j;
    const float l = precise::log(fabs(p));
    return (k > 0 ? l : -l) - g;
}
inline float erfinvf(float x) { const float a = fabs(x); return a < 1.0f ? x * c2m::erfinv_part(-precise::log((1.0f - a) * (1.0f + a))) : a == 1.0f ? copysign(INFINITY, x) : NAN; }
inline float erfcinvf(float y) { return y > 0.0f && y < 2.0f ? (1.0f - y) * c2m::erfinv_part(-precise::log(y * (2.0f - y))) : y == 0.0f ? INFINITY : y == 2.0f ? -INFINITY : NAN; }
inline float normcdfinvf(float p) { return -1.41421356f * erfcinvf(2.0f * p); }
inline float normcdff(float x) {
    const float a = x * -0.707106781f, e = fma(x, -0.707106781f, -a) + x * -1.21016175e-8f, r = 0.5f * erfcf(a);
    return a > 1.0f ? fma(-2.0f * a * e, r, r) : r;       /* e: what is lost in x / sqrt(2), which matters far out */
}
inline float erfcxf(float x) {
    if (x < 0.5f) { const float s = x * x; return precise::exp(s) * (1.0f + fma(x, x, -s)) * erfcf(x); }
    if (x > 10.0f) { const float r = 1.0f / x, z = r * r; return isinf(x) ? 0.0f : 0.564189584f * r * fma(z, fma(z, fma(z, -1.875f, 0.75f), -0.5f), 1.0f); }
    return c2m::erfcx_part(x);
}
inline float rhypotf(float x, float y) { return 1.0f / hypotf(x, y); }
inline float norm3df(float a, float b, float c) { return c2m::norm4(a, b, c, 0.0f); }
inline float norm4df(float a, float b, float c, float d) { return c2m::norm4(a, b, c, d); }
inline float rnorm3df(float a, float b, float c) { return 1.0f / c2m::norm4(a, b, c, 0.0f); }
inline float rnorm4df(float a, float b, float c, float d) { return 1.0f / c2m::norm4(a, b, c, d); }
inline float remainderf(float x, float y) {
    const float b = fabs(y);
    if (isnan(x) || isnan(y) || isinf(x) || b == 0.0f) return NAN;
    if (isinf(y)) return x;
    float a = b < 0x1p126f ? fmodf(fabs(x), 2.0f * b) : fabs(x);
    if (a > 0.5f * b) { a -= b; if (a >= 0.5f * b) a -= b; }
    return signbit(x) ? -a : a;
}
inline float nextafterf(float x, float y) { return isnan(x) || isnan(y) ? NAN : x == y ? y : c2m::real<float>::step(x, y > x); }
inline int ilogbf(float x) { return x == 0.0f || isnan(x) ? -2147483647 - 1 : isinf(x) ? 2147483647 : ilogb(x); }
inline float logbf(float x) { return x == 0.0f ? -INFINITY : isfinite(x) ? (float)ilogb(x) : x * x; }
inline long llrintf(float x) { return (long)rint(x); }
inline long llroundf(float x) { return (long)round(x); }
inline float scalblnf(float x, long n) { return ldexp(x, (int)clamp(n, -400l, 400l)); }
inline float remainder(float x, float y) { return remainderf(x, y); }
inline long lround(float x) { return (long)round(x); }
inline long lrint(float x) { return (long)rint(x); }
inline long llround(float x) { return (long)round(x); }
inline long llrint(float x) { return (long)rint(x); }
inline float __fabsf(float x) { return fabs(x); }
inline float tgamma(float x) { return tgammaf(x); }
inline float lgamma(float x) { return lgammaf(x); }
#undef C2M_F1
#undef C2M_F2
inline float erf(float x) { return erff(x); }
inline float erfc(float x) { return erfcf(x); }
inline float cbrt(float x) { return cbrtf(x); }
inline float expm1(float x) { return expm1f(x); }
inline float log1p(float x) { return log1pf(x); }
inline float hypot(float x, float y) { return hypotf(x, y); }
inline float nearbyint(float x) { return rint(x); }
/* CUDA accepts mixed arguments that Metal calls ambiguous */
inline float pow(float x, int y) { return precise::pow(x, (float)y); }
inline float pow(int x, float y) { return precise::pow((float)x, y); }
#define C2M_MIXED(N)                                                                                                  \
    inline uint N(uint a, int b) { return metal::N(a, (uint)b); }                                                     \
    inline uint N(int a, uint b) { return metal::N((uint)a, b); }                                                     \
    inline float N(float a, int b) { return metal::N(a, (float)b); }                                                  \
    inline float N(int a, float b) { return metal::N((float)a, b); }                                                  \
    inline long N(long a, int b) { return metal::N(a, (long)b); }                                                     \
    inline long N(int a, long b) { return metal::N((long)a, b); }                                                     \
    inline ulong N(ulong a, uint b) { return metal::N(a, (ulong)b); }                                                 \
    inline ulong N(uint a, ulong b) { return metal::N((ulong)a, b); }
C2M_MIXED(min) C2M_MIXED(max)
#undef C2M_MIXED

/* ------------------------------------------------------------------ half and bfloat */
inline half __float2half(float x) { return half(x); }
inline half __float2half_rn(float x) { return half(x); }
inline float __half2float(half x) { return float(x); }
inline half2 __floats2half2_rn(float a, float b) { return half2(half(a), half(b)); }
inline half2 __float2half2_rn(float a) { return half2(half(a)); }
inline half2 __halves2half2(half a, half b) { return half2(a, b); }
inline float2 __half22float2(half2 x) { return float2(x); }
inline half2 __hadd2(half2 a, half2 b) { return a + b; }
inline half2 __hsub2(half2 a, half2 b) { return a - b; }
inline half2 __hmul2(half2 a, half2 b) { return a * b; }
inline half2 __hfma2(half2 a, half2 b, half2 c) { return fma(a, b, c); }
inline half __hadd(half a, half b) { return a + b; }
inline half __hsub(half a, half b) { return a - b; }
inline half __hdiv(half a, half b) { return a / b; }
inline half2 __hdiv2(half2 a, half2 b) { return a / b; }
inline half2 __float22half2_rn(float2 a) { return half2(a); }
inline half2 make_half2(half a, half b) { return half2(a, b); }
inline half2 __half2half2(half a) { return half2(a); }
inline half __low2half(half2 a) { return a.x; }
inline half __high2half(half2 a) { return a.y; }
inline float __low2float(half2 a) { return a.x; }
inline float __high2float(half2 a) { return a.y; }
inline half2 __hmin2(half2 a, half2 b) { return fmin(a, b); }
inline half2 __hmax2(half2 a, half2 b) { return fmax(a, b); }
inline half __hmin(half a, half b) { return fmin(a, b); }
inline half __hmax(half a, half b) { return fmax(a, b); }
inline half __hneg(half a) { return -a; }
inline half2 __hneg2(half2 a) { return -a; }
inline half hsqrt(half a) { return sqrt(a); }
inline half hexp(half a) { return exp(a); }
inline half hlog(half a) { return log(a); }
inline half hsin(half a) { return sin(a); }
inline half hcos(half a) { return cos(a); }
inline half hrsqrt(half a) { return rsqrt(a); }
inline half hrcp(half a) { return 1.0h / a; }
inline half hfloor(half a) { return floor(a); }
inline half hceil(half a) { return ceil(a); }
inline half habs(half a) { return fabs(a); }
inline half htanh(half a) { return tanh(a); }
inline bool __hisnan(half a) { return isnan(a); }
inline int __hisinf(half a) { return isinf(a); }
inline half __hmul(half a, half b) { return a * b; }
inline half __hfma(half a, half b, half c) { return fma(a, b, c); }
inline ushort __half_as_ushort(half x) { return as_type<ushort>(x); }
inline half __ushort_as_half(ushort x) { return as_type<half>(x); }
inline bfloat __float2bfloat16(float x) { return bfloat(x); }
inline bfloat __float2bfloat16_rn(float x) { return bfloat(x); }
inline float __bfloat162float(bfloat x) { return float(x); }
inline ushort __bfloat16_as_ushort(bfloat x) { return as_type<ushort>(x); }
inline bfloat __ushort_as_bfloat16(ushort x) { return as_type<bfloat>(x); }
inline float2 __bfloat1622float2(bfloat2 x) { return float2(x); }
inline bfloat2 __float22bfloat162_rn(float2 a) { return bfloat2(a); }
inline bfloat2 __floats2bfloat162_rn(float a, float b) { return bfloat2(bfloat(a), bfloat(b)); }
inline bfloat2 __float2bfloat162_rn(float a) { return bfloat2(bfloat(a)); }
inline bfloat2 __halves2bfloat162(bfloat a, bfloat b) { return bfloat2(a, b); }
inline bfloat2 __bfloat162bfloat162(bfloat a) { return bfloat2(a); }
inline float __low2float(bfloat2 a) { return a.x; }
inline float __high2float(bfloat2 a) { return a.y; }
inline bfloat2 __hadd2(bfloat2 a, bfloat2 b) { return a + b; }
inline bfloat2 __hsub2(bfloat2 a, bfloat2 b) { return a - b; }
inline bfloat2 __hmul2(bfloat2 a, bfloat2 b) { return a * b; }
inline bfloat __hadd(bfloat a, bfloat b) { return a + b; }
inline bfloat __hmul(bfloat a, bfloat b) { return a * b; }
#include "c2m_half.h"
C2M_HALF_BOTH(half, half2, half2)
C2M_HALF_CASTS(half, __half2, 2half)
C2M_HALF_BF16(bfloat, bfloat2, bfloat2)
C2M_HALF_BOTH(bfloat, bfloat2, bfloat2)
C2M_HALF_CASTS(bfloat, __bfloat162, 2bfloat16)

/* ------------------------------------------------------------------ cuComplex.h, single precision */
typedef float2 cuFloatComplex;
typedef float2 cuComplex;
inline float cuCrealf(float2 a) { return a.x; }
inline float cuCimagf(float2 a) { return a.y; }
inline float2 make_cuFloatComplex(float r, float i) { return float2(r, i); }
inline float2 make_cuComplex(float r, float i) { return float2(r, i); }
inline float2 cuConjf(float2 a) { return float2(a.x, -a.y); }
inline float2 cuCaddf(float2 a, float2 b) { return a + b; }
inline float2 cuCsubf(float2 a, float2 b) { return a - b; }
inline float2 cuCmulf(float2 a, float2 b) { return float2(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x); }
inline float2 cuCdivf(float2 a, float2 b) {
    const float s = 1.0f / (fabs(b.x) + fabs(b.y));
    const float2 p = a * s, q = b * s;
    const float o = 1.0f / (q.x * q.x + q.y * q.y);
    return float2((p.x * q.x + p.y * q.y) * o, (p.y * q.x - p.x * q.y) * o);
}
inline float cuCabsf(float2 a) { return hypotf(a.x, a.y); }

/* ------------------------------------------------------------------ std:: names used in device code */
struct f64;                                   /* double, in cuda2metal_double.h */
namespace std {
using metal::abs; using metal::acos; using metal::acosh; using metal::asin; using metal::asinh; using metal::atan; using metal::atan2; using metal::atanh; using metal::ceil; using metal::copysign; using metal::cos;
using metal::cosh; using metal::exp; using metal::exp2; using metal::fabs; using metal::fdim; using metal::floor; using metal::fma; using metal::fmax; using metal::fmin; using metal::fmod; using metal::isfinite;
using metal::isinf; using metal::isnan; using metal::isnormal; using metal::ldexp; using metal::log; using metal::log10; using metal::log2; using metal::max; using metal::min; using metal::pow; using metal::rint;
using metal::round; using metal::signbit; using metal::sin; using metal::sinh; using metal::sqrt; using metal::tan; using metal::tanh; using metal::trunc; using metal::clamp;
using ::cbrt; using ::hypot; using ::erf; using ::erfc; using ::expm1; using ::log1p; using ::nearbyint; using ::remainder; using ::tgamma; using ::lgamma; using ::nextafter; using ::lround; using ::lrint;
using ::uint8_t; using ::uint16_t; using ::uint32_t; using ::uint64_t; using ::int8_t; using ::int16_t; using ::int32_t; using ::int64_t; using ::size_t; using ::ptrdiff_t;
using metal::is_same; using metal::is_same_v; using metal::remove_cv; using metal::remove_cv_t; using metal::remove_const; using metal::remove_const_t; using metal::remove_volatile; using metal::remove_volatile_t;
using metal::remove_reference; using metal::remove_reference_t; using metal::remove_pointer; using metal::remove_pointer_t; using metal::conditional; using metal::conditional_t; using metal::enable_if; using metal::enable_if_t;
using metal::is_integral; using metal::is_integral_v; using metal::is_unsigned; using metal::is_unsigned_v; using metal::is_pointer; using metal::is_pointer_v; using metal::is_const; using metal::is_const_v;
using metal::is_class; using metal::is_class_v; using metal::is_enum; using metal::is_enum_v; using metal::is_convertible; using metal::is_convertible_v; using metal::make_signed; using metal::make_signed_t;
using metal::make_unsigned; using metal::make_unsigned_t; using metal::underlying_type; using metal::underlying_type_t; using metal::integral_constant; using metal::bool_constant; using metal::true_type; using metal::false_type;
using metal::numeric_limits; using metal::conjunction; using metal::conjunction_v; using metal::disjunction; using metal::disjunction_v; using metal::declval; using metal::move;
/* Metal does not know that f64 is a number, and lacks these */
#define C2M_TRAIT(N, ...) template <class T> struct N { static constexpr constant bool value = (__VA_ARGS__); }; template <class T> constexpr constant bool N##_v = (__VA_ARGS__);
C2M_TRAIT(is_floating_point, metal::is_floating_point_v<T> || is_same_v<remove_cv_t<T>, f64>) C2M_TRAIT(is_arithmetic, metal::is_arithmetic_v<T> || is_same_v<remove_cv_t<T>, f64>)
C2M_TRAIT(is_scalar, metal::is_scalar_v<T> || is_same_v<remove_cv_t<T>, f64>) C2M_TRAIT(is_signed, metal::is_signed_v<T> || is_same_v<remove_cv_t<T>, f64>) C2M_TRAIT(is_void, is_same_v<remove_cv_t<T>, void>)
C2M_TRAIT(is_trivially_copyable, __is_trivially_copyable(T)) C2M_TRAIT(is_empty, __is_empty(T)) C2M_TRAIT(negation, !bool(T::value)) C2M_TRAIT(is_fundamental, is_arithmetic_v<T> || is_void_v<T>)
#undef C2M_TRAIT
template <class T> struct decay { typedef remove_cv_t<remove_reference_t<T> > type; }; template <class T> using decay_t = typename decay<T>::type;
template <class...> struct common_type {};
template <class T> struct common_type<T> { typedef decay_t<T> type; };
template <class T, class U> struct common_type<T, U> { typedef decay_t<decltype(true ? declval<decay_t<T> >() : declval<decay_t<U> >())> type; };
template <class T, class U, class V, class... R> struct common_type<T, U, V, R...> { typedef typename common_type<typename common_type<T, U>::type, V, R...>::type type; };
template <class... T> using common_type_t = typename common_type<T...>::type;
template <class...> using void_t = void;
/* function objects, with a type or without */
#define C2M_BINARY(N, E) template <class T = void> struct N { constexpr auto operator()(T a, T b) const { return E; } }; template <> struct N<void> { template <class A, class B> constexpr auto operator()(A a, B b) const { return E; } };
C2M_BINARY(plus, a + b) C2M_BINARY(minus, a - b) C2M_BINARY(multiplies, a * b) C2M_BINARY(divides, a / b) C2M_BINARY(modulus, a % b) C2M_BINARY(less, a < b) C2M_BINARY(greater, a > b) C2M_BINARY(less_equal, a <= b)
C2M_BINARY(greater_equal, a >= b) C2M_BINARY(equal_to, a == b) C2M_BINARY(not_equal_to, a != b) C2M_BINARY(logical_and, a && b) C2M_BINARY(logical_or, a || b) C2M_BINARY(bit_and, a & b) C2M_BINARY(bit_or, a | b) C2M_BINARY(bit_xor, a ^ b)
#undef C2M_BINARY
template <class T = void> struct negate { constexpr T operator()(T a) const { return -a; } }; template <> struct negate<void> { template <class A> constexpr A operator()(A a) const { return -a; } };
template <class T = void> struct logical_not { constexpr bool operator()(T a) const { return !a; } }; template <> struct logical_not<void> { template <class A> constexpr bool operator()(A a) const { return !a; } };
#define C2M_SWAP(A, B) template <class T> inline void swap(A T& a, B T& b) { const T t = a; a = b; b = t; }
C2M_SWAP(thread, thread) C2M_SWAP(device, device) C2M_SWAP(threadgroup, threadgroup) C2M_SWAP(device, thread) C2M_SWAP(thread, device)
#undef C2M_SWAP
}
/* cuda::std: what is not here comes from the kit's cuda/std headers, translated along with the program */
namespace cuda { namespace std {
using namespace ::std;
using ::std::abs; using ::std::exp; using ::std::log; using ::std::sqrt; using ::std::pow; using ::std::sin; using ::std::cos; using ::std::swap;
} }
#define memcpy(d, s, n) c2m::copy_bytes(d, s, n)
#define memset(d, v, n) c2m::set_bytes(d, v, n)
namespace c2m {
template <class D, class S> inline void copy_bytes(thread D* d, thread const S* s, ulong n) { for (ulong i = 0; i < n; ++i) ((thread uchar*)d)[i] = ((thread const uchar*)s)[i]; }
template <class D, class S> inline void copy_bytes(thread D* d, device const S* s, ulong n) { for (ulong i = 0; i < n; ++i) ((thread uchar*)d)[i] = ((device const uchar*)s)[i]; }
template <class D, class S> inline void copy_bytes(device D* d, thread const S* s, ulong n) { for (ulong i = 0; i < n; ++i) ((device uchar*)d)[i] = ((thread const uchar*)s)[i]; }
template <class D, class S> inline void copy_bytes(device D* d, device const S* s, ulong n) { for (ulong i = 0; i < n; ++i) ((device uchar*)d)[i] = ((device const uchar*)s)[i]; }
template <class D> inline void set_bytes(thread D* d, int v, ulong n) { for (ulong i = 0; i < n; ++i) ((thread uchar*)d)[i] = (uchar)v; }
template <class D> inline void set_bytes(device D* d, int v, ulong n) { for (ulong i = 0; i < n; ++i) ((device uchar*)d)[i] = (uchar)v; }
template <class D> inline void set_bytes(threadgroup D* d, int v, ulong n) { for (ulong i = 0; i < n; ++i) ((threadgroup uchar*)d)[i] = (uchar)v; }
}

/* ------------------------------------------------------------------ texture objects
 * A cudaTextureObject_t is the GPU address of the record cudaCreateTextureObject wrote. */
typedef ulong cudaTextureObject_t;
namespace c2m {
template <class Tex> struct texture_record { Tex tex; sampler s; device const uchar* linear; uint format, normalized_read, width, height, border, channels, pad[2]; };
template <class T> struct tex_scalar { typedef float type; };
template <> struct tex_scalar<int> { typedef int type; }; template <> struct tex_scalar<int2> { typedef int type; }; template <> struct tex_scalar<int4> { typedef int type; };
template <> struct tex_scalar<uint> { typedef uint type; }; template <> struct tex_scalar<uint2> { typedef uint type; }; template <> struct tex_scalar<uint4> { typedef uint type; };
template <> struct tex_scalar<short> { typedef int type; }; template <> struct tex_scalar<ushort> { typedef uint type; };
template <> struct tex_scalar<char> { typedef int type; }; template <> struct tex_scalar<uchar> { typedef uint type; };
template <> struct tex_scalar<char4> { typedef int type; }; template <> struct tex_scalar<uchar4> { typedef uint type; };
template <class T> struct tex_cast { template <class V> static T from(V v) { return T(v.x); } };
#define C2M_TEXCAST(T, E) template <> struct tex_cast<T> { template <class V> static T from(V v) { return T(v.E); } };
C2M_TEXCAST(float2, xy) C2M_TEXCAST(float4, xyzw) C2M_TEXCAST(int2, xy) C2M_TEXCAST(int4, xyzw) C2M_TEXCAST(uint2, xy) C2M_TEXCAST(uint4, xyzw) C2M_TEXCAST(char4, xyzw) C2M_TEXCAST(uchar4, xyzw)
#undef C2M_TEXCAST
template <class T> inline float unorm(T v, float m) { return fmax((float)v / m, -1.0f); }
}
template <class T> inline T tex2D(cudaTextureObject_t o, float x, float y) {
    device const auto* r = (device const c2m::texture_record<texture2d<typename c2m::tex_scalar<T>::type>>*)o;
    return c2m::tex_cast<T>::from(r->tex.sample(r->s, float2(x, y), level(0)));
}
template <class T> inline T tex2DLod(cudaTextureObject_t o, float x, float y, float) { return tex2D<T>(o, x, y); }
template <class T> inline T tex1D(cudaTextureObject_t o, float x) { return tex2D<T>(o, x, 0.5f); }
template <class T> inline T tex3D(cudaTextureObject_t o, float x, float y, float z) {
    device const auto* r = (device const c2m::texture_record<texture3d<typename c2m::tex_scalar<T>::type>>*)o;
    return c2m::tex_cast<T>::from(r->tex.sample(r->s, float3(x, y, z), level(0)));
}
template <class T> inline T tex1Dfetch(cudaTextureObject_t o, int i) {
    device const auto* r = (device const c2m::texture_record<texture2d<float>>*)o;
    if (i < 0 || (uint)i >= r->width) return T(0);
    return ((device const T*)r->linear)[i];
}
