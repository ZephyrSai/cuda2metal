/* cuda::atomic and cuda::atomic_ref. Part of cuda2metal (MIT License).
 * Ordinary CUDA C++, translated along with the program, so that a counter in GPU memory and one in shared memory each
 * get their own version. A stricter order than relaxed adds memory fences around the operation. */
#pragma once
#include "../cuda_runtime.h"
#include <type_traits>
#define C2M_ATOM __host__ __device__

namespace cuda {
#ifdef C2M_PARSE
C2M_ATOM inline void c2m_fence(thread_scope s) { if (s == thread_scope_block) __threadfence_block(); else if (s != thread_scope_thread) __threadfence(); }
template <class T> C2M_ATOM T c2m_load(T* p) { return __nv_atomic_load_n(p, 0); }
template <class T> C2M_ATOM void c2m_store(T* p, T v) { __nv_atomic_store_n(p, v, 0); }
/* Metal adds 64-bit numbers without saying what was there before: the translator makes sure that nobody asks */
template <class T> C2M_ATOM T c2m_old_add(T* p, T v) { if constexpr (sizeof(T) == 8) { atomicAdd(p, v); return T(0); } else return atomicAdd(p, v); }
template <class T> C2M_ATOM T c2m_old_sub(T* p, T v) { if constexpr (sizeof(T) == 8) { atomicSub(p, v); return T(0); } else return atomicSub(p, v); }
template <class T> C2M_ATOM T c2m_old_min(T* p, T v) { if constexpr (sizeof(T) == 8) { atomicMin(p, v); return T(0); } else return atomicMin(p, v); }
template <class T> C2M_ATOM T c2m_old_max(T* p, T v) { if constexpr (sizeof(T) == 8) { atomicMax(p, v); return T(0); } else return atomicMax(p, v); }
#else                                           /* on the host, and for kernels that the checker runs on the CPU */
inline void c2m_fence(thread_scope) { __atomic_thread_fence(__ATOMIC_SEQ_CST); }
template <class T> T c2m_load(T* p) { T v; __atomic_load(p, &v, __ATOMIC_RELAXED); return v; }
template <class T> void c2m_store(T* p, T v) { __atomic_store(p, &v, __ATOMIC_RELAXED); }
template <class T, class F> T c2m_change(T* p, F next) {
    T old = c2m_load(p), now;
    do now = next(old); while (!__atomic_compare_exchange(p, &old, &now, true, __ATOMIC_RELAXED, __ATOMIC_RELAXED));
    return old;
}
template <class T> T c2m_swap_if(T* p, T expected, T desired) { __atomic_compare_exchange(p, &expected, &desired, false, __ATOMIC_RELAXED, __ATOMIC_RELAXED); return expected; }
template <class T> T c2m_old_add(T* p, T v) { return c2m_change(p, [=](T old) { return (T)(old + v); }); }
template <class T> T c2m_old_sub(T* p, T v) { return c2m_change(p, [=](T old) { return (T)(old - v); }); }
template <class T> T c2m_old_min(T* p, T v) { return c2m_change(p, [=](T old) { return v < old ? v : old; }); }
template <class T> T c2m_old_max(T* p, T v) { return c2m_change(p, [=](T old) { return old < v ? v : old; }); }
#define atomicAnd(P, V) c2m_change((P), [=](T c2m_old) { return (T)(c2m_old & (V)); })
#define atomicOr(P, V) c2m_change((P), [=](T c2m_old) { return (T)(c2m_old | (V)); })
#define atomicXor(P, V) c2m_change((P), [=](T c2m_old) { return (T)(c2m_old ^ (V)); })
#define atomicExch(P, V) c2m_change((P), [=](T) { return (V); })
#define atomicCAS(P, C, V) c2m_swap_if((P), (C), (V))
#endif
C2M_ATOM inline void c2m_before(memory_order o, thread_scope s) { if (o >= memory_order_release) c2m_fence(s); }
C2M_ATOM inline void c2m_after(memory_order o, thread_scope s) { if (o != memory_order_relaxed && o != memory_order_release) c2m_fence(s); }
C2M_ATOM inline void atomic_thread_fence(memory_order o, thread_scope s = thread_scope_system) { if (o != memory_order_relaxed) c2m_fence(s); }

template <class T, thread_scope Scope = thread_scope_system> struct atomic_ref {
    typedef T value_type;
    T* ptr;
    C2M_ATOM explicit atomic_ref(T& object) : ptr(&object) {}
    C2M_ATOM bool is_lock_free() const { return true; }
    C2M_ATOM T load(memory_order o = memory_order_seq_cst) const { c2m_before(o, Scope); const T v = c2m_load(ptr); c2m_after(o, Scope); return v; }
    C2M_ATOM void store(T v, memory_order o = memory_order_seq_cst) const { c2m_before(o, Scope); c2m_store(ptr, v); c2m_after(o, Scope); }
    C2M_ATOM T fetch_add(T v, memory_order o = memory_order_seq_cst) const { c2m_before(o, Scope); const T old = c2m_old_add(ptr, v); c2m_after(o, Scope); return old; }
    C2M_ATOM T fetch_sub(T v, memory_order o = memory_order_seq_cst) const { c2m_before(o, Scope); const T old = c2m_old_sub(ptr, v); c2m_after(o, Scope); return old; }
    C2M_ATOM T fetch_min(T v, memory_order o = memory_order_seq_cst) const { c2m_before(o, Scope); const T old = c2m_old_min(ptr, v); c2m_after(o, Scope); return old; }
    C2M_ATOM T fetch_max(T v, memory_order o = memory_order_seq_cst) const { c2m_before(o, Scope); const T old = c2m_old_max(ptr, v); c2m_after(o, Scope); return old; }
    C2M_ATOM T fetch_and(T v, memory_order o = memory_order_seq_cst) const { c2m_before(o, Scope); const T old = atomicAnd(ptr, v); c2m_after(o, Scope); return old; }
    C2M_ATOM T fetch_or(T v, memory_order o = memory_order_seq_cst) const { c2m_before(o, Scope); const T old = atomicOr(ptr, v); c2m_after(o, Scope); return old; }
    C2M_ATOM T fetch_xor(T v, memory_order o = memory_order_seq_cst) const { c2m_before(o, Scope); const T old = atomicXor(ptr, v); c2m_after(o, Scope); return old; }
    C2M_ATOM T exchange(T v, memory_order o = memory_order_seq_cst) const { c2m_before(o, Scope); const T old = atomicExch(ptr, v); c2m_after(o, Scope); return old; }
    C2M_ATOM bool compare_exchange_strong(T& expected, T desired, memory_order o = memory_order_seq_cst) const {
        const T was = expected;
        c2m_before(o, Scope); const T old = atomicCAS(ptr, was, desired); c2m_after(o, Scope);
        expected = old;
        return old == was;
    }
    C2M_ATOM bool compare_exchange_strong(T& expected, T desired, memory_order o, memory_order) const { return compare_exchange_strong(expected, desired, o); }
    C2M_ATOM bool compare_exchange_weak(T& expected, T desired, memory_order o = memory_order_seq_cst) const { return compare_exchange_strong(expected, desired, o); }
    C2M_ATOM bool compare_exchange_weak(T& expected, T desired, memory_order o, memory_order) const { return compare_exchange_strong(expected, desired, o); }
    C2M_ATOM operator T() const { return load(); }
    C2M_ATOM T operator=(T v) const { store(v); return v; }
    C2M_ATOM T operator++() const { return fetch_add(T(1)) + T(1); }
    C2M_ATOM T operator--() const { return fetch_sub(T(1)) - T(1); }
    C2M_ATOM T operator++(int) const { return fetch_add(T(1)); }
    C2M_ATOM T operator--(int) const { return fetch_sub(T(1)); }
    C2M_ATOM T operator+=(T v) const { return fetch_add(v) + v; }
    C2M_ATOM T operator-=(T v) const { return fetch_sub(v) - v; }
    C2M_ATOM T operator&=(T v) const { return fetch_and(v) & v; }
    C2M_ATOM T operator|=(T v) const { return fetch_or(v) | v; }
    C2M_ATOM T operator^=(T v) const { return fetch_xor(v) ^ v; }
};

template <class T, thread_scope Scope = thread_scope_system> struct atomic {
    typedef T value_type;
    typedef atomic_ref<T, Scope> c2m_ref;
    T held;
    atomic() = default;
    C2M_ATOM constexpr atomic(T v) : held(v) {}
    C2M_ATOM bool is_lock_free() const { return true; }
    C2M_ATOM T load(memory_order o = memory_order_seq_cst) const { return c2m_ref(const_cast<T&>(held)).load(o); }
    C2M_ATOM void store(T v, memory_order o = memory_order_seq_cst) { c2m_ref(held).store(v, o); }
    C2M_ATOM T fetch_add(T v, memory_order o = memory_order_seq_cst) { return c2m_ref(held).fetch_add(v, o); }
    C2M_ATOM T fetch_sub(T v, memory_order o = memory_order_seq_cst) { return c2m_ref(held).fetch_sub(v, o); }
    C2M_ATOM T fetch_min(T v, memory_order o = memory_order_seq_cst) { return c2m_ref(held).fetch_min(v, o); }
    C2M_ATOM T fetch_max(T v, memory_order o = memory_order_seq_cst) { return c2m_ref(held).fetch_max(v, o); }
    C2M_ATOM T fetch_and(T v, memory_order o = memory_order_seq_cst) { return c2m_ref(held).fetch_and(v, o); }
    C2M_ATOM T fetch_or(T v, memory_order o = memory_order_seq_cst) { return c2m_ref(held).fetch_or(v, o); }
    C2M_ATOM T fetch_xor(T v, memory_order o = memory_order_seq_cst) { return c2m_ref(held).fetch_xor(v, o); }
    C2M_ATOM T exchange(T v, memory_order o = memory_order_seq_cst) { return c2m_ref(held).exchange(v, o); }
    C2M_ATOM bool compare_exchange_strong(T& expected, T desired, memory_order o = memory_order_seq_cst) { return c2m_ref(held).compare_exchange_strong(expected, desired, o); }
    C2M_ATOM bool compare_exchange_strong(T& expected, T desired, memory_order o, memory_order) { return c2m_ref(held).compare_exchange_strong(expected, desired, o); }
    C2M_ATOM bool compare_exchange_weak(T& expected, T desired, memory_order o = memory_order_seq_cst) { return c2m_ref(held).compare_exchange_strong(expected, desired, o); }
    C2M_ATOM bool compare_exchange_weak(T& expected, T desired, memory_order o, memory_order) { return c2m_ref(held).compare_exchange_strong(expected, desired, o); }
    C2M_ATOM operator T() const { return load(); }
    C2M_ATOM T operator=(T v) { store(v); return v; }
    C2M_ATOM T operator++() { return fetch_add(T(1)) + T(1); }
    C2M_ATOM T operator--() { return fetch_sub(T(1)) - T(1); }
    C2M_ATOM T operator++(int) { return fetch_add(T(1)); }
    C2M_ATOM T operator--(int) { return fetch_sub(T(1)); }
    C2M_ATOM T operator+=(T v) { return fetch_add(v) + v; }
    C2M_ATOM T operator-=(T v) { return fetch_sub(v) - v; }
    C2M_ATOM T operator&=(T v) { return fetch_and(v) & v; }
    C2M_ATOM T operator|=(T v) { return fetch_or(v) | v; }
    C2M_ATOM T operator^=(T v) { return fetch_xor(v) ^ v; }
};
namespace std {
template <class T> using atomic = ::cuda::atomic<T, thread_scope_system>;
template <class T> using atomic_ref = ::cuda::atomic_ref<T, thread_scope_system>;
C2M_ATOM inline void atomic_thread_fence(memory_order o) { ::cuda::atomic_thread_fence(o); }
}
}
#ifndef C2M_PARSE
#undef atomicAnd
#undef atomicOr
#undef atomicXor
#undef atomicExch
#undef atomicCAS
#endif
#undef C2M_ATOM
