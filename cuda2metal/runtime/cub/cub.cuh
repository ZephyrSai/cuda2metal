/* cub/cub.cuh for macOS. Part of cuda2metal (MIT License).
 * In kernels: BlockReduce, WarpReduce and BlockScan (the Metal side is in cuda2metal_device.h).
 * From the host: DeviceRadixSort, sums, minima and maxima of DeviceReduce and the sums of DeviceScan run on the GPU if there
 * are enough elements (see c2m_parallel.h); the rest runs on the CPU, on the memory it shares with the GPU. */
#pragma once
#include <algorithm>
#include <limits>
#include <numeric>
#include <vector>
#include "../cuda_runtime.h"
#include "../c2m_parallel.h"

namespace cub {
enum BlockReduceAlgorithm { BLOCK_REDUCE_RAKING, BLOCK_REDUCE_RAKING_COMMUTATIVE_ONLY, BLOCK_REDUCE_WARP_REDUCTIONS };
enum BlockScanAlgorithm { BLOCK_SCAN_RAKING, BLOCK_SCAN_RAKING_MEMOIZE, BLOCK_SCAN_WARP_SCANS };
struct Sum { template <class T> __host__ __device__ T operator()(const T& a, const T& b) const { return a + b; } };
struct Max { template <class T> __host__ __device__ T operator()(const T& a, const T& b) const { return a < b ? b : a; } };
struct Min { template <class T> __host__ __device__ T operator()(const T& a, const T& b) const { return b < a ? b : a; } };
#ifdef C2M_PARSE
template <class T, int X, BlockReduceAlgorithm A = BLOCK_REDUCE_RAKING, int Y = 1, int Z = 1> struct BlockReduce {
    struct TempStorage { T v[X * Y * Z]; };
    __device__ BlockReduce(TempStorage&); __device__ T Sum(T v); template <class Op> __device__ T Reduce(T v, Op op);
};
template <class T, int N = 32> struct WarpReduce { struct TempStorage { T v[N]; }; __device__ WarpReduce(TempStorage&); __device__ T Sum(T v); template <class Op> __device__ T Reduce(T v, Op op); };
template <class T, int X, BlockScanAlgorithm A = BLOCK_SCAN_RAKING, int Y = 1, int Z = 1> struct BlockScan {
    struct TempStorage { T v[X * Y * Z]; };
    __device__ BlockScan(TempStorage&); __device__ void ExclusiveSum(T v, T& out); __device__ void InclusiveSum(T v, T& out);
    template <class Op> __device__ void ExclusiveScan(T v, T& out, T start, Op op); template <class Op> __device__ void InclusiveScan(T v, T& out, Op op);
};
#elif defined(C2M_CHECK)
namespace detail {
inline int rank() { return threadIdx.x + blockDim.x * (threadIdx.y + blockDim.y * threadIdx.z); }
inline int count() { return blockDim.x * blockDim.y * blockDim.z; }
}
template <class T, int X, BlockReduceAlgorithm A = BLOCK_REDUCE_RAKING, int Y = 1, int Z = 1> struct BlockReduce {
    struct TempStorage { T v[X * Y * Z]; };
    TempStorage& t;
    BlockReduce(TempStorage& s) : t(s) {}
    template <class Op> T Reduce(T v, Op op) { t.v[detail::rank()] = v; __syncthreads(); if (!detail::rank()) for (int i = 1; i < detail::count(); ++i) v = op(v, t.v[i]); __syncthreads(); return v; }
    T Sum(T v) { return Reduce(v, cub::Sum()); }
};
template <class T, int N = 32> struct WarpReduce {
    struct TempStorage { T v[N]; };
    WarpReduce(TempStorage&) {}
    template <class Op> T Reduce(T v, Op op, C2M_SITE) { for (int d = 1; d < N; d <<= 1) { const T o = __shfl_down_sync(~0u, v, d, 32, f_, l_); if ((c2m::cpu::me->lane & (N - 1)) + d < N) v = op(v, o); } return v; }
    T Sum(T v, C2M_SITE) { return Reduce(v, cub::Sum(), f_, l_); }
};
template <class T, int X, BlockScanAlgorithm A = BLOCK_SCAN_RAKING, int Y = 1, int Z = 1> struct BlockScan {
    struct TempStorage { T v[X * Y * Z]; };
    TempStorage& t;
    BlockScan(TempStorage& s) : t(s) {}
    template <class Op> void ExclusiveScan(T v, T& out, T start, Op op) { t.v[detail::rank()] = v; __syncthreads(); T r = start; for (int i = 0; i < detail::rank(); ++i) r = op(r, t.v[i]); __syncthreads(); out = r; }
    template <class Op> void InclusiveScan(T v, T& out, Op op) { t.v[detail::rank()] = v; __syncthreads(); T r = t.v[0]; for (int i = 1; i <= detail::rank(); ++i) r = op(r, t.v[i]); __syncthreads(); out = r; }
    void ExclusiveSum(T v, T& out) { ExclusiveScan(v, out, T(0), cub::Sum()); }
    void InclusiveSum(T v, T& out) { InclusiveScan(v, out, cub::Sum()); }
};
#endif

/* ------------------------------------------------------------------ iterators that compute */
template <class V, class F, class I, class O = ptrdiff_t> struct TransformInputIterator {
    typedef V value_type; typedef V reference; typedef V* pointer; typedef O difference_type; typedef std::random_access_iterator_tag iterator_category; typedef TransformInputIterator self_type;
    I from; F f;
    __host__ __device__ TransformInputIterator(I i, F g) : from(i), f(g) {}
    __host__ __device__ V operator*() const { return f(*from); } template <class N> __host__ __device__ V operator[](N n) const { return f(from[n]); }
    __host__ __device__ TransformInputIterator& operator++() { ++from; return *this; } template <class N> __host__ __device__ TransformInputIterator operator+(N n) const { return TransformInputIterator(from + n, f); }
};
template <class V, class O = ptrdiff_t> struct CountingInputIterator {
    typedef V value_type; typedef V reference; typedef V* pointer; typedef O difference_type; typedef std::random_access_iterator_tag iterator_category;
    V v;
    __host__ __device__ CountingInputIterator(V x) : v(x) {}
    __host__ __device__ V operator*() const { return v; } template <class N> __host__ __device__ V operator[](N n) const { return v + (V)n; }
    __host__ __device__ CountingInputIterator& operator++() { ++v; return *this; } template <class N> __host__ __device__ CountingInputIterator operator+(N n) const { return CountingInputIterator(v + (V)n); }
};
template <class V, class O = ptrdiff_t> struct ConstantInputIterator {
    typedef V value_type; typedef V reference; typedef V* pointer; typedef O difference_type; typedef std::random_access_iterator_tag iterator_category;
    V v;
    __host__ __device__ ConstantInputIterator(V x, O = 0) : v(x) {}
    __host__ __device__ V operator*() const { return v; } template <class N> __host__ __device__ V operator[](N) const { return v; }
    __host__ __device__ ConstantInputIterator& operator++() { return *this; } template <class N> __host__ __device__ ConstantInputIterator operator+(N) const { return *this; }
};
template <class K, class V> struct KeyValuePair { typedef K Key; typedef V Value; K key; V value; };
/* two buffers that take turns; here the sorted one ends up in the other */
template <class T> struct DoubleBuffer {
    T* d_buffers[2]; int selector;
    __host__ __device__ DoubleBuffer() : selector(0) { d_buffers[0] = d_buffers[1] = 0; }
    __host__ __device__ DoubleBuffer(T* current, T* other) : selector(0) { d_buffers[0] = current; d_buffers[1] = other; }
    __host__ __device__ T* Current() { return d_buffers[selector]; } __host__ __device__ T* Alternate() { return d_buffers[selector ^ 1]; }
};
template <class T> struct Traits { static const bool PRIMITIVE = std::is_arithmetic<T>::value; static T Max() { return std::numeric_limits<T>::max(); } static T Lowest() { return std::numeric_limits<T>::lowest(); } };

/* host functions: called once without memory to ask how much is needed, then again to do the work */
#define C2M_CUB(BODY) { if (!temp) { bytes = 1; return cudaSuccess; } if (cudaError_t e = cudaDeviceSynchronize()) return e; BODY return cudaSuccess; }
#define C2M_CUB_ARGS void *temp, size_t &bytes
template <class T> __host__ typename std::remove_cv<typename std::remove_reference<decltype(*std::declval<T>())>::type>::type value_of(T);
namespace gpu {
template <class A, class T, class = typename std::enable_if<std::is_same<typename std::remove_cv<A>::type, T>::value>::type> __host__ inline bool fold(int, A* in, T* out, size_t n, c2m::parallel::op o) { return c2m::parallel::reduce((const T*)in, n, o, out); }
template <class I, class O> __host__ inline bool fold(long, I, O, size_t, c2m::parallel::op) { return false; }
template <class A, class T, class = typename std::enable_if<std::is_same<typename std::remove_cv<A>::type, T>::value>::type> __host__ inline bool scan(int, A* in, T* out, size_t n, bool inclusive) { return c2m::parallel::scan((const T*)in, out, n, c2m::parallel::add, T(0), inclusive); }
template <class I, class O> __host__ inline bool scan(long, I, O, size_t, bool) { return false; }
/* does a sort by bits [from, to) put a before b? */
template <class K> __host__ inline bool before(const K& a, const K& b, int from, int to) {
    if constexpr (std::is_arithmetic<K>::value) if (from || to != (int)sizeof(K) * 8) return c2m::parallel::bits_of(a, from, to) < c2m::parallel::bits_of(b, from, to);
    return a < b;
}
}
struct DeviceReduce {
    template <class I, class O, class Op, class T> __host__ static cudaError_t Reduce(C2M_CUB_ARGS, I in, O out, int n, Op op, T start, cudaStream_t = 0) C2M_CUB(T r = start; for (int i = 0; i < n; ++i) r = op(r, (T)in[i]); *out = r;)
    template <class I, class O> __host__ static cudaError_t Sum(C2M_CUB_ARGS, I in, O out, int n, cudaStream_t = 0) C2M_CUB(if (gpu::fold(0, in, out, n, c2m::parallel::add)) return cudaSuccess; auto r = decltype(value_of(out))(); for (int i = 0; i < n; ++i) r = r + in[i]; *out = r;)
    template <class I, class O> __host__ static cudaError_t Min(C2M_CUB_ARGS, I in, O out, int n, cudaStream_t = 0) C2M_CUB(if (gpu::fold(0, in, out, n, c2m::parallel::least)) return cudaSuccess; auto r = std::numeric_limits<decltype(value_of(out))>::max(); for (int i = 0; i < n; ++i) if (in[i] < r) r = in[i]; *out = r;)
    template <class I, class O> __host__ static cudaError_t Max(C2M_CUB_ARGS, I in, O out, int n, cudaStream_t = 0) C2M_CUB(if (gpu::fold(0, in, out, n, c2m::parallel::most)) return cudaSuccess; auto r = std::numeric_limits<decltype(value_of(out))>::lowest(); for (int i = 0; i < n; ++i) if (r < in[i]) r = in[i]; *out = r;)
    template <class I, class O> __host__ static cudaError_t ArgMax(C2M_CUB_ARGS, I in, O out, int n, cudaStream_t = 0) C2M_CUB(int at = 0; for (int i = 1; i < n; ++i) if (in[at] < in[i]) at = i; out->key = at; out->value = in[at];)
    template <class I, class O> __host__ static cudaError_t ArgMin(C2M_CUB_ARGS, I in, O out, int n, cudaStream_t = 0) C2M_CUB(int at = 0; for (int i = 1; i < n; ++i) if (in[i] < in[at]) at = i; out->key = at; out->value = in[at];)
    template <class K, class U, class I, class O, class N, class Op> __host__ static cudaError_t ReduceByKey(C2M_CUB_ARGS, K keys, U unique, I in, O out, N* count, Op op, int n, cudaStream_t = 0)
        C2M_CUB(int k = 0; for (int i = 0; i < n; ++k) { const auto key = decltype(value_of(keys))(keys[i]); auto r = decltype(value_of(in))(in[i]); for (++i; i < n && keys[i] == key; ++i) r = op(r, in[i]); unique[k] = key; out[k] = r; } *count = k;)
};
struct DeviceScan {
    template <class I, class O, class Op, class T> __host__ static cudaError_t ExclusiveScan(C2M_CUB_ARGS, I in, O out, Op op, T start, int n, cudaStream_t = 0) C2M_CUB(T r = start; for (int i = 0; i < n; ++i) { const T v = in[i]; out[i] = r; r = op(r, v); })
    template <class I, class O, class Op> __host__ static cudaError_t InclusiveScan(C2M_CUB_ARGS, I in, O out, Op op, int n, cudaStream_t = 0) C2M_CUB(auto r = value_type(in[0]); for (int i = 0; i < n; ++i) { if (i) r = op(r, value_type(in[i])); out[i] = r; })
    template <class I, class O> __host__ static cudaError_t ExclusiveSum(C2M_CUB_ARGS, I in, O out, int n, cudaStream_t = 0) C2M_CUB(if (gpu::scan(0, in, out, n, false)) return cudaSuccess; auto r = decltype(value_of(in))(); for (int i = 0; i < n; ++i) { const auto v = in[i]; out[i] = r; r = r + v; })
    template <class I, class O> __host__ static cudaError_t InclusiveSum(C2M_CUB_ARGS, I in, O out, int n, cudaStream_t = 0) C2M_CUB(if (gpu::scan(0, in, out, n, true)) return cudaSuccess; auto r = decltype(value_of(in))(); for (int i = 0; i < n; ++i) { r = r + in[i]; out[i] = r; })
private:
    template <class T> __host__ static T value_type(const T& v) { return v; }
};
struct DeviceRadixSort {
    template <class K> __host__ static cudaError_t SortKeys(C2M_CUB_ARGS, DoubleBuffer<K>& k, int n, int from = 0, int to = sizeof(K) * 8, cudaStream_t s = 0) { const cudaError_t e = SortKeys(temp, bytes, k.Current(), k.Alternate(), n, from, to, s); if (temp) k.selector ^= 1; return e; }
    template <class K> __host__ static cudaError_t SortKeysDescending(C2M_CUB_ARGS, DoubleBuffer<K>& k, int n, int from = 0, int to = sizeof(K) * 8, cudaStream_t s = 0) { const cudaError_t e = SortKeysDescending(temp, bytes, k.Current(), k.Alternate(), n, from, to, s); if (temp) k.selector ^= 1; return e; }
    template <class K, class V> __host__ static cudaError_t SortPairs(C2M_CUB_ARGS, DoubleBuffer<K>& k, DoubleBuffer<V>& v, int n, int from = 0, int to = sizeof(K) * 8, cudaStream_t s = 0) { const cudaError_t e = SortPairs(temp, bytes, k.Current(), k.Alternate(), v.Current(), v.Alternate(), n, from, to, s); if (temp) k.selector ^= 1, v.selector ^= 1; return e; }
    template <class K, class V> __host__ static cudaError_t SortPairsDescending(C2M_CUB_ARGS, DoubleBuffer<K>& k, DoubleBuffer<V>& v, int n, int from = 0, int to = sizeof(K) * 8, cudaStream_t s = 0) { const cudaError_t e = SortPairsDescending(temp, bytes, k.Current(), k.Alternate(), v.Current(), v.Alternate(), n, from, to, s); if (temp) k.selector ^= 1, v.selector ^= 1; return e; }
    template <class K> __host__ static cudaError_t SortKeys(C2M_CUB_ARGS, const K* in, K* out, int n, int from = 0, int to = sizeof(K) * 8, cudaStream_t = 0) C2M_CUB(if (c2m::parallel::sort(in, out, n, false, from, to)) return cudaSuccess; std::copy(in, in + n, out); std::stable_sort(out, out + n, [=](const K& a, const K& b) { return gpu::before(a, b, from, to); });)
    template <class K> __host__ static cudaError_t SortKeysDescending(C2M_CUB_ARGS, const K* in, K* out, int n, int from = 0, int to = sizeof(K) * 8, cudaStream_t = 0) C2M_CUB(if (c2m::parallel::sort(in, out, n, true, from, to)) return cudaSuccess; std::copy(in, in + n, out); std::stable_sort(out, out + n, [=](const K& a, const K& b) { return gpu::before(b, a, from, to); });)
    template <class K, class V> __host__ static cudaError_t SortPairs(C2M_CUB_ARGS, const K* ki, K* ko, const V* vi, V* vo, int n, int from = 0, int to = sizeof(K) * 8, cudaStream_t = 0) C2M_CUB(if (c2m::parallel::sort(ki, ko, vi, vo, n, false, from, to)) return cudaSuccess; pairs(ki, ko, vi, vo, n, [=](int a, int b) { return gpu::before(ki[a], ki[b], from, to); });)
    template <class K, class V> __host__ static cudaError_t SortPairsDescending(C2M_CUB_ARGS, const K* ki, K* ko, const V* vi, V* vo, int n, int from = 0, int to = sizeof(K) * 8, cudaStream_t = 0) C2M_CUB(if (c2m::parallel::sort(ki, ko, vi, vo, n, true, from, to)) return cudaSuccess; pairs(ki, ko, vi, vo, n, [=](int a, int b) { return gpu::before(ki[b], ki[a], from, to); });)
private:
    template <class K, class V, class F> __host__ static void pairs(const K* ki, K* ko, const V* vi, V* vo, int n, F less) {
        std::vector<int> at(n); std::iota(at.begin(), at.end(), 0); std::stable_sort(at.begin(), at.end(), less);
        std::vector<K> k(n); std::vector<V> v(n); for (int i = 0; i < n; ++i) { k[i] = ki[at[i]]; v[i] = vi[at[i]]; }
        std::copy(k.begin(), k.end(), ko); std::copy(v.begin(), v.end(), vo);
    }
};
struct DeviceSelect {
    template <class I, class F, class O, class N> __host__ static cudaError_t Flagged(C2M_CUB_ARGS, I in, F flags, O out, N* count, int n, cudaStream_t = 0) C2M_CUB(int k = 0; for (int i = 0; i < n; ++i) if (flags[i]) out[k++] = in[i]; *count = k;)
    template <class I, class O, class N, class P> __host__ static cudaError_t If(C2M_CUB_ARGS, I in, O out, N* count, int n, P keep, cudaStream_t = 0) C2M_CUB(int k = 0; for (int i = 0; i < n; ++i) if (keep(in[i])) out[k++] = in[i]; *count = k;)
    template <class I, class O, class N> __host__ static cudaError_t Unique(C2M_CUB_ARGS, I in, O out, N* count, int n, cudaStream_t = 0) C2M_CUB(int k = 0; for (int i = 0; i < n; ++i) { const auto v = decltype(value_of(in))(in[i]); if (!i || !(v == in[i - 1])) out[k++] = v; } *count = k;)
};
struct DevicePartition {            /* the chosen ones in front, the others behind them from the end backwards, as in CUB */
    template <class I, class O, class N, class P> __host__ static cudaError_t If(C2M_CUB_ARGS, I in, O out, N* count, int n, P keep, cudaStream_t = 0) C2M_CUB(int k = 0; int e = n; for (int i = 0; i < n; ++i) if (keep(in[i])) out[k++] = in[i]; else out[--e] = in[i]; *count = k;)
    template <class I, class F, class O, class N> __host__ static cudaError_t Flagged(C2M_CUB_ARGS, I in, F flags, O out, N* count, int n, cudaStream_t = 0) C2M_CUB(int k = 0; int e = n; for (int i = 0; i < n; ++i) if (flags[i]) out[k++] = in[i]; else out[--e] = in[i]; *count = k;)
};
struct DeviceRunLengthEncode {
    template <class I, class U, class L, class N> __host__ static cudaError_t Encode(C2M_CUB_ARGS, I in, U unique, L lengths, N* count, int n, cudaStream_t = 0) C2M_CUB(int k = 0; for (int i = 0; i < n; ++k) { const int from = i; const auto v = decltype(value_of(in))(in[i]); while (i < n && in[i] == v) ++i; unique[k] = v; lengths[k] = i - from; } *count = k;)
};
struct DeviceHistogram {
    template <class I, class C, class T> __host__ static cudaError_t HistogramEven(C2M_CUB_ARGS, I in, C* bins, int levels, T lower, T upper, long n, cudaStream_t = 0)
        C2M_CUB(for (int b = 0; b < levels - 1; ++b) bins[b] = 0; const double width = ((double)upper - (double)lower) / (levels - 1); for (long i = 0; i < n; ++i) if (!(in[i] < lower) && in[i] < upper) ++bins[std::min((int)(((double)in[i] - (double)lower) / width), levels - 2)];)
    template <class I, class C, class T> __host__ static cudaError_t HistogramRange(C2M_CUB_ARGS, I in, C* bins, int levels, const T* edge, long n, cudaStream_t = 0)
        C2M_CUB(for (int b = 0; b < levels - 1; ++b) bins[b] = 0; for (long i = 0; i < n; ++i) { const long b = std::upper_bound(edge, edge + levels, (T)in[i]) - edge - 1; if (b >= 0 && b < levels - 1) ++bins[b]; })
};
struct DeviceFor {
    template <class S, class F> __host__ static cudaError_t Bulk(C2M_CUB_ARGS, S n, F f, cudaStream_t = 0) C2M_CUB(for (S i = 0; i < n; ++i) f(i);)
    template <class I, class S, class F> __host__ static cudaError_t ForEachN(C2M_CUB_ARGS, I first, S n, F f, cudaStream_t = 0) C2M_CUB(for (S i = 0; i < n; ++i) f(first[i]);)
};
struct DeviceSegmentedReduce {
    template <class I, class O, class A, class B> __host__ static cudaError_t Sum(C2M_CUB_ARGS, I in, O out, int n, A first, B last, cudaStream_t = 0) C2M_CUB(for (int s = 0; s < n; ++s) { auto r = decltype(value_of(out))(); for (auto i = first[s]; i < last[s]; ++i) r = r + in[i]; out[s] = r; })
    template <class I, class O, class A, class B> __host__ static cudaError_t Min(C2M_CUB_ARGS, I in, O out, int n, A first, B last, cudaStream_t = 0) C2M_CUB(for (int s = 0; s < n; ++s) { auto r = std::numeric_limits<decltype(value_of(out))>::max(); for (auto i = first[s]; i < last[s]; ++i) if (in[i] < r) r = in[i]; out[s] = r; })
    template <class I, class O, class A, class B> __host__ static cudaError_t Max(C2M_CUB_ARGS, I in, O out, int n, A first, B last, cudaStream_t = 0) C2M_CUB(for (int s = 0; s < n; ++s) { auto r = std::numeric_limits<decltype(value_of(out))>::lowest(); for (auto i = first[s]; i < last[s]; ++i) if (r < in[i]) r = in[i]; out[s] = r; })
};
#undef C2M_CUB
#undef C2M_CUB_ARGS
}
