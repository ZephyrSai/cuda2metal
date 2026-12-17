/* cooperative_groups.h for macOS. Part of cuda2metal (MIT License).
 * Blocks, tiles of up to 32 threads, reductions and scans. The Metal side is in cuda2metal_device.h. */
#pragma once
#include "cuda_runtime.h"
#ifdef C2M_PARSE
namespace cooperative_groups {
#define C2M_GROUP __device__ void sync() const; __device__ unsigned size() const; __device__ unsigned num_threads() const; __device__ unsigned thread_rank() const;
struct thread_block { uint3 a, b; unsigned c; C2M_GROUP __device__ uint3 thread_index() const; __device__ uint3 dim_threads() const; __device__ uint3 group_dim() const; };
struct grid_group { uint3 a, b, c, d; __device__ void sync() const; __device__ unsigned long long size() const; __device__ unsigned long long num_threads() const; __device__ unsigned long long thread_rank() const; };
template <unsigned N> struct thread_block_tile {
    unsigned lane; C2M_GROUP __device__ unsigned meta_group_size() const;
    template <class T> __device__ T shfl(T v, int src) const; template <class T> __device__ T shfl_down(T v, unsigned d) const; template <class T> __device__ T shfl_up(T v, unsigned d) const; template <class T> __device__ T shfl_xor(T v, unsigned x) const;
    __device__ unsigned ballot(int p) const; __device__ int any(int p) const; __device__ int all(int p) const;
};
struct coalesced_group { unsigned a, b; C2M_GROUP __device__ int any(int p) const; __device__ int all(int p) const; };
__device__ thread_block this_thread_block(); __device__ grid_group this_grid(); __device__ coalesced_group coalesced_threads();
template <unsigned N> __device__ thread_block_tile<N> tiled_partition(const thread_block& g);
__device__ void sync(const thread_block& g); template <unsigned N> __device__ void sync(const thread_block_tile<N>& g);
template <unsigned N, class T> __device__ T broadcast(const thread_block_tile<N>& g, T v, int root);
template <class T> struct plus { __device__ T operator()(T, T) const; }; template <class T> struct multiplies { __device__ T operator()(T, T) const; }; template <class T> struct less { __device__ T operator()(T, T) const; };
template <class T> struct greater { __device__ T operator()(T, T) const; }; template <class T> struct bit_and { __device__ T operator()(T, T) const; }; template <class T> struct bit_or { __device__ T operator()(T, T) const; }; template <class T> struct bit_xor { __device__ T operator()(T, T) const; };
template <unsigned N, class T, class Op> __device__ T reduce(const thread_block_tile<N>& g, T v, Op op);
template <unsigned N, class T, class Op> __device__ T inclusive_scan(const thread_block_tile<N>& g, T v, Op op);
template <unsigned N, class T, class Op> __device__ T exclusive_scan(const thread_block_tile<N>& g, T v, Op op);
template <unsigned N, class T, class Op> __device__ T exclusive_scan(const thread_block_tile<N>& g, T v, Op op, T start);
#undef C2M_GROUP
}
#elif defined(C2M_CHECK)
namespace cooperative_groups {
struct thread_block {
    void sync() const { __syncthreads(); }
    unsigned size() const { return blockDim.x * blockDim.y * blockDim.z; }
    unsigned num_threads() const { return size(); }
    unsigned thread_rank() const { return threadIdx.x + blockDim.x * (threadIdx.y + blockDim.y * threadIdx.z); }
    uint3 thread_index() const { return threadIdx; }
    uint3 dim_threads() const { return blockDim; }
    uint3 group_dim() const { return blockDim; }
};
inline thread_block this_thread_block() { return {}; }
struct grid_group {
    unsigned long long size() const { return (unsigned long long)thread_block().size() * gridDim.x * gridDim.y * gridDim.z; }
    unsigned long long num_threads() const { return size(); }
    unsigned long long thread_rank() const { return (unsigned long long)(blockIdx.x + gridDim.x * (blockIdx.y + gridDim.y * blockIdx.z)) * thread_block().size() + thread_block().thread_rank(); }
};
inline grid_group this_grid() { return {}; }
template <unsigned N> struct thread_block_tile {
    void sync() const { __syncwarp(); }
    unsigned size() const { return N; }
    unsigned num_threads() const { return N; }
    unsigned first() const { return c2m::cpu::me->lane & ~(N - 1); }
    unsigned meta_group_size() const { return 32 / N; }
    unsigned thread_rank() const { return c2m::cpu::me->lane & (N - 1); }
    unsigned members() const { return (N == 32 ? ~0u : (1u << (N & 31)) - 1) << first(); }
    template <class T> T shfl(T v, int s, C2M_SITE) const { return __shfl_sync(~0u, v, s, N, f_, l_); }
    template <class T> T shfl_down(T v, unsigned d, C2M_SITE) const { return __shfl_down_sync(~0u, v, d, N, f_, l_); }
    template <class T> T shfl_up(T v, unsigned d, C2M_SITE) const { return __shfl_up_sync(~0u, v, d, N, f_, l_); }
    template <class T> T shfl_xor(T v, unsigned x, C2M_SITE) const { return __shfl_xor_sync(~0u, v, x, N, f_, l_); }
    unsigned ballot(bool p, C2M_SITE) const { return __ballot_sync(members(), p, f_, l_) >> first(); }
    int any(bool p, C2M_SITE) const { return __ballot_sync(members(), p, f_, l_) != 0; }
    int all(bool p, C2M_SITE) const { return __all_sync(members(), p, f_, l_); }
};
template <unsigned N> thread_block_tile<N> tiled_partition(const thread_block&) { return {}; }
inline void sync(const thread_block& g) { g.sync(); }
template <unsigned N> void sync(const thread_block_tile<N>& g) { g.sync(); }
struct coalesced_group {
    unsigned members;
    void sync() const { __syncwarp(); }
    unsigned size() const { return __popc(members); }
    unsigned num_threads() const { return size(); }
    unsigned thread_rank() const { return __popc(members & ((1u << c2m::cpu::me->lane) - 1)); }
    int any(bool p, C2M_SITE) const { return __ballot_sync(members, p, f_, l_) != 0; }
    int all(bool p, C2M_SITE) const { return __ballot_sync(members, p, f_, l_) == members; }
};
inline coalesced_group coalesced_threads(C2M_SITE) { return {__activemask(f_, l_)}; }
template <unsigned N, class T> T broadcast(const thread_block_tile<N>& g, T v, int root, C2M_SITE) { return g.shfl(v, root, f_, l_); }
template <class T> struct plus { T operator()(T a, T b) const { return a + b; } };
template <class T> struct multiplies { T operator()(T a, T b) const { return a * b; } };
template <class T> struct less { T operator()(T a, T b) const { return b < a ? b : a; } };
template <class T> struct greater { T operator()(T a, T b) const { return a < b ? b : a; } };
template <class T> struct bit_and { T operator()(T a, T b) const { return a & b; } };
template <class T> struct bit_or { T operator()(T a, T b) const { return a | b; } };
template <class T> struct bit_xor { T operator()(T a, T b) const { return a ^ b; } };
template <unsigned N, class T, class Op> T reduce(const thread_block_tile<N>& g, T v, Op op, C2M_SITE) { for (unsigned d = N / 2; d; d >>= 1) v = op(v, g.shfl_xor(v, d, f_, l_)); return v; }
template <unsigned N, class T, class Op> T inclusive_scan(const thread_block_tile<N>& g, T v, Op op, C2M_SITE) { for (unsigned d = 1; d < N; d <<= 1) { const T left = g.shfl_up(v, d, f_, l_); if (g.thread_rank() >= d) v = op(left, v); } return v; }
template <unsigned N, class T, class Op> T exclusive_scan(const thread_block_tile<N>& g, T v, Op op, T start = T(0), C2M_SITE) { const T all = inclusive_scan(g, v, op, f_, l_), left = g.shfl_up(all, 1, f_, l_); return g.thread_rank() ? op(start, left) : start; }
}
#else
namespace cooperative_groups {}
#endif
