/* CUDA's cooperative groups: blocks, tiles of up to 32 threads, the lanes that are awake, groups by label; reductions
 * and scans over them. Part of cuda2metal (MIT License). Like c2m_intrinsics.h, one text for Metal, the translator and
 * the CPU checker; only the first section differs. */
#ifndef C2M_GROUPS
#define C2M_GROUPS
#ifdef C2M_PARSE                      /* the translator says which line asks for a wider tile */
#define C2M_ANY_TILE true
#else
#define C2M_ANY_TILE false
#endif
#ifdef __METAL_VERSION__
#define C2M_GF inline
#define C2M_MF
#define C2M_AT_                       /* where the call is in the source: the CPU checker pairs up lanes with it */
#define C2M_AT0
#define C2M_ON_
#define C2M_ON0
#define C2M_MINE thread
namespace c2m {
inline uint mask_of(bool p) { return lanes(p); }
inline uint awake() { return active(); }
inline void warp_sync() { __syncwarp(); }
template <class T> inline T from_lane(T v, uint lane) { return take(v, lane); }
template <class T> inline uint alike(T v) { return match_any(v); }
template <class T> struct limits { static T most() { return metal::numeric_limits<T>::max(); } static T least() { return metal::numeric_limits<T>::lowest(); } };
}
#elif defined(C2M_PARSE)
#define C2M_GF __device__ inline
#define C2M_MF __device__
#define C2M_AT_
#define C2M_AT0
#define C2M_ON_
#define C2M_ON0
#define C2M_MINE
namespace c2m {
__device__ unsigned mask_of(bool p); __device__ unsigned awake(); __device__ void warp_sync();
template <class T> __device__ T from_lane(T v, unsigned lane); template <class T> __device__ unsigned alike(T v);
template <class T> struct limits { static __device__ T most(); static __device__ T least(); };
}
#else
#define C2M_GF inline
#define C2M_MF
#define C2M_AT_ , const char *f_ = __builtin_FILE(), int l_ = __builtin_LINE()
#define C2M_AT0 const char *f_ = __builtin_FILE(), int l_ = __builtin_LINE()
#define C2M_ON_ , f_, l_
#define C2M_ON0 f_, l_
#define C2M_MINE
#include <limits>
namespace c2m {
inline unsigned mask_of(bool p C2M_AT_) { return __ballot(p, f_, l_); }
inline void warp_sync(C2M_AT0) { __syncwarp(~0u, f_, l_); }
inline unsigned awake(C2M_AT0) { return __activemask(f_, l_); }
template <class T> T from_lane(T v, unsigned lane C2M_AT_) { return __shfl(v, (int)lane, 32, f_, l_); }
template <class T> unsigned alike(T v C2M_AT_) { return __match_any_sync(~0u, v, f_, l_); }
template <class T> struct limits { static T most() { return std::numeric_limits<T>::max(); } static T least() { return std::numeric_limits<T>::lowest(); } };
}
#endif

namespace c2m {
C2M_GF unsigned count(unsigned m) { return (unsigned)__popc(m); }
/* the bits of m at the places where who has one, moved together */
C2M_GF unsigned squeeze(unsigned m, unsigned who) { unsigned r = 0; for (unsigned at = 0; who; ++at, who &= who - 1) if (m & who & (0u - who)) r |= 1u << at; return r; }
C2M_GF unsigned low_bits(unsigned n) { return n >= 32 ? 0xffffffffu : (1u << n) - 1; }
}
namespace cooperative_groups {
struct thread_block {
    uint3 at, dims, block, grid;
    unsigned lane;
    C2M_MF void sync(C2M_AT0) const { __syncthreads(); }
    C2M_MF unsigned size() const { return dims.x * dims.y * dims.z; }
    C2M_MF unsigned num_threads() const { return size(); }
    C2M_MF unsigned thread_rank() const { return at.x + dims.x * (at.y + dims.y * at.z); }
    C2M_MF uint3 thread_index() const { return at; }
    C2M_MF uint3 group_index() const { return block; }
    C2M_MF uint3 dim_threads() const { return dims; }
    C2M_MF uint3 group_dim() const { return dims; }
    /* the wait does all of the work: what happens between the two calls may run on either side of a barrier anyway */
    struct token { int unused; };
    C2M_MF token barrier_arrive() const { token t; t.unused = 0; return t; }
    C2M_MF void barrier_wait(token) const { __syncthreads(); }
};
struct grid_group {
    uint3 at, dims, block, grid;
#ifdef C2M_PARSE
    __device__ void sync() const;                        /* C2M107: a barrier cannot reach across blocks */
#endif
    C2M_MF c2m_u64 num_blocks() const { return (c2m_u64)grid.x * grid.y * grid.z; }
    C2M_MF c2m_u64 size() const { return num_blocks() * dims.x * dims.y * dims.z; }
    C2M_MF c2m_u64 num_threads() const { return size(); }
    C2M_MF c2m_u64 block_rank() const { return block.x + grid.x * (block.y + (c2m_u64)grid.y * block.z); }
    C2M_MF c2m_u64 thread_rank() const { return block_rank() * dims.x * dims.y * dims.z + at.x + dims.x * (at.y + dims.y * at.z); }
    C2M_MF uint3 block_index() const { return block; }
    C2M_MF uint3 group_index() const { return block; }
    C2M_MF uint3 dim_blocks() const { return grid; }
    C2M_MF uint3 grid_dim() const { return grid; }
    C2M_MF uint3 dim_threads() const { return dims; }
    C2M_MF uint3 group_dim() const { return grid; }
    C2M_MF bool is_valid() const { return true; }
};
/* any lanes of one warp */
struct coalesced_group {
    unsigned lane, members, group, groups;
    C2M_MF void sync(C2M_AT0) const { c2m::warp_sync(C2M_ON0); }
    C2M_MF unsigned size() const { return c2m::count(members); }
    C2M_MF unsigned num_threads() const { return size(); }
    C2M_MF unsigned thread_rank() const { return c2m::count(members & c2m::low_bits(lane)); }
    C2M_MF unsigned meta_group_rank() const { return group; }
    C2M_MF unsigned meta_group_size() const { return groups; }
    C2M_MF unsigned lane_of(unsigned rank) const { return rank < size() ? __fns(members, 0, (int)rank + 1) : lane; }
    template <class T> C2M_MF T shfl(T v, int src C2M_AT_) const { return c2m::from_lane(v, lane_of((unsigned)src) C2M_ON_); }
    template <class T> C2M_MF T shfl_down(T v, unsigned d C2M_AT_) const { return c2m::from_lane(v, lane_of(thread_rank() + d) C2M_ON_); }
    template <class T> C2M_MF T shfl_up(T v, unsigned d C2M_AT_) const { return c2m::from_lane(v, thread_rank() >= d ? lane_of(thread_rank() - d) : lane C2M_ON_); }
    C2M_MF unsigned ballot(bool p C2M_AT_) const { return c2m::squeeze(c2m::mask_of(p C2M_ON_), members); }
    C2M_MF int any(bool p C2M_AT_) const { return (c2m::mask_of(p C2M_ON_) & members) != 0; }
    C2M_MF int all(bool p C2M_AT_) const { return (c2m::mask_of(p C2M_ON_) & members) == members; }
    template <class T> C2M_MF unsigned match_any(T v C2M_AT_) const { return c2m::squeeze(c2m::alike(v C2M_ON_), members); }
    template <class T> C2M_MF unsigned match_all(T v, C2M_MINE int* same C2M_AT_) const { *same = (c2m::alike(v C2M_ON_) & members) == members; return *same ? c2m::low_bits(size()) : 0; }
};
/* N lanes next to each other, N up to 32 */
template <unsigned N, class Parent = void> struct thread_block_tile {
    unsigned lane, rank, total;                          /* where this thread is in what was divided, and how many threads that had */
    C2M_MF void sync(C2M_AT0) const { c2m::warp_sync(C2M_ON0); }
    C2M_MF unsigned size() const { return N; }
    C2M_MF unsigned num_threads() const { return N; }
    C2M_MF unsigned thread_rank() const { return lane & (N - 1); }
    C2M_MF unsigned meta_group_rank() const { return rank / N; }
    C2M_MF unsigned meta_group_size() const { return (total + N - 1) / N; }
    C2M_MF unsigned first() const { return lane & ~(N - 1); }
    C2M_MF unsigned mask() const { return c2m::low_bits(N) << first(); }
    template <class T> C2M_MF T shfl(T v, int src C2M_AT_) const { return c2m::from_lane(v, first() | ((unsigned)src & (N - 1)) C2M_ON_); }
    template <class T> C2M_MF T shfl_down(T v, unsigned d C2M_AT_) const { return c2m::from_lane(v, thread_rank() + d < N ? lane + d : lane C2M_ON_); }
    template <class T> C2M_MF T shfl_up(T v, unsigned d C2M_AT_) const { return c2m::from_lane(v, thread_rank() >= d ? lane - d : lane C2M_ON_); }
    template <class T> C2M_MF T shfl_xor(T v, unsigned x C2M_AT_) const { return c2m::from_lane(v, (thread_rank() ^ x) < N ? lane ^ x : lane C2M_ON_); }
    C2M_MF unsigned ballot(bool p C2M_AT_) const { return (c2m::mask_of(p C2M_ON_) & mask()) >> first(); }
    C2M_MF int any(bool p C2M_AT_) const { return (c2m::mask_of(p C2M_ON_) & mask()) != 0; }
    C2M_MF int all(bool p C2M_AT_) const { return !any(!p C2M_ON_); }
    template <class T> C2M_MF unsigned match_any(T v C2M_AT_) const { return (c2m::alike(v C2M_ON_) & mask()) >> first(); }
    template <class T> C2M_MF unsigned match_all(T v, C2M_MINE int* same C2M_AT_) const { *same = (c2m::alike(v C2M_ON_) & mask()) == mask(); return *same ? c2m::low_bits(N) : 0; }
};
/* what all of them turn into when a function takes just "a group" */
struct thread_group {
    unsigned threads, rank, group, groups;
    bool whole_block;
    C2M_MF thread_group() {}
    C2M_MF thread_group(thread_block g) : threads(g.size()), rank(g.thread_rank()), group(0), groups(1), whole_block(true) {}
    C2M_MF thread_group(coalesced_group g) : threads(g.size()), rank(g.thread_rank()), group(g.group), groups(g.groups), whole_block(false) {}
    template <unsigned N, class P> C2M_MF thread_group(thread_block_tile<N, P> g) : threads(N), rank(g.thread_rank()), group(g.meta_group_rank()), groups(g.meta_group_size()), whole_block(false) {}
    C2M_MF void sync(C2M_AT0) const { if (whole_block) __syncthreads(); else c2m::warp_sync(C2M_ON0); }
    C2M_MF unsigned size() const { return threads; }
    C2M_MF unsigned num_threads() const { return threads; }
    C2M_MF unsigned thread_rank() const { return rank; }
    C2M_MF unsigned meta_group_rank() const { return group; }
    C2M_MF unsigned meta_group_size() const { return groups; }
};

/* ------------------------------------------------------------------ making groups. The translator adds the arguments on Metal */
#ifdef __METAL_VERSION__
inline thread_block this_thread_block(uint3 threadIdx, uint3 blockDim, uint3 blockIdx, uint3 gridDim, uint simdLane) { thread_block g; g.at = threadIdx; g.dims = blockDim; g.block = blockIdx; g.grid = gridDim; g.lane = simdLane; return g; }
inline grid_group this_grid(uint3 threadIdx, uint3 blockDim, uint3 blockIdx, uint3 gridDim) { grid_group g; g.at = threadIdx; g.dims = blockDim; g.block = blockIdx; g.grid = gridDim; return g; }
inline coalesced_group coalesced_threads(uint simdLane) { return {simdLane, c2m::awake(), 0, 1}; }
#elif defined(C2M_PARSE)
__device__ thread_block this_thread_block(); __device__ grid_group this_grid(); __device__ coalesced_group coalesced_threads();
#else
inline thread_block this_thread_block() { return {threadIdx, blockDim, blockIdx, gridDim, (unsigned)c2m::cpu::me->lane}; }
inline grid_group this_grid() { return {threadIdx, blockDim, blockIdx, gridDim}; }
inline coalesced_group coalesced_threads(C2M_AT0) { return {(unsigned)c2m::cpu::me->lane, c2m::awake(C2M_ON0), 0, 1}; }
#endif
template <unsigned N> C2M_GF thread_block_tile<N> tiled_partition(thread_block g) { static_assert((N <= 32 || C2M_ANY_TILE) && (N & (N - 1)) == 0, "a tile has 1, 2, 4, 8, 16 or 32 threads here"); thread_block_tile<N> t; t.lane = g.lane; t.rank = g.thread_rank(); t.total = g.size(); return t; }
template <unsigned N, unsigned M, class P> C2M_GF thread_block_tile<N, thread_block_tile<M, P> > tiled_partition(thread_block_tile<M, P> g) { static_assert(N <= M && (N & (N - 1)) == 0, "a tile has 1, 2, 4, 8, 16 or 32 threads here"); thread_block_tile<N, thread_block_tile<M, P> > t; t.lane = g.lane; t.rank = g.thread_rank(); t.total = M; return t; }
C2M_GF coalesced_group tiled_partition(coalesced_group g, unsigned n) {
    coalesced_group r = g;
    r.members = 0; r.group = g.thread_rank() / n; r.groups = (g.size() + n - 1) / n;
    unsigned k = 0;
    for (unsigned m = g.members; m; m &= m - 1, ++k) if (k / n == r.group) r.members |= m & (0u - m);
    return r;
}
C2M_GF thread_group tiled_partition(thread_block g, unsigned n) { thread_group r; const unsigned at = g.thread_rank(); r.threads = n; r.rank = at % n; r.group = at / n; r.groups = (g.size() + n - 1) / n; r.whole_block = n > 32; return r; }
/* the threads of a group that have the same label */
template <class L> C2M_GF coalesced_group labeled_partition(coalesced_group g, L label C2M_AT_) { coalesced_group r = g; r.members = c2m::alike(label C2M_ON_) & g.members; r.group = 0; r.groups = 1; return r; }
template <unsigned N, class P, class L> C2M_GF coalesced_group labeled_partition(thread_block_tile<N, P> g, L label C2M_AT_) { coalesced_group r; r.lane = g.lane; r.members = c2m::alike(label C2M_ON_) & g.mask() & c2m::awake(C2M_ON0); r.group = 0; r.groups = 1; return r; }
template <class G> C2M_GF coalesced_group binary_partition(G g, bool label C2M_AT_) { return labeled_partition(g, (int)label C2M_ON_); }

/* ------------------------------------------------------------------ using them */
template <class G> C2M_GF void sync(G g C2M_AT_) { g.sync(C2M_ON0); }
template <class G, class T> C2M_GF T broadcast(G g, T v, int root C2M_AT_) { return g.shfl(v, root C2M_ON_); }
#define C2M_OP(N, E, FIRST) template <class T> struct N { C2M_MF T operator()(T a, T b) const { return E; } static C2M_MF T identity() { return FIRST; } };
C2M_OP(plus, a + b, T(0)) C2M_OP(multiplies, a * b, T(1)) C2M_OP(less, b < a ? b : a, c2m::limits<T>::most()) C2M_OP(greater, a < b ? b : a, c2m::limits<T>::least())
C2M_OP(bit_and, a & b, T(~T(0))) C2M_OP(bit_or, a | b, T(0)) C2M_OP(bit_xor, a ^ b, T(0))
#undef C2M_OP
/* an operation of the user's own has no known first value: CUDA leaves the result of thread 0 open, here it is zero */
template <class Op, class T> struct first_value { static C2M_MF T get() { return T(0); } };
#define C2M_FIRST(N) template <class T> struct first_value<N<T>, T> { static C2M_MF T get() { return N<T>::identity(); } };
C2M_FIRST(plus) C2M_FIRST(multiplies) C2M_FIRST(less) C2M_FIRST(greater) C2M_FIRST(bit_and) C2M_FIRST(bit_or) C2M_FIRST(bit_xor)
#undef C2M_FIRST
template <class G, class T, class Op> C2M_GF T reduce(G g, T v, Op op C2M_AT_) {
    const unsigned r = g.thread_rank(), n = g.size();
    for (unsigned d = 1; d < n; d <<= 1) { const T o = g.shfl_down(v, d C2M_ON_); if (r + d < n) v = op(v, o); }
    return g.shfl(v, 0 C2M_ON_);
}
template <unsigned N, class P, class T, class Op> C2M_GF T reduce(thread_block_tile<N, P> g, T v, Op op C2M_AT_) { for (unsigned d = N / 2; d; d >>= 1) v = op(v, g.shfl_xor(v, d C2M_ON_)); return v; }
template <class G, class T, class Op> C2M_GF T inclusive_scan(G g, T v, Op op C2M_AT_) {
    const unsigned r = g.thread_rank(), n = g.size();
    for (unsigned d = 1; d < n; d <<= 1) { const T left = g.shfl_up(v, d C2M_ON_); if (r >= d) v = op(left, v); }
    return v;
}
template <class G, class T, class Op> C2M_GF T exclusive_scan(G g, T v, Op op C2M_AT_) { const T upto = inclusive_scan(g, v, op C2M_ON_), left = g.shfl_up(upto, 1 C2M_ON_); return g.thread_rank() ? left : first_value<Op, T>::get(); }
template <class G, class T, class Op> C2M_GF T exclusive_scan(G g, T v, Op op, T start C2M_AT_) { const T upto = inclusive_scan(g, v, op C2M_ON_), left = g.shfl_up(upto, 1 C2M_ON_); return g.thread_rank() ? op(start, left) : start; }
}
#endif
