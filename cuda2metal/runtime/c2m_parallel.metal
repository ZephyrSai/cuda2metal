/* Sorting, reductions and scans for the host functions of Thrust and CUB. Part of cuda2metal (MIT License).
 *
 * The fastest published radix sorts and scans let a group wait for the group before it. Metal does not promise that the
 * other group ever gets to run, so nothing here waits: totals per block first, then a scan of the totals, then the blocks
 * again. Every loop has a fixed length. 256 threads per group, SIMD-groups of 32. */
#include <metal_stdlib>
using namespace metal;

constant constexpr uint GROUP = 256, LANES = 32, EACH = 16, BLOCK = GROUP * EACH;

struct Add { template <class T> static T of(T a, T b) { return a + b; } template <class T> static T none() { return T(0); } };
struct Least { template <class T> static T of(T a, T b) { return b < a ? b : a; } template <class T> static T none() { return numeric_limits<T>::has_infinity ? numeric_limits<T>::infinity() : numeric_limits<T>::max(); } };
struct Most { template <class T> static T of(T a, T b) { return a < b ? b : a; } template <class T> static T none() { return numeric_limits<T>::has_infinity ? -numeric_limits<T>::infinity() : numeric_limits<T>::lowest(); } };

/* one result for every GROUP * each values */
template <class T, class Op>
kernel void fold(device const T* in [[buffer(0)]], device T* out [[buffer(1)]], constant uint& n [[buffer(2)]], constant uint& each [[buffer(3)]],
                 uint g [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]]) {
    threadgroup T v[GROUP];
    T r = Op::template none<T>();
    uint at = g * GROUP * each + t;
    for (uint i = 0; i < each && at < n; ++i, at += GROUP) r = Op::of(r, in[at]);
    v[t] = r;
    for (uint s = GROUP / 2; s; s >>= 1) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (t < s) v[t] = Op::of(v[t], v[t + s]);
    }
    if (!t) out[g] = v[0];
}

struct Scan { uint n, inclusive, carried; };
/* carry[g]: everything before block g */
template <class T, class Op>
kernel void scan(device const T* in [[buffer(0)]], device T* out [[buffer(1)]], device const T* carry [[buffer(2)]], constant Scan& s [[buffer(3)]], constant T& start [[buffer(4)]],
                 uint g [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]]) {
    threadgroup T v[GROUP];
    const uint from = g * BLOCK + t * EACH;
    T mine[EACH], r = Op::template none<T>();
    for (uint i = 0; i < EACH; ++i) { mine[i] = from + i < s.n ? in[from + i] : Op::template none<T>(); r = Op::of(r, mine[i]); }
    v[t] = r;
    for (uint b = 1; b < GROUP; b <<= 1) {                          /* halves of 2b threads: the upper one adds the last of the lower one */
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (t & b) v[t] = Op::of(v[(t & ~(2 * b - 1)) | (b - 1)], v[t]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    r = s.carried ? Op::of(start, carry[g]) : start;
    if (t) r = Op::of(r, v[t - 1]);
    for (uint i = 0; i < EACH && from + i < s.n; ++i) {
        const T next = Op::of(r, mine[i]);
        out[from + i] = s.inclusive ? next : r;
        r = next;
    }
}
#define C2M_SUMS(T, OP, NAME)                                                               \
    template [[host_name("fold_" #T NAME)]] kernel decltype(fold<T, OP>) fold<T, OP>;       \
    template [[host_name("scan_" #T NAME)]] kernel decltype(scan<T, OP>) scan<T, OP>;
#define C2M_ALL(T) C2M_SUMS(T, Add, "_add") C2M_SUMS(T, Least, "_least") C2M_SUMS(T, Most, "_most")
C2M_ALL(int) C2M_ALL(uint) C2M_ALL(float) C2M_ALL(long) C2M_ALL(ulong)

/* radix sort, eight bits at a time from the low end; equal digits keep their order */
struct Sort { uint n, blocks, shift, mask, kind, down; };           /* kind 0: unsigned, 1: signed, 2: floating point */
template <class K> uint digit(K k, constant Sort& s) {
    const K top = K(1) << (sizeof(K) * 8 - 1);
    if (s.kind == 1) k ^= top;
    if (s.kind == 2) k = k == top ? top : k & top ? K(~k) : K(k ^ top);         /* -0 counts as 0 */
    const uint d = uint(k >> s.shift) & s.mask;
    return s.down ? s.mask - d : d;
}
template <class K>
kernel void sort_count(device const K* in [[buffer(0)]], device uint* counts [[buffer(1)]], constant Sort& s [[buffer(2)]],
                       uint g [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]]) {
    threadgroup atomic_uint h[GROUP];
    atomic_store_explicit(&h[t], 0, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint at = g * BLOCK + t;
    for (uint i = 0; i < EACH && at < s.n; ++i, at += GROUP) atomic_fetch_add_explicit(&h[digit(in[at], s)], 1, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    counts[t * s.blocks + g] = atomic_load_explicit(&h[t], memory_order_relaxed);
}
template <class K, class V>
kernel void sort_move(device const K* in [[buffer(0)]], device K* out [[buffer(1)]], device const V* vin [[buffer(2)]], device V* vout [[buffer(3)]], device const uint* places [[buffer(4)]],
                      constant Sort& s [[buffer(5)]], uint g [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]],
                      uint lane [[thread_index_in_simdgroup]], uint row [[simdgroup_index_in_threadgroup]]) {
    threadgroup atomic_uint h[GROUP / LANES][GROUP];                /* how many of each digit each SIMD-group has */
    for (uint r = 0; r < GROUP / LANES; ++r) atomic_store_explicit(&h[r][t], 0, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint from = g * BLOCK + row * LANES * EACH + lane;
    K key[EACH]; ushort rank[EACH]; uchar dig[EACH];
    for (uint i = 0; i < EACH; ++i) {
        const uint at = from + i * LANES;
        const bool real = at < s.n;
        key[i] = real ? in[at] : K(0);
        const uint d = real ? digit(key[i], s) : 0;
        uint same = uint(ulong(simd_vote::vote_t(simd_ballot(real))));              /* the lanes with this digit */
        for (uint b = 0; b < 8; ++b) {
            const bool bit = d >> b & 1;
            const uint ones = uint(ulong(simd_vote::vote_t(simd_ballot(bit))));
            same &= bit ? ones : ~ones;
        }
        const uint first = same ? ctz(same) : lane;
        uint before = 0;
        if (real && lane == first) before = atomic_fetch_add_explicit(&h[row][d], popcount(same), memory_order_relaxed);
        before = simd_shuffle(before, ushort(first));
        rank[i] = ushort(before + popcount(same & ((1u << lane) - 1)));
        dig[i] = uchar(d);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint sum = 0;
    for (uint r = 0; r < GROUP / LANES; ++r) {                      /* where each SIMD-group's share of digit t begins */
        const uint c = atomic_load_explicit(&h[r][t], memory_order_relaxed);
        atomic_store_explicit(&h[r][t], sum, memory_order_relaxed);
        sum += c;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = 0; i < EACH; ++i) {
        const uint at = from + i * LANES;
        if (at >= s.n) break;
        const uint d = dig[i], to = places[d * s.blocks + g] + atomic_load_explicit(&h[row][d], memory_order_relaxed) + rank[i];
        out[to] = key[i];
        if (sizeof(V) > 1) vout[to] = vin[at];
    }
}
#define C2M_KEYS(K, NAME)                                                                                   \
    template [[host_name("sort_count_" NAME)]] kernel decltype(sort_count<K>) sort_count<K>;                \
    template [[host_name("sort_move_" NAME "_0")]] kernel decltype(sort_move<K, uchar>) sort_move<K, uchar>;\
    template [[host_name("sort_move_" NAME "_4")]] kernel decltype(sort_move<K, uint>) sort_move<K, uint>;  \
    template [[host_name("sort_move_" NAME "_8")]] kernel decltype(sort_move<K, ulong>) sort_move<K, ulong>;
C2M_KEYS(uchar, "1") C2M_KEYS(ushort, "2") C2M_KEYS(uint, "4") C2M_KEYS(ulong, "8")
