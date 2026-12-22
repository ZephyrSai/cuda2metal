/* Host side of c2m_parallel.metal: sorting, sums and running sums on the GPU for Thrust and CUB. Part of cuda2metal (MIT License).
 * Each function returns false if the GPU cannot take this case or the CPU is quicker; the caller then does it on the CPU.
 * `cuda2metal check` always takes the CPU, so that kernels are compared with nothing but themselves. */
#pragma once
#include <limits>
#include <map>
#include <mutex>
#include <type_traits>
#include "cuda_runtime.h"
#ifdef C2M_PARSE
namespace c2m { namespace parallel {
extern size_t sort_from, sum_from, launched;
enum op { add, least, most };
template <class T> __host__ bool reduce(const T*, size_t, op, T*);
template <class T> __host__ bool scan(const T*, T*, size_t, op, T, bool);
template <class T> __host__ T nothing(op);
template <class K> __host__ bool sort(const K*, K*, size_t, bool, unsigned = 0, unsigned = 0);
template <class K, class V> __host__ bool sort(const K*, K*, const V*, V*, size_t, bool, unsigned = 0, unsigned = 0);
template <class K> __host__ unsigned long long bits_of(K, unsigned, unsigned);
}}
#else
namespace c2m { namespace parallel {
/* fewer elements than this stay on the CPU. Measured on an M4 Pro, where the GPU draws level at 16,000 and 256,000 */
inline size_t sort_from = 20000, sum_from = 500000;
inline size_t launched = 0;                                 /* how often the GPU took one */
enum op { add, least, most };
struct scan_t { unsigned n, inclusive, carried; };
struct sort_t { unsigned n, blocks, shift, mask, kind, down; };
inline unsigned lanes = 32;                                 /* the kernels count on SIMD-groups of this width */
static constexpr unsigned kGroup = 256, kBlock = 4096;

inline std::mutex& turn() { static std::mutex m; return m; }
/* working memory, kept for the next call unless it is much */
struct room_t { void* p; size_t size; };
inline room_t* rooms() { static room_t have[4]; return have; }
inline void* scratch(int which, size_t bytes) {
    room_t& h = rooms()[which];
    if (h.size < bytes) {
        if (h.p) cudaFree(h.p);
        h.p = nullptr; h.size = 0;
        if (cudaMalloc(&h.p, bytes) != cudaSuccess) return h.p = nullptr;
        h.size = bytes;
    }
    return h.p;
}
inline kernel& find(const std::string& name) {
    static std::map<std::string, kernel> all;
    auto it = all.find(name);
    if (it == all.end()) it = all.emplace(std::piecewise_construct, std::forward_as_tuple(name), std::forward_as_tuple("c2m_parallel", name)).first;
    return it->second;
}
/* asked before anything is touched: a Mac whose GPU cannot run one of these sorts on the CPU */
template <class... N> bool can(const N&... name) { return (find(name).fits(kGroup, lanes) && ...); }
template <class... A> void go(const std::string& name, unsigned groups, const A&... a) { find(name).dispatch(launch(dim3(groups), dim3(kGroup)), a...); }
inline bool visible(const void* p) { size_t off; return p && metal_buffer(p, &off) != nullptr; }
inline bool worth(size_t n, size_t from) {
#ifdef C2M_CHECK
    return false;
#else
    static const bool there = have_library("c2m_parallel");
    return n && n >= from && !(n >> 31) && there;
#endif
}
inline bool done() { ++launched; return cudaStreamSynchronize(0) == cudaSuccess; }
inline void tidy() {
    for (int i = 0; i < 4; ++i) if (rooms()[i].size > (size_t)64 << 20) { cudaFree(rooms()[i].p); rooms()[i] = room_t(); }
}


template <class T> std::string name_of_sum(op o) {
    typedef typename std::remove_cv<T>::type U;
    const char* t = std::is_same<U, float>::value ? "float" : !std::is_integral<U>::value || std::is_same<U, bool>::value ? "" : sizeof(U) == 4 ? (std::is_signed<U>::value ? "int" : "uint")
                  : sizeof(U) == 8 ? (std::is_signed<U>::value ? "long" : "ulong") : "";
    return *t ? std::string("_") + t + (o == add ? "_add" : o == least ? "_least" : "_most") : "";
}
inline unsigned groups_for(size_t n, size_t per) { return (unsigned)((n + per - 1) / per); }

/* one value for all of in[0..n) */
template <class T> bool reduce(const T* in, size_t n, op o, T* result) {
    const std::string name = name_of_sum<T>(o);
    if (name.empty() || !worth(n, sum_from) || !visible(in)) return false;
    std::lock_guard<std::mutex> lock(turn());
    if (!can("fold" + name)) return false;
    unsigned each = 16;
    while (each < 1024 && groups_for(n, (size_t)kGroup * each) > 1024) each *= 2;
    unsigned m = groups_for(n, (size_t)kGroup * each);
    T* t = (T*)scratch(0, (m + kBlock) * sizeof(T));
    if (!t) return false;
    go("fold" + name, m, in, t, (unsigned)n, each);
    for (T* from = t; m > 1;) {                             /* each round writes behind what it reads */
        T* to = from + m;
        const unsigned less = groups_for(m, kBlock);
        go("fold" + name, less, (const T*)from, to, m, 16u);
        from = t = to; m = less;
    }
    if (!done()) return false;
    *result = *t;
    return true;
}

/* totals of the blocks, scanned: called with `level` levels below it */
template <class T> bool scan_steps(const std::string& name, const T* in, T* out, unsigned n, T start, bool inclusive, T none, T* room) {
    const unsigned blocks = groups_for(n, kBlock);
    if (blocks > 1) {
        go("fold" + name, blocks, in, room, n, 16u);
        if (!scan_steps<T>(name, room, room, blocks, none, false, none, room + blocks)) return false;
    }
    go("scan" + name, blocks, in, out, (const T*)room, scan_t{n, inclusive, blocks > 1}, start);
    return true;
}
template <class T> T nothing(op o) {
    typedef std::numeric_limits<T> l;
    return o == add ? T(0) : o == least ? (l::has_infinity ? l::infinity() : l::max()) : l::has_infinity ? (T)-l::infinity() : l::lowest();
}
inline size_t room_for(size_t n) { size_t r = 1; do { n = (n + kBlock - 1) / kBlock; r += n; } while (n > 1); return r; }
template <class T> bool scan(const T* in, T* out, size_t n, op o, T start, bool inclusive) {
    const std::string name = name_of_sum<T>(o);
    if (name.empty() || !worth(n, sum_from) || !visible(in) || !visible(out)) return false;
    std::lock_guard<std::mutex> lock(turn());
    if (!can("fold" + name, "scan" + name)) return false;
    T* room = (T*)scratch(0, room_for(n) * sizeof(T));
    return room && scan_steps<T>(name, in, out, (unsigned)n, start, inclusive, nothing<T>(o), room) && done();
}

/* keys and, if there are any, values of 4 or 8 bytes; in and out may be the same. Equal keys keep their order */
inline bool sort_bits(const void* in, void* out, const void* vin, void* vout, size_t n, unsigned key_size, unsigned kind, unsigned value_size, bool down, unsigned from, unsigned to) {
    if (!worth(n, sort_from) || !visible(in) || !visible(out) || (value_size && (!visible(vin) || !visible(vout)))) return false;
    std::lock_guard<std::mutex> lock(turn());
    const std::string size = std::to_string(key_size), move = "sort_move_" + size + "_" + std::to_string(value_size);
    if (!can("sort_count_" + size, move, std::string("fold_uint_add"), std::string("scan_uint_add"))) return false;
    const unsigned passes = (to - from + 7) / 8, blocks = groups_for(n, kBlock);
    const size_t counters = (size_t)blocks * 256;
    unsigned* counts = (unsigned*)scratch(1, counters * 4);
    unsigned* room = (unsigned*)scratch(0, room_for(counters) * 4);
    const bool same = in == out, spare = passes > 1 || same;
    void *k2 = spare ? scratch(2, n * key_size) : nullptr, *v2 = spare && value_size ? scratch(3, n * value_size) : nullptr;
    if (!counts || !room || (spare && (!k2 || (value_size && !v2))) || !passes) return false;
    const void *k = in, *v = value_size ? vin : in;
    for (unsigned p = 0; p < passes; ++p) {
        const unsigned shift = from + 8 * p, bits = to - shift < 8 ? to - shift : 8;
        const sort_t s = {(unsigned)n, blocks, shift, (1u << bits) - 1, kind, down};
        const bool last = same ? (p & 1) : !((passes - 1 - p) & 1);     /* taking turns, so that the end is in `out` */
        void *kt = last ? out : k2, *vt = value_size ? (last ? vout : v2) : kt;
        go("sort_count_" + size, blocks, k, counts, s);
        if (!scan_steps<unsigned>("_uint_add", counts, counts, (unsigned)counters, 0u, false, 0u, room)) return false;
        go(move, blocks, k, kt, v, vt, (const unsigned*)counts, s);
        k = kt; v = vt;
    }
    const bool ok = done();
    if (ok && k != out) { memcpy(out, k, n * key_size); if (value_size) memcpy(vout, v, n * value_size); }
    tidy();
    return ok;
}
template <class K> struct key {
    static const bool ok = std::is_arithmetic<K>::value && !std::is_same<K, bool>::value && sizeof(K) <= 8;
    static const unsigned kind = std::is_floating_point<K>::value ? 2 : std::is_signed<K>::value ? 1 : 0, bits = sizeof(K) * 8;
};
template <class K> bool sort(const K* in, K* out, size_t n, bool down, unsigned from = 0, unsigned to = key<K>::bits) {
    if constexpr (key<K>::ok) return sort_bits(in, out, nullptr, nullptr, n, sizeof(K), key<K>::kind, 0, down, from, to);
    else return false;
}
template <class K, class V> bool sort(const K* in, K* out, const V* vin, V* vout, size_t n, bool down, unsigned from = 0, unsigned to = key<K>::bits) {
    if constexpr (key<K>::ok && std::is_trivially_copyable<V>::value) {
        if constexpr (sizeof(V) == 4 || sizeof(V) == 8) return sort_bits(in, out, vin, vout, n, sizeof(K), key<K>::kind, sizeof(V), down, from, to);
        if (!worth(n, sort_from) || !visible(in) || !visible(out)) return false;
        unsigned* at;                                       /* other sizes: sort the positions, then fetch the values */
        if (cudaMalloc(&at, n * 4) != cudaSuccess) return false;
        for (size_t i = 0; i < n; ++i) at[i] = (unsigned)i;
        const bool ok = sort_bits(in, out, at, at, n, sizeof(K), key<K>::kind, 4, down, from, to);
        if (ok) { V* t = (V*)::malloc(n * sizeof(V)); for (size_t i = 0; i < n; ++i) memcpy((void*)&t[i], (const void*)&vin[at[i]], sizeof(V)); memcpy((void*)vout, (const void*)t, n * sizeof(V)); ::free(t); }
        cudaFree(at);
        return ok;
    } else return false;
}
/* the value of the bits a radix sort looks at, for the CPU */
template <class K> unsigned long long bits_of(K k, unsigned from, unsigned to) {
    unsigned long long b = 0; memcpy(&b, &k, sizeof(K));
    const unsigned size = sizeof(K) * 8; const unsigned long long top = 1ull << (size - 1), all = size == 64 ? ~0ull : (1ull << size) - 1;
    if (key<K>::kind == 1) b ^= top;
    if (key<K>::kind == 2) b = b == top ? top : b & top ? ~b & all : b ^ top;
    b >>= from;
    return to - from >= 64 ? b : b & ((1ull << (to - from)) - 1);
}
}}
#endif
