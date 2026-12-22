// sorting, sums and running sums of Thrust and CUB on the GPU, against the standard library on the CPU
#include <cuda_runtime.h>
#include <thrust/device_vector.h>
#include <thrust/host_vector.h>
#include <thrust/reduce.h>
#include <thrust/scan.h>
#include <thrust/sort.h>
#include <cub/cub.cuh>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <numeric>
#include <vector>
static int g_failures = 0;
#define CHECK(cond, ...) do { if (!(cond)) { if (g_failures++ < 20) { printf("FAIL line %d: ", __LINE__); printf(__VA_ARGS__); printf("\n"); } } } while (0)

static unsigned long long seed = 1;
static unsigned long long next() { seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17; return seed; }
template <class K> static K random_key(int few) { const unsigned long long r = next(); K k; memcpy(&k, &r, sizeof k); return few ? (K)(r % 7) : k; }
template <> float random_key<float>(int few) { return few ? (float)((int)(next() % 9) - 4) * 0.5f : ldexpf((float)((long long)next() >> 40), (int)(next() % 40) - 20); }
template <> double random_key<double>(int few) { return few ? (double)((int)(next() % 9) - 4) : ldexp((double)((long long)next() >> 12), (int)(next() % 400) - 200); }

template <class K> static void sorting(const char* name, size_t n) {
    for (int few = 0; few < 2; ++few) {
        std::vector<K> h(n); for (auto& k : h) k = random_key<K>(few);
        if (std::is_floating_point<K>::value && n > 3) { h[1] = (K)0.0; h[n / 2] = (K)-0.0; }
        thrust::device_vector<K> d(h.begin(), h.end());
        thrust::sort(d.begin(), d.end());
        std::vector<K> w(h); std::sort(w.begin(), w.end());
        thrust::host_vector<K> r(d);
        CHECK(std::equal(w.begin(), w.end(), r.begin()), "%s x %zu, few %d", name, n, few);

        // with values: equal keys keep their order, so the result is the only right one
        std::vector<int> at(n); std::iota(at.begin(), at.end(), 0);
        thrust::device_vector<K> k(h.begin(), h.end()); thrust::device_vector<int> v(at.begin(), at.end());
        thrust::stable_sort_by_key(k.begin(), k.end(), v.begin(), thrust::greater<K>());
        std::stable_sort(at.begin(), at.end(), [&](int a, int b) { return h[a] > h[b]; });
        thrust::host_vector<int> rv(v); thrust::host_vector<K> rk(k); size_t bad = 0;
        for (size_t i = 0; i < n; ++i) bad += rv[i] != at[i] || !(rk[i] == h[at[i]]);
        CHECK(!bad, "%s x %zu, few %d: %zu pairs wrong", name, n, few, bad);
    }
}
struct Wide { double a; int b; };
template <class T> static bool near(T a, T b, double scale) { return std::is_floating_point<T>::value ? std::fabs((double)a - (double)b) <= 1e-5 * scale : a == b; }
template <class T> static void sums(const char* name, size_t n) {
    std::vector<T> h(n); double scale = 1; for (auto& x : h) { x = (T)((int)(next() % 2001) - 1000); scale += std::fabs((double)x); }
    thrust::device_vector<T> d(h.begin(), h.end()), o(n);
    CHECK(near(thrust::reduce(d.begin(), d.end()), std::accumulate(h.begin(), h.end(), T(0)), scale), "%s sum of %zu", name, n);
    CHECK(near(thrust::reduce(d.begin(), d.end(), T(5)), std::accumulate(h.begin(), h.end(), T(5)), scale), "%s sum of %zu from 5", name, n);
    CHECK(thrust::reduce(d.begin(), d.end(), T(3), thrust::maximum<T>()) == std::accumulate(h.begin(), h.end(), T(3), [](T a, T b) { return std::max(a, b); }), "%s maximum of %zu", name, n);
    CHECK(thrust::reduce(d.begin(), d.end(), T(3), thrust::minimum<T>()) == std::accumulate(h.begin(), h.end(), T(3), [](T a, T b) { return std::min(a, b); }), "%s minimum of %zu", name, n);
    for (int kind = 0; kind < 4; ++kind) {
        std::vector<T> w(n); T r = kind == 1 ? T(7) : T(0); size_t bad = 0;
        if (kind == 0) { thrust::inclusive_scan(d.begin(), d.end(), o.begin()); for (size_t i = 0; i < n; ++i) w[i] = r = r + h[i]; }
        if (kind == 1) { thrust::exclusive_scan(d.begin(), d.end(), o.begin(), T(7)); for (size_t i = 0; i < n; ++i) { w[i] = r; r = r + h[i]; } }
        if (kind == 2) { thrust::inclusive_scan(d.begin(), d.end(), o.begin(), thrust::maximum<T>()); for (size_t i = 0; i < n; ++i) w[i] = r = i ? std::max(r, h[i]) : h[i]; }
        if (kind == 3) { thrust::exclusive_scan(d.begin(), d.end(), d.begin()); for (size_t i = 0; i < n; ++i) { w[i] = r; r = r + h[i]; } }      // in place
        thrust::host_vector<T> g(kind == 3 ? d : o);
        for (size_t i = 0; i < n; ++i) bad += !near(g[i], w[i], scale);
        CHECK(!bad, "%s scan %d of %zu: %zu wrong", name, kind, n, bad);
    }
}
static void cub_calls(int n) {
    std::vector<unsigned> h(n); for (auto& x : h) x = (unsigned)next();
    unsigned *a, *b, *va, *vb; cudaMalloc(&a, 4 * n); cudaMalloc(&b, 4 * n); cudaMalloc(&va, 4 * n); cudaMalloc(&vb, 4 * n);
    cudaMemcpy(a, h.data(), 4 * n, cudaMemcpyHostToDevice); std::vector<unsigned> id(n); std::iota(id.begin(), id.end(), 0u); cudaMemcpy(va, id.data(), 4 * n, cudaMemcpyHostToDevice);
    size_t bytes = 0; cub::DeviceRadixSort::SortPairs(nullptr, bytes, a, b, va, vb, n, 4, 17); void* temp; cudaMalloc(&temp, bytes);
    CHECK(cub::DeviceRadixSort::SortPairs(temp, bytes, a, b, va, vb, n, 4, 17) == cudaSuccess, "sort");       // by thirteen of the bits
    std::vector<unsigned> r(n), rv(n), keep(n); cudaMemcpy(r.data(), b, 4 * n, cudaMemcpyDeviceToHost); cudaMemcpy(rv.data(), vb, 4 * n, cudaMemcpyDeviceToHost); cudaMemcpy(keep.data(), a, 4 * n, cudaMemcpyDeviceToHost);
    std::stable_sort(id.begin(), id.end(), [&](unsigned x, unsigned y) { return (h[x] >> 4 & 0x1fff) < (h[y] >> 4 & 0x1fff); }); size_t bad = 0;
    for (int i = 0; i < n; ++i) bad += rv[i] != id[i] || r[i] != h[id[i]]; CHECK(!bad, "sort by some bits: %zu of %d wrong", bad, n); CHECK(keep == h, "the input was changed");
    cub::DoubleBuffer<unsigned> two(a, b); cub::DeviceRadixSort::SortKeysDescending(temp, bytes, two, n); cudaMemcpy(r.data(), two.Current(), 4 * n, cudaMemcpyDeviceToHost);
    std::vector<unsigned> w(h); std::sort(w.begin(), w.end(), std::greater<unsigned>()); CHECK(r == w, "descending");
    cudaMemcpy(a, h.data(), 4 * n, cudaMemcpyHostToDevice);
    unsigned* one; cudaMalloc(&one, 4); unsigned got; cub::DeviceReduce::Sum(temp, bytes, a, one, n); cudaMemcpy(&got, one, 4, cudaMemcpyDeviceToHost); CHECK(got == std::accumulate(h.begin(), h.end(), 0u), "sum");
    cub::DeviceReduce::Max(temp, bytes, a, one, n); cudaMemcpy(&got, one, 4, cudaMemcpyDeviceToHost); CHECK(got == *std::max_element(h.begin(), h.end()), "max");
    cub::DeviceReduce::Min(temp, bytes, a, one, n); cudaMemcpy(&got, one, 4, cudaMemcpyDeviceToHost); CHECK(got == *std::min_element(h.begin(), h.end()), "min");
    cub::DeviceScan::ExclusiveSum(temp, bytes, a, b, n); cudaMemcpy(r.data(), b, 4 * n, cudaMemcpyDeviceToHost); unsigned s = 0; bad = 0; for (int i = 0; i < n; ++i) { bad += r[i] != s; s += h[i]; } CHECK(!bad, "running sum: %zu wrong", bad);
    cudaFree(a); cudaFree(b); cudaFree(va); cudaFree(vb); cudaFree(temp); cudaFree(one);
}

int main() {
    c2m::parallel::sort_from = c2m::parallel::sum_from = 0;             // small ones too, so that they are tried
    const size_t before = c2m::parallel::launched;
    for (size_t n : {1, 2, 31, 256, 4095, 4096, 4097, 70001}) {
        sorting<int>("int", n); sorting<unsigned>("unsigned", n); sorting<float>("float", n);
        sums<int>("int", n); sums<float>("float", n);
    }
    for (size_t n : {3, 5000}) { sorting<signed char>("char", n); sorting<unsigned short>("ushort", n); sorting<long long>("long long", n); sorting<double>("double", n); sums<unsigned>("unsigned", n); sums<long long>("long long", n); cub_calls((int)n); }
    // values that are neither four nor eight bytes long
    thrust::device_vector<int> k(3000); thrust::device_vector<Wide> v(3000); for (int i = 0; i < 3000; ++i) { k[i] = (i * 7919) % 3000; v[i] = {k[i] * 0.5, k[i]}; }
    thrust::sort_by_key(k.begin(), k.end(), v.begin()); int bad = 0; for (int i = 0; i < 3000; ++i) bad += k[i] != i || v[i].b != i || v[i].a != i * 0.5; CHECK(!bad, "%d structs wrong", bad);
    // an order and a sum over another type than the elements': 2.7 and 2.1 are equal as int, and keep their order
    {
        std::vector<float> h(5000); for (size_t i = 0; i < h.size(); ++i) h[i] = (float)(next() % 4000) * 0.01f;
        thrust::device_vector<float> d(h.begin(), h.end()); thrust::stable_sort(d.begin(), d.end(), thrust::less<int>());
        std::vector<float> w(h); std::stable_sort(w.begin(), w.end(), [](int a, int b) { return a < b; });
        thrust::host_vector<float> r(d); CHECK(std::equal(w.begin(), w.end(), r.begin()), "floats in the order of int");
        thrust::device_vector<float> e(h.begin(), h.end()); float sum = 0; for (float x : h) sum = (float)((int)sum + (int)x);
        CHECK(thrust::reduce(e.begin(), e.end(), 0.0f, thrust::plus<int>()) == sum, "floats added as int");
    }
    // many: the totals need another level, and the limits are the usual ones
    c2m::parallel::sort_from = c2m::parallel::sum_from = 1000;
    sorting<int>("int", 2100000); sums<float>("float", 2100000); sums<int>("int", 17000001);
    CHECK(cudaGetLastError() == cudaSuccess, "launches");
#ifndef C2M_CHECK
    CHECK(c2m::parallel::launched > before, "nothing ran on the GPU");
#endif
#if !defined(C2M_CHECK) && !defined(C2M_PARSE)
    // a GPU that cannot run one of the kernels: found out before anything is touched, no error left behind, and the CPU does it
    {
        c2m::kernel missing("c2m_parallel", "no_such_kernel"), there("c2m_parallel", "sort_move_4_0");
        CHECK(!missing.fits(256, 32), "a kernel that is not there"); CHECK(there.fits(256, 32), "a kernel that is"); CHECK(!there.fits(5000, 32) && !there.fits(256, 64), "too much to ask");
        std::vector<int> h(5000); for (auto& x : h) x = (int)next();
        thrust::device_vector<int> d(h.begin(), h.end()); const size_t so_far = c2m::parallel::launched;
        c2m::parallel::lanes = 64; thrust::sort(d.begin(), d.end()); c2m::parallel::lanes = 32;
        std::sort(h.begin(), h.end()); thrust::host_vector<int> r(d);
        CHECK(std::equal(h.begin(), h.end(), r.begin()) && c2m::parallel::launched == so_far, "sorted by the CPU instead");
        CHECK(cudaGetLastError() == cudaSuccess, "an error was left behind");
    }
#endif
    printf(g_failures ? "FAIL (%d)\n" : "PASS\n", g_failures); return g_failures != 0;
}
