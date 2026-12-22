// cuda::atomic and cuda::atomic_ref, in GPU memory, in shared memory and inside structs
#include <cuda_runtime.h>
#include <cuda/atomic>
#include <cuda/std/atomic>
#include "check.h"
struct Counter { int before; cuda::atomic<int> hits; cuda::atomic<float, cuda::thread_scope_device> total; };

__global__ void through_refs(int* bins, unsigned* tickets, unsigned* next, float* sum, unsigned long long* big, unsigned long long* top, unsigned* masks, const int* in, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    cuda::atomic_ref<int, cuda::thread_scope_device> bin(bins[in[i] & 15]);
    bin.fetch_add(1, cuda::memory_order_relaxed);
    cuda::atomic_ref<unsigned> ticket(*next);
    tickets[i] = ticket.fetch_add(1);                            // everyone gets a number of their own
    cuda::atomic_ref<float> total(sum[0]);
    total.fetch_add(0.5f, cuda::std::memory_order_relaxed);

    cuda::atomic_ref<float> least(sum[1]), most(sum[2]);
    least.fetch_min((float)in[i], cuda::memory_order_relaxed);
    most.fetch_max((float)in[i], cuda::memory_order_relaxed);
    cuda::atomic_ref<unsigned long long, cuda::thread_scope_device> wide(*big);
    wide.fetch_add(3000000000ull + i, cuda::memory_order_relaxed);        // 64 bits: fine as long as nobody wants the old value
    wide += 1;
    cuda::atomic_ref<unsigned long long, cuda::thread_scope_device> highest(*top);
    highest.fetch_max((unsigned long long)in[i] << 32, cuda::memory_order_relaxed);
    cuda::atomic_ref<unsigned> a(masks[0]), o(masks[1]), x(masks[2]), once(masks[3]);
    a.fetch_and(~(1u << (i & 7)), cuda::memory_order_acq_rel); o |= 1u << (i & 31); x ^= (unsigned)i;
    unsigned expected = 0;
    if (once.compare_exchange_strong(expected, (unsigned)i + 1, cuda::memory_order_acq_rel, cuda::memory_order_acquire)) ++cuda::atomic_ref<unsigned>(masks[4]);
    else if (expected == 0) masks[5] = 1;                        // a lost race must say what it found
}
__global__ void in_shared(int* out, const int* in, int n) {
    __shared__ int count[8];
    __shared__ float low;
    if (threadIdx.x < 8) count[threadIdx.x] = 0;
    if (threadIdx.x == 0) low = 1e9f;
    __syncthreads();
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    cuda::atomic_ref<int, cuda::thread_scope_block> c(count[in[i] & 7]);
    int old = c.fetch_add(2, cuda::memory_order_relaxed);
    c.fetch_sub(1, cuda::memory_order_relaxed);
    cuda::atomic_ref<float, cuda::thread_scope_block>(low).fetch_min((float)in[i], cuda::memory_order_relaxed);
    __syncthreads();
    if (threadIdx.x < 8) out[blockIdx.x * 16 + threadIdx.x] = count[threadIdx.x];
    if (threadIdx.x == 8) out[blockIdx.x * 16 + 8] = (int)low;
    if (old < 0) out[blockIdx.x * 16 + 9] = -1;
}
// a sum by compare and swap, with a limit so that it always ends
__device__ bool add_by_swap(cuda::atomic<int>& a, int v) {
    int seen = a.load(cuda::memory_order_relaxed);
    for (int tries = 0; tries < 100000; ++tries) if (a.compare_exchange_weak(seen, seen + v, cuda::memory_order_relaxed)) return true;
    return false;
}
__global__ void in_structs(Counter* c, cuda::atomic<int>* swapped, int* failed) {
    c[threadIdx.x & 1].hits++;
    c[threadIdx.x & 1].total += 0.25f;
    if (!add_by_swap(*swapped, threadIdx.x)) *failed = 1;
}
// a message passed in the way memory orders are made for: whoever sees the flag must see the data
__global__ void hand_over(int* data, int* flag, int* got) {
    if (blockIdx.x == 0) {
        if (threadIdx.x) return;
        data[0] = 42;
        cuda::atomic_ref<int, cuda::thread_scope_device>(*flag).store(1, cuda::memory_order_release);
    } else {
        int ready = cuda::atomic_ref<int, cuda::thread_scope_device>(*flag).load(cuda::memory_order_acquire);
        cuda::atomic_thread_fence(cuda::memory_order_seq_cst, cuda::thread_scope_device);
        got[(blockIdx.x - 1) * blockDim.x + threadIdx.x] = ready ? data[0] : -1;
    }
}
int main() {
    const int n = 1000;
    std::vector<int> in(n); for (int i = 0; i < n; ++i) in[i] = (i * 7919) % 1009;
    int* bins = gpu<int>(16); unsigned* tickets = gpu<unsigned>(n); unsigned* next = gpu<unsigned>(1);
    float sums[3] = {0, 1e9f, -1}; unsigned masks[6] = {255, 0, 0, 0, 0, 0}; unsigned long long zero = 0;
    float* sum = to_gpu(std::vector<float>(sums, sums + 3)); unsigned* m = to_gpu(std::vector<unsigned>(masks, masks + 6));
    unsigned long long* big = to_gpu(std::vector<unsigned long long>(1, zero)); unsigned long long* top = to_gpu(std::vector<unsigned long long>(1, zero));
    through_refs<<<8, 128>>>(bins, tickets, next, sum, big, top, m, to_gpu(in), n);
    OK(cudaGetLastError());
    std::vector<int> want(16); unsigned long long wide = 0, high = 0; unsigned x = 0; int least = 1 << 30, most = 0;
    for (int i = 0; i < n; ++i) { want[in[i] & 15]++; wide += 3000000001ull + i; high = std::max(high, (unsigned long long)in[i] << 32); x ^= i; least = std::min(least, in[i]); most = std::max(most, in[i]); }
    std::vector<int> b = to_cpu(bins, 16); for (int i = 0; i < 16; ++i) CHECK(b[i] == want[i], "bin %d: %d, expected %d", i, b[i], want[i]);
    std::vector<unsigned> t = to_cpu(tickets, n), k = to_cpu(m, 6); std::sort(t.begin(), t.end());
    for (int i = 0; i < n; ++i) CHECK(t[i] == (unsigned)i, "ticket %d: %u", i, t[i]);
    CHECK(to_cpu(next, 1)[0] == (unsigned)n, "%u tickets", to_cpu(next, 1)[0]);
    std::vector<float> f = to_cpu(sum, 3); CHECK(f[1] == least && f[2] == most, "least %g of %d, most %g of %d", f[1], least, f[2], most);
    CHECK(to_cpu(big, 1)[0] == wide, "64-bit sum %llu, expected %llu", to_cpu(big, 1)[0], wide); CHECK(to_cpu(top, 1)[0] == high, "64-bit max %llu, expected %llu", to_cpu(top, 1)[0], high);
    CHECK(k[0] == 0 && k[1] == ~0u && k[2] == x && k[3] >= 1 && k[3] <= (unsigned)n && k[4] == 1 && k[5] == 0, "masks %x %x %x %u %u %u", k[0], k[1], k[2], k[3], k[4], k[5]);

    int* out = gpu<int>(16 * 4); in_shared<<<4, 64>>>(out, to_gpu(in), n);
    std::vector<int> o = to_cpu(out, 64);
    for (int g = 0; g < 4; ++g) {
        int count[8] = {0}, low = 1 << 30; for (int i = 0; i < 64; ++i) { count[in[g * 64 + i] & 7]++; low = std::min(low, in[g * 64 + i]); }
        for (int i = 0; i < 8; ++i) CHECK(o[g * 16 + i] == count[i], "block %d, count %d: %d, expected %d", g, i, o[g * 16 + i], count[i]);
        CHECK(o[g * 16 + 8] == low && o[g * 16 + 9] == 0, "block %d: lowest %d, expected %d", g, o[g * 16 + 8], low);
    }
    Counter* c = gpu<Counter>(2); cuda::atomic<int>* s = gpu<cuda::atomic<int> >(1); int* failed = gpu<int>(1);
    in_structs<<<4, 64>>>(c, s, failed);
    std::vector<Counter> d = to_cpu(c, 2); OK(cudaGetLastError());
    for (int i = 0; i < 2; ++i) CHECK(d[i].before == 0 && d[i].hits.load() == 128 && d[i].total.load() == 32.0f, "counter %d: %d, %g", i, d[i].hits.load(), d[i].total.load());
    CHECK(to_cpu(s, 1)[0].load() == 4 * 2016 && to_cpu(failed, 1)[0] == 0, "by swapping: %d", to_cpu(s, 1)[0].load());

    int* data = gpu<int>(1); int* flag = gpu<int>(1); int* got = gpu<int>(7 * 32);
    hand_over<<<8, 32>>>(data, flag, got);
    std::vector<int> seen = to_cpu(got, 7 * 32); for (int v : seen) CHECK(v == 42 || v == -1, "saw the flag but not the data: %d", v);

    cuda::atomic<int> h(5); int e = 4;                           // and on the host
    CHECK(h.fetch_add(3) == 5 && h.load() == 8 && !h.compare_exchange_strong(e, 1) && e == 8 && h.compare_exchange_strong(e, 1) && h == 1 && h.exchange(9) == 1 && ++h == 10 && h-- == 10, "host: %d %d", h.load(), e);
    return finish();
}
