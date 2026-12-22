// cooperative groups: tiles, groups of the lanes that are awake, and groups made from labels, against lists of threads kept on the CPU
#include <cooperative_groups.h>
#include "check.h"
namespace cg = cooperative_groups;
#define KINDS 7
#define FACTS 20

template <class G> __device__ void facts(const G& g, int v, int* out, int at, int step) {
    int k = 0, same = 0;
#define PUT(x) out[at + (k++) * step] = (int)(x)
    PUT(g.size()); PUT(g.num_threads()); PUT(g.thread_rank()); PUT(g.shfl(v, g.size() - 1)); PUT(g.shfl_down(v, 1)); PUT(g.shfl_up(v, 2)); PUT(g.ballot(v & 1)); PUT(g.any(v == 7)); PUT(g.all(v >= 3));
    PUT(g.match_any(v & 3)); PUT(g.match_all(v & 64, &same)); PUT(same); PUT(cg::broadcast(g, v, 0)); PUT(cg::reduce(g, v, cg::plus<int>())); PUT(cg::reduce(g, v, cg::less<int>())); PUT(cg::reduce(g, v, cg::bit_xor<int>()));
    PUT(cg::inclusive_scan(g, v, cg::greater<int>())); PUT(cg::exclusive_scan(g, v, cg::plus<int>())); PUT(cg::exclusive_scan(g, v, cg::less<int>())); PUT(cg::exclusive_scan(g, v, cg::plus<int>(), 1000));
#undef PUT
    cg::sync(g);
}
__global__ void everything(const int* in, int* out, int n) {
    auto block = cg::this_thread_block();
    const int me = block.group_index().x * block.size() + block.thread_rank(), v = in[me];
    auto t16 = cg::tiled_partition<16>(block);
    auto warp = cg::tiled_partition<32>(block);
    auto t4 = cg::tiled_partition<4>(warp);
    facts(t16, v, out + 0 * FACTS * n, me, n);
    facts(t4, v, out + 1 * FACTS * n, me, n);
    if (v % 3 == 0) {
        cg::coalesced_group awake = cg::coalesced_threads();
        facts(awake, v, out + 2 * FACTS * n, me, n);
        cg::coalesced_group few = cg::tiled_partition(awake, 3);
        facts(few, v, out + 3 * FACTS * n, me, n);
        facts(cg::binary_partition(awake, v % 2 == 0), v, out + 4 * FACTS * n, me, n);
    }
    facts(cg::labeled_partition(warp, v % 5), v, out + 5 * FACTS * n, me, n);
    facts(cg::labeled_partition(t16, v % 2), v, out + 6 * FACTS * n, me, n);
}
// the common type of all groups
__device__ int about(cg::thread_group g) { g.sync(); return g.size() * 1000 + g.thread_rank(); }
__global__ void places(int* out, int n) {
    auto grid = cg::this_grid();
    auto block = cg::this_thread_block();
    int me = (int)grid.thread_rank(), k = 0;
#define PUT(x) out[(k++) * n + me] = (int)(x)
    PUT(grid.size()); PUT(grid.num_blocks()); PUT(grid.block_rank()); PUT(grid.block_index().y); PUT(grid.dim_blocks().x); PUT(grid.is_valid()); PUT(block.group_index().x); PUT(block.thread_index().y); PUT(block.dim_threads().x);
    auto t8 = cg::tiled_partition<8>(block);
    auto t2 = cg::tiled_partition<2>(t8);
    PUT(t8.meta_group_rank()); PUT(t8.meta_group_size()); PUT(t2.meta_group_rank()); PUT(t2.meta_group_size());
    PUT(about(block)); PUT(about(t8)); PUT(about(cg::tiled_partition(block, 16)));
    auto all = cg::coalesced_threads(); auto part = cg::tiled_partition(all, 8);
    PUT(all.meta_group_rank()); PUT(all.meta_group_size()); PUT(part.meta_group_rank()); PUT(part.meta_group_size());
    __shared__ int box[128];
    box[block.thread_rank()] = me;
    auto token = block.barrier_arrive();
    int own = me * 2;
    block.barrier_wait(std::move(token));
    PUT(box[(block.thread_rank() + 40) % block.size()] + own);
}
static std::vector<int> expect(const std::vector<int>& who, const std::vector<int>& in, int me) {      // who: the threads of the group, in order
    const int size = who.size(), v = in[me]; int rank = 0; while (who[rank] != me) ++rank;
    int odd = 0, any = 0, all = 1, like = 0, same = 1, sum = 0, low = INT_MAX, mix = 0, high = INT_MIN, before = 0, least = INT_MAX;
    for (int k = 0; k < size; ++k) { const int o = in[who[k]]; odd |= (o & 1) << k; any |= o == 7; all &= o >= 3; like |= ((o & 3) == (v & 3)) << k; same &= (o & 64) == (in[who[0]] & 64); sum += o; low = std::min(low, o); mix ^= o; if (k <= rank) high = std::max(high, o); if (k < rank) { before += o; least = std::min(least, o); } }
    return {size, size, rank, in[who[size - 1]], rank + 1 < size ? in[who[rank + 1]] : v, rank >= 2 ? in[who[rank - 2]] : v, odd, any, all, like, same ? (int)((1ull << size) - 1) : 0, same, in[who[0]], sum, low, mix, high, before, least, 1000 + before};
}
int main() {
    const int blocks = 3, size = 96, n = blocks * size;
    std::vector<int> in(n);
    for (int i = 0; i < n; ++i) in[i] = i < 32 ? 9 : (i * 37 + i / 7) % 101;
    int *di = to_gpu(in), *out = gpu<int>(KINDS * FACTS * n);
    everything<<<blocks, size>>>(di, out, n);
    std::vector<int> o = to_cpu(out, KINDS * FACTS * n);
    OK(cudaGetLastError());
    for (int i = 0; i < n; ++i) {
        std::vector<int> who[KINDS], warp, awake;
        for (int j = i & ~31; j < (i & ~31) + 32; ++j) { warp.push_back(j); if (in[j] % 3 == 0) awake.push_back(j); }
        for (int j : warp) { if (j / 16 == i / 16) who[0].push_back(j); if (j / 4 == i / 4) who[1].push_back(j); if (in[j] % 5 == in[i] % 5) who[5].push_back(j); if (j / 16 == i / 16 && in[j] % 2 == in[i] % 2) who[6].push_back(j); }
        if (in[i] % 3 == 0) { who[2] = awake; int r = 0; while (awake[r] != i) ++r; for (int k = 0; k < (int)awake.size(); ++k) { if (k / 3 == r / 3) who[3].push_back(awake[k]); if (in[awake[k]] % 2 == in[i] % 2) who[4].push_back(awake[k]); } }
        for (int g = 0; g < KINDS; ++g) {
            if (who[g].empty()) continue;
            const std::vector<int> want = expect(who[g], in, i);
            for (int k = 0; k < FACTS; ++k) CHECK(o[(g * FACTS + k) * n + i] == want[k], "group %d, fact %d, thread %d: %d, expected %d", g, k, i, o[(g * FACTS + k) * n + i], want[k]);
        }
    }
    const dim3 grid(2, 3), block(32, 2);
    const int m = 2 * 3 * 64, np = 21;
    int* dp = gpu<int>(np * m);
    places<<<grid, block>>>(dp, m);
    std::vector<int> p = to_cpu(dp, np * m);
    OK(cudaGetLastError());
    for (int i = 0; i < m; ++i) {
        const int b = i / 64, r = i % 64, lane = r % 32;
        const int want[np] = {m, 6, b, b / 2, 2, 1, b % 2, r / 32, 32, r / 8, 8, r % 8 / 2, 4, 64000 + r, 8000 + r % 8, 16000 + r % 16, 0, 1, lane / 8, 4, b * 64 + (r + 40) % 64 + i * 2};
        for (int k = 0; k < np; ++k) CHECK(p[k * m + i] == want[k], "place %d, thread %d: %d, expected %d", k, i, p[k * m + i], want[k]);
    }
    return finish();
}
