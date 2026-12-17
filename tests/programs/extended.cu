// things Metal does not have, done another way: votes at barriers, more than 31 arguments, pointers to pointers,
// base classes, cooperative groups
#include <cooperative_groups.h>
#include <cooperative_groups/reduce.h>
#include <cooperative_groups/scan.h>
#include <cuda_runtime.h>
#include "check.h"
namespace cg = cooperative_groups;
typedef unsigned long long u64;

__device__ int vote_helper(int x) { return __syncthreads_count(x); }
__global__ void votes(int* out) { int i = threadIdx.x, b = blockIdx.x; int n = vote_helper(i % 3 == b % 3); int every = __syncthreads_and(i >= 0), none = __syncthreads_and(i > 0), some = __syncthreads_or(i == 5 && b == 2); if (i == 0) out[b] = n * 1000 + every * 100 + none * 10 + some; }

__global__ void many(int* a0, const int* a1, int* a2, int* a3, int* a4, int* a5, int* a6, int* a7, int* a8, int* a9, float* f, double* d, char c, short s, int i0, int i1, int i2, int i3, int i4, int i5, int i6, int i7, float3 v, double x, bool flag, float4 w, u64 big, int i8, int i9, int i10, int i11, int i12, int i13, int i14, int (*grid)[3]) {
    if (threadIdx.x) return;
    i7++; w.x += 1;
    a0[0] = a1[0] + c + s + i0 + i1 + i2 + i3 + i4 + i5 + i6 + i7 + i8 + i9 + i10 + i11 + i12 + i13 + i14; a2[0] = a3 == a4; a5[0] = flag; a6[0] = (int)(big >> 32); a7[0] = grid[1][2]; a8[0] = a9 == nullptr; f[0] = v.x + 10 * v.y + 100 * v.z + 1000 * w.x + 10000 * w.w; d[0] = x * 0.1;
}
struct Table { float** rows; int count; };
__device__ float row_sum(float* const* rows, int r, int n) { float s = 0; for (int i = 0; i < n; ++i) s += rows[r][i]; return s; }
__global__ void jagged(float** rows, const int* len, Table t, float* out) { int r = threadIdx.x; out[r] = row_sum(rows, r, len[r]); __syncthreads(); float* mine = rows[r]; mine[0] = -1; float** next = rows + (r + 1) % 4; (*next)[1] += 100; out[4 + r] = t.rows[r][2]; if (r == 0) t.rows[4] = t.rows[3]; }

struct Body { float mass; int hits; __host__ __device__ float weight() const { return mass * 10; } __device__ void hit() { hits++; } };
struct Moving : public Body { float speed; __device__ float momentum() const { return mass * speed + weight(); } };
class Named : public Moving { public: int id; __device__ int code() { hit(); return id * 100 + hits; } };
__global__ void derived(Named* n, float* out) { int i = threadIdx.x; out[i] = n[i].momentum(); out[8 + i] = n[i].code(); Moving m; m.mass = i; m.speed = 2; m.hits = 0; m.hit(); out[16 + i] = m.momentum() + m.hits; }

__device__ int block_total(cg::thread_block g, int v) { __shared__ int s; if (g.thread_rank() == 0) s = 0; g.sync(); atomicAdd(&s, v); g.sync(); return s; }
__global__ void groups(const int* in, int* out) {
    auto block = cg::this_thread_block(); auto grid = cg::this_grid(); auto tile = cg::tiled_partition<8>(block); cg::thread_block_tile<32> warp = cg::tiled_partition<32>(block);
    const int me = grid.thread_rank(), v = in[me], n = grid.size(); int k = 0;
#define PUT(x) out[(k++) * n + me] = (x)
    PUT(tile.thread_rank() + 100 * block.thread_rank() + 10000 * block.size()); PUT(tile.shfl_down(v, 1)); PUT(cg::reduce(tile, v, cg::plus<int>())); PUT(cg::reduce(warp, v, cg::greater<int>())); PUT(cg::inclusive_scan(tile, v, cg::plus<int>())); PUT(cg::exclusive_scan(warp, v, cg::plus<int>()));
    PUT(cg::broadcast(tile, v, 3)); PUT(tile.ballot(v % 2)); PUT(tile.any(v == 5) + 2 * warp.all(v >= 0)); PUT(block_total(block, v));
    if (v % 3 == 0) { auto some = cg::coalesced_threads(); out[k * n + me] = some.size() * 100 + some.thread_rank(); } else out[k * n + me] = -1;
}
int main() {
    int* dv = gpu<int>(4); votes<<<4, 100>>>(dv); std::vector<int> hv = to_cpu(dv, 4); CHECK(hv[0] == 34100 && hv[1] == 33100 && hv[2] == 33101 && hv[3] == 34100, "votes %d %d %d %d", hv[0], hv[1], hv[2], hv[3]);
    int* p[9]; for (int i = 0; i < 9; ++i) { p[i] = gpu<int>(8); } *p[1] = 1000; int g3[2][3] = {{1, 2, 3}, {4, 5, 66}}; OK(cudaMemcpy(p[0], g3, sizeof g3, cudaMemcpyHostToDevice)); int* grid = gpu<int>(6); OK(cudaMemcpy(grid, g3, sizeof g3, cudaMemcpyHostToDevice)); float* pf = gpu<float>(1); double* pd = gpu<double>(1);
    many<<<1, 4>>>(p[0], p[1], p[2], p[3], p[3], p[4], p[5], p[6], p[7], nullptr, pf, pd, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, make_float3(1, 2, 3), 0.7, true, make_float4(4, 0, 0, 5), 0x7700000000ull, 11, 12, 13, 14, 15, 16, 17, (int(*)[3])grid);
    OK(cudaGetLastError()); CHECK(*to_cpu(p[0], 1).data() == 1000 + 1 + 2 + 52 + 1 + 98 && to_cpu(p[2], 1)[0] == 1 && to_cpu(p[4], 1)[0] == 1 && to_cpu(p[5], 1)[0] == 0x77 && to_cpu(p[6], 1)[0] == 66 && to_cpu(p[7], 1)[0] == 1, "35 arguments: %d", to_cpu(p[0], 1)[0]); CHECK(to_cpu(pf, 1)[0] == 1 + 20 + 300 + 5000 + 50000 && to_cpu(pd, 1)[0] == 0.7 * 0.1, "35 arguments: %g %g", to_cpu(pf, 1)[0], to_cpu(pd, 1)[0]);
    std::vector<float*> rows(5, nullptr); std::vector<int> len = {3, 5, 4, 6}; for (int r = 0; r < 4; ++r) { std::vector<float> v(len[r]); for (int i = 0; i < len[r]; ++i) v[i] = r * 10 + i; rows[r] = to_gpu(v); } float** dr = to_gpu(rows); int* dl = to_gpu(len); float* dj = gpu<float>(8); Table tb = {dr, 4};
    jagged<<<1, 4>>>(dr, dl, tb, dj); std::vector<float> hj = to_cpu(dj, 8); OK(cudaGetLastError()); CHECK(to_cpu(dr, 5)[4] == rows[3], "a pointer stored by the kernel"); for (int r = 0; r < 4; ++r) { CHECK(hj[4 + r] == r * 10 + 2, "rows through a struct: %g", hj[4 + r]); CHECK(to_cpu(rows[r], 2)[0] == -1 && to_cpu(rows[r], 2)[1] == r * 10 + 101, "writes through rows %d", r); }
    std::vector<Named> nm(8); for (int i = 0; i < 8; ++i) { nm[i].mass = i + 1; nm[i].hits = i; nm[i].speed = 3; nm[i].id = i; } Named* dn = to_gpu(nm); float* de = gpu<float>(24); derived<<<1, 8>>>(dn, de); std::vector<float> he = to_cpu(de, 24); for (int i = 0; i < 8; ++i) CHECK(he[i] == (i + 1) * 13 && he[8 + i] == i * 100 + i + 1 && he[16 + i] == i * 12 + 1, "derived class %d: %g %g %g", i, he[i], he[8 + i], he[16 + i]); CHECK(to_cpu(dn, 8)[7].hits == 8, "method of a base class on GPU memory");
    const int m = 3 * 64; std::vector<int> in(m); for (int i = 0; i < m; ++i) in[i] = i * 5 % 23; int *di = to_gpu(in), *dout = gpu<int>(11 * m); groups<<<3, 64>>>(di, dout); std::vector<int> o = to_cpu(dout, 11 * m); OK(cudaGetLastError());
    for (int i = 0; i < m; ++i) {
        const int *t8 = &in[i & ~7], *w = &in[i & ~31], *b = &in[i / 64 * 64]; const int r8 = i & 7, r32 = i & 31; int sum8 = 0, max32 = 0, inc = 0, exc = 0, odd = 0, five = 0, all = 0, cnt = 0, rank = 0;
        for (int k = 0; k < 8; ++k) { sum8 += t8[k]; if (k <= r8) inc += t8[k]; odd |= (t8[k] & 1) << k; five |= t8[k] == 5; } for (int k = 0; k < 32; ++k) { if (w[k] > max32) max32 = w[k]; if (k < r32) exc += w[k]; if (w[k] % 3 == 0) { cnt++; rank += k < r32; } } for (int k = 0; k < 64; ++k) all += b[k];
        const int want[11] = {r8 + 100 * (i % 64) + 640000, r8 < 7 ? t8[r8 + 1] : in[i], sum8, max32, inc, exc, t8[3], odd, five + 2, all, in[i] % 3 ? -1 : cnt * 100 + rank};
        for (int k = 0; k < 11; ++k) CHECK(o[k * m + i] == want[k], "group operation %d, thread %d: %d, expected %d", k, i, o[k * m + i], want[k]);
    }
    return finish();
}
