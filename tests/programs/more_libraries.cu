// parts of Thrust, CUB and the runtime that programs use now and then
#include <cuda_runtime.h>
#include <cassert>
#include <cub/cub.cuh>
#include <math_constants.h>
#include <nvtx3/nvToolsExt.h>
#include <thrust/device_vector.h>
#include <thrust/extrema.h>
#include <thrust/partition.h>
#include <thrust/set_operations.h>
#include <thrust/tabulate.h>
#include <thrust/version.h>
#include "check.h"
struct Twice { __host__ __device__ int operator()(int x) const { return 2 * x; } };
struct Even { __host__ __device__ bool operator()(int x) const { return x % 2 == 0; } };
struct ByLast { __host__ __device__ bool operator()(int a, int b) const { return a % 10 < b % 10; } };
__global__ void checked(int* a, int n) { const int i = threadIdx.x; assert(i < n && "too many threads"); a[i] = i * 3; }
template <class F> static void twice(F f) { size_t bytes = 0; OK(f(nullptr, bytes)); char* temp = gpu<char>(bytes); OK(f(temp, bytes)); OK(cudaDeviceSynchronize()); }   // CUB: ask, then do
int main() {
    nvtxRangePushA("everything"); nvtxEventAttributes_t about = {}; about.version = NVTX_VERSION; about.message.ascii = "with colour"; about.color = 0xff00ff00; nvtxRangePushEx(&about); nvtxMarkA("here"); nvtxRangePop();
    CHECK(THRUST_VERSION >= 100000 && isnan(CUDART_NAN) && isinf(CUDART_INF), "constants");
    int* a = gpu<int>(32); checked<<<1, 32>>>(a, 32); CHECK(to_cpu(a, 32)[31] == 93, "assert in a kernel");
    cudaLaunchConfig_t cfg = {}; cfg.gridDim = dim3(1); cfg.blockDim = dim3(16); OK(cudaMemset(a, 0, 128)); OK(cudaLaunchKernelEx(&cfg, checked, a, 16)); CHECK(to_cpu(a, 32)[15] == 45 && to_cpu(a, 32)[16] == 0, "cudaLaunchKernelEx");
    // Thrust
    std::vector<int> h = {5, 12, 7, 31, 18, 4, 9, 26, 3, 40}; thrust::device_vector<int> v(h.begin(), h.end()), w(10), u(20);
    auto m = thrust::minmax_element(v.begin(), v.end(), ByLast()); CHECK(*m.first == 31 - 0 * 40 || *m.first == 40, "minmax: %d", (int)*m.first); CHECK(*m.second == 9, "minmax: %d", (int)*m.second);
    thrust::tabulate(w.begin(), w.end(), Twice()); CHECK(w[9] == 18, "tabulate: %d", (int)w[9]);
    auto parts = thrust::partition_copy(v.begin(), v.end(), w.begin(), u.begin(), Even()); CHECK(parts.first - w.begin() == 5 && parts.second - u.begin() == 5 && w[0] == 12 && u[0] == 5, "partition_copy");
    std::vector<int> p = {1, 3, 5, 7, 9}, q = {3, 4, 5, 6}; thrust::device_vector<int> dp(p.begin(), p.end()), dq(q.begin(), q.end());
    CHECK(thrust::set_union(dp.begin(), dp.end(), dq.begin(), dq.end(), u.begin()) - u.begin() == 7 && thrust::set_intersection(dp.begin(), dp.end(), dq.begin(), dq.end(), u.begin()) - u.begin() == 2 && u[1] == 5 && thrust::set_difference(dp.begin(), dp.end(), dq.begin(), dq.end(), u.begin()) - u.begin() == 3 && u[0] == 1, "sets");
    CHECK(*thrust::mismatch(dp.begin(), dp.end(), thrust::make_counting_iterator(1)).first == 3 && thrust::max_element(thrust::device, v.begin(), v.end()) - v.begin() == 9, "mismatch"); CHECK(thrust::remove_copy_if(v.begin(), v.end(), u.begin(), Even()) - u.begin() == 5, "remove_copy_if");
    // CUB
    int* in = to_gpu(h); int* out = gpu<int>(16); int* count = gpu<int>(1); const int n = 10;
    auto doubled = cub::TransformInputIterator<int, Twice, int*>(in, Twice()); twice([&](void* t, size_t& b) { return cub::DeviceReduce::Sum(t, b, doubled, out, n); }); CHECK(to_cpu(out, 1)[0] == 310, "transformed sum: %d", to_cpu(out, 1)[0]);
    cub::KeyValuePair<int, int>* best = gpu<cub::KeyValuePair<int, int>>(1); twice([&](void* t, size_t& b) { return cub::DeviceReduce::ArgMax(t, b, in, best, n); }); CHECK(to_cpu(best, 1)[0].key == 9 && to_cpu(best, 1)[0].value == 40, "ArgMax: %d", to_cpu(best, 1)[0].key);
    std::vector<int> hk = {1, 1, 2, 2, 2, 5, 5, 5, 5, 7}; int *keys = to_gpu(hk), *sums = gpu<int>(16);
    twice([&](void* t, size_t& b) { return cub::DeviceReduce::ReduceByKey(t, b, keys, out, in, sums, count, cub::Sum(), n); }); CHECK(to_cpu(count, 1)[0] == 4 && to_cpu(out, 4)[2] == 5 && to_cpu(sums, 4)[1] == 56, "ReduceByKey: %d keys", to_cpu(count, 1)[0]);
    twice([&](void* t, size_t& b) { return cub::DeviceRunLengthEncode::Encode(t, b, keys, out, sums, count, n); }); CHECK(to_cpu(count, 1)[0] == 4 && to_cpu(sums, 4)[2] == 4, "run lengths");
    twice([&](void* t, size_t& b) { return cub::DeviceSelect::Unique(t, b, keys, out, count, n); }); CHECK(to_cpu(count, 1)[0] == 4 && to_cpu(out, 4)[3] == 7, "Unique");
    twice([&](void* t, size_t& b) { return cub::DevicePartition::If(t, b, in, out, count, n, Even()); }); CHECK(to_cpu(count, 1)[0] == 5 && to_cpu(out, 10)[9] == 5, "partition: %d", to_cpu(out, 10)[9]);
    int* bins = gpu<int>(4); twice([&](void* t, size_t& b) { return cub::DeviceHistogram::HistogramEven(t, b, in, bins, 5, 0, 40, n); }); std::vector<int> hb = to_cpu(bins, 4); CHECK(hb[0] == 5 && hb[1] == 2 && hb[2] == 1 && hb[3] == 1, "histogram: %d %d %d %d", hb[0], hb[1], hb[2], hb[3]);
    cub::DoubleBuffer<int> db(in, out); twice([&](void* t, size_t& b) { return cub::DeviceRadixSort::SortKeys(t, b, db, n); }); std::vector<int> hs = to_cpu(db.Current(), n); CHECK(hs[0] == 3 && hs[9] == 40, "DoubleBuffer: %d %d", hs[0], hs[9]);
    twice([&](void* t, size_t& b) { return cub::DeviceFor::Bulk(t, b, 1, Twice()); });
    nvtxRangePop(); return finish();
}
