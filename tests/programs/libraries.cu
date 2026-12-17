// cuBLAS, cuFFT, cuRAND, Thrust and CUB, used the way programs use them: before, after and inside kernels
#include <cub/cub.cuh>
#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <cufft.h>
#include <curand_kernel.h>
#include <thrust/device_vector.h>
#include <thrust/host_vector.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/iterator/transform_iterator.h>
#include <thrust/iterator/zip_iterator.h>
#include <thrust/reduce.h>
#include <thrust/scan.h>
#include <thrust/sort.h>
#include <thrust/transform.h>
#include "check.h"
__global__ void twice(float* x, int n) { int i = blockIdx.x * blockDim.x + threadIdx.x; if (i < n) x[i] *= 2; }
struct Biggest { __device__ float2 operator()(float2 a, float2 b) const { return a.y < b.y ? b : a; } };
template <typename T, int N> __global__ void block_ops(const T* in, T* sum, T* top, T* scan, int* running) {
    typedef cub::BlockReduce<T, N> BlockReduce;
    typedef cub::BlockScan<int, N> BlockScan;
    __shared__ typename BlockReduce::TempStorage temp;
    __shared__ typename BlockScan::TempStorage scan_temp;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const T s = BlockReduce(temp).Sum(in[i]);
    if (threadIdx.x == 0) sum[blockIdx.x] = s;
    __syncthreads();
    BlockReduce again(temp);
    const T m = again.Reduce(in[i], cub::Max());
    if (threadIdx.x == 0) top[blockIdx.x] = m;
    int before, up_to;
    BlockScan(scan_temp).ExclusiveSum((int)in[i], before);
    BlockScan(scan_temp).InclusiveSum((int)in[i], up_to);
    scan[i] = before; running[i] = up_to;
}
__global__ void pairs(const float2* in, float2* out) { __shared__ cub::BlockReduce<float2, 100>::TempStorage t; float2 r = cub::BlockReduce<float2, 100>(t).Reduce(in[threadIdx.x], Biggest()); if (threadIdx.x == 0) *out = r; __shared__ cub::WarpReduce<float>::TempStorage w; float s = cub::WarpReduce<float>(w).Sum(1.0f); if (threadIdx.x == 32) out[1].x = s; }
// 1000 numbers drawn one at a time, and the same 1000 skipped
__global__ void random_skip(unsigned* out) {
    curandState a, b;
    curand_init(5, 9, 0, &a);
    for (int i = 0; i < 1000; ++i) curand(&a);
    curand_init(5, 9, 1000, &b);
    out[0] = curand(&a);
    out[1] = curand(&b);
}
__global__ void random_start(curandState* s, int seed) { curand_init(seed, blockIdx.x * blockDim.x + threadIdx.x, 0, &s[blockIdx.x * blockDim.x + threadIdx.x]); }
__global__ void random_fill(curandState* s, float* u, float* g) { int i = blockIdx.x * blockDim.x + threadIdx.x; curandState mine = s[i]; for (int k = 0; k < 16; ++k) { u[i * 16 + k] = curand_uniform(&mine); g[i * 16 + k] = curand_normal(&mine); } s[i] = mine; }
struct Square { __host__ __device__ float operator()(float x) const { return x * x; } };
struct IsOdd { __device__ bool operator()(int x) const { return x & 1; } };
int main() {
    // cuBLAS on memory a kernel has just written
    cublasHandle_t h; cublasCreate(&h); const int n = 96; std::vector<float> A(n * n), B(n * n), C(n * n, 1), want(n * n);
    for (int i = 0; i < n * n; ++i) { A[i] = i % 7 - 3; B[i] = i % 5 - 2; } for (int j = 0; j < n; ++j) for (int i = 0; i < n; ++i) { float s = 0; for (int k = 0; k < n; ++k) s += 2 * A[k * n + i] * B[k * n + j]; want[j * n + i] = 0.5f * s + 3; }
    float *da = to_gpu(A), *db = to_gpu(B), *dc = to_gpu(C), alpha = 0.5f, beta = 3; twice<<<n * n / 128 + 1, 128>>>(da, n * n); CHECK(cublasSgemm(h, CUBLAS_OP_N, CUBLAS_OP_T, n, n, n, &alpha, da, n, db, n, &beta, dc, n) == CUBLAS_STATUS_SUCCESS, "cublasSgemm"); twice<<<n * n / 128 + 1, 128>>>(dc, n * n); C = to_cpu(dc, n * n); for (int i = 0; i < n * n; ++i) CHECK(C[i] == 2 * want[i], "gemm between kernels [%d] %g, expected %g", i, C[i], 2 * want[i]);
    double xd[3] = {3, 4, 12}, nrm; cublasDnrm2(h, 3, xd, 1, &nrm); CHECK(nrm == 13, "nrm2 %g", nrm); double tri[4] = {2, 1, 0, 4}, rhs[2] = {4, 10}, one = 1; cublasDtrsm(h, CUBLAS_SIDE_LEFT, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_N, CUBLAS_DIAG_NON_UNIT, 2, 1, &one, tri, 2, rhs, 2); CHECK(rhs[0] == 2 && rhs[1] == 2, "trsm %g %g", rhs[0], rhs[1]); cublasDestroy(h);
    // cuFFT: a batch of transforms, then back
    const int m = 60, batch = 5; std::vector<cufftComplex> z(m * batch); for (int i = 0; i < m * batch; ++i) z[i] = make_float2(cosf(6.2831853f * (i / m + 1) * (i % m) / m), 0); cufftComplex* dz = to_gpu(z); cufftHandle plan; cufftPlan1d(&plan, m, CUFFT_C2C, batch); CHECK(cufftExecC2C(plan, dz, dz, CUFFT_FORWARD) == CUFFT_SUCCESS, "cufftExecC2C"); std::vector<cufftComplex> f = to_cpu(dz, m * batch);
    for (int b = 0; b < batch; ++b) for (int k = 0; k < m; ++k) CHECK(fabsf(f[b * m + k].x - (k == b + 1 || k == m - b - 1 ? m / 2 : 0)) < 1e-4f, "spectrum %d,%d: %g", b, k, f[b * m + k].x); cufftDestroy(plan);
    // Thrust vectors handed to kernels and back
    const int t = 5000; thrust::host_vector<float> hv(t); for (int i = 0; i < t; ++i) hv[i] = (i * 7919) % 1000; thrust::device_vector<float> dv = hv; twice<<<40, 128>>>(thrust::raw_pointer_cast(dv.data()), t); float total = 0; for (int i = 0; i < t; ++i) total += 2 * hv[i]; CHECK(thrust::reduce(dv.begin(), dv.end()) == total, "reduce after a kernel"); CHECK(dv[17] == 2 * hv[17], "element access");
    thrust::device_vector<int> key(t), val(t); for (int i = 0; i < t; ++i) key[i] = (i * 31) % 100; thrust::sequence(val.begin(), val.end()); thrust::stable_sort_by_key(thrust::device, key.begin(), key.end(), val.begin()); for (int i = 1; i < t; ++i) CHECK(key[i - 1] < key[i] || (key[i - 1] == key[i] && val[i - 1] < val[i]), "sort_by_key at %d", i);
    thrust::device_vector<int> uk(100), us(100); auto end = thrust::reduce_by_key(key.begin(), key.end(), thrust::make_constant_iterator(1), uk.begin(), us.begin()); CHECK(end.first - uk.begin() == 100 && us[42] == t / 100, "reduce_by_key"); thrust::exclusive_scan(us.begin(), us.end(), us.begin()); CHECK(us[10] == 10 * t / 100, "exclusive_scan in place %d", us[10]);
    CHECK(thrust::transform_reduce(thrust::make_counting_iterator(1.f), thrust::make_counting_iterator(11.f), Square(), 0.f, thrust::plus<float>()) == 385, "transform_reduce"); CHECK(thrust::count_if(val.begin(), val.end(), IsOdd()) == t / 2, "a __device__ functor"); int* raw = gpu<int>(10); thrust::device_ptr<int> p(raw); thrust::fill(p, p + 10, 7); CHECK(to_cpu(raw, 10)[9] == 7 && thrust::max_element(dv.begin(), dv.end()) - dv.begin() == std::max_element(hv.begin(), hv.end()) - hv.begin(), "raw pointers and max_element");
    auto zip = thrust::make_zip_iterator(thrust::make_tuple(key.begin(), val.begin())); CHECK(thrust::get<1>(zip[3]) == val[3], "zip_iterator");
    // CUB inside kernels, with blocks that are and are not whole warps, and from the host
    const int blocks = 4, per = 100; std::vector<int> in(blocks * per); for (int i = 0; i < blocks * per; ++i) in[i] = (i * 37) % 91; int *di = to_gpu(in), *ds = gpu<int>(blocks), *dt = gpu<int>(blocks), *dx = gpu<int>(blocks * per), *dr = gpu<int>(blocks * per); block_ops<int, per><<<blocks, per>>>(di, ds, dt, dx, dr); std::vector<int> s = to_cpu(ds, blocks), top = to_cpu(dt, blocks), ex = to_cpu(dx, blocks * per), run = to_cpu(dr, blocks * per);
    for (int b = 0; b < blocks; ++b) { int sum = 0, best = 0; for (int i = 0; i < per; ++i) { CHECK(ex[b * per + i] == sum, "BlockScan exclusive %d,%d: %d, expected %d", b, i, ex[b * per + i], sum); sum += in[b * per + i]; best = std::max(best, in[b * per + i]); CHECK(run[b * per + i] == sum, "BlockScan inclusive %d,%d", b, i); } CHECK(s[b] == sum && top[b] == best, "BlockReduce %d: %d %d, expected %d %d", b, s[b], top[b], sum, best); }
    std::vector<float2> pr(100); for (int i = 0; i < 100; ++i) pr[i] = make_float2(i, (i * 53) % 101); float2 *dp = to_gpu(pr), *dq = gpu<float2>(2); pairs<<<1, 100>>>(dp, dq); int best = 0; for (int i = 0; i < 100; ++i) if (pr[best].y < pr[i].y) best = i; CHECK(to_cpu(dq, 2)[0].x == best && to_cpu(dq, 2)[1].x == 32, "BlockReduce on a struct %g, WarpReduce %g", to_cpu(dq, 2)[0].x, to_cpu(dq, 2)[1].x);
    size_t bytes = 0; int* all = gpu<int>(1); cub::DeviceReduce::Sum(nullptr, bytes, di, all, blocks * per); void* temp; OK(cudaMalloc(&temp, bytes)); cub::DeviceReduce::Sum(temp, bytes, di, all, blocks * per); CHECK(to_cpu(all, 1)[0] == std::accumulate(in.begin(), in.end(), 0), "DeviceReduce");
    // random numbers, judged by their distribution
    const int streams = 256; curandState* st = gpu<curandState>(streams); float *du = gpu<float>(streams * 16), *dg = gpu<float>(streams * 16); random_start<<<4, 64>>>(st, 1234); random_fill<<<4, 64>>>(st, du, dg); random_fill<<<4, 64>>>(st, du, dg); std::vector<float> u = to_cpu(du, streams * 16), g = to_cpu(dg, streams * 16);
    double mu = 0, mg = 0, vg = 0; for (size_t i = 0; i < u.size(); ++i) { CHECK(u[i] > 0 && u[i] <= 1, "uniform %g", u[i]); mu += u[i] / u.size(); mg += g[i] / g.size(); vg += g[i] * g[i] / g.size(); } CHECK(fabs(mu - 0.5) < 0.02 && fabs(mg) < 0.06 && fabs(vg - 1) < 0.1, "random numbers: mean %g, normal mean %g variance %g", mu, mg, vg); std::sort(u.begin(), u.end()); CHECK(std::unique(u.begin(), u.end()) - u.begin() > 4080, "streams repeat each other");
    unsigned* ahead;
    cudaMallocManaged(&ahead, 2 * sizeof(unsigned));
    random_skip<<<1, 1>>>(ahead);
    cudaDeviceSynchronize();
    CHECK(ahead[0] == ahead[1], "skipping ahead");
    curandGenerator_t gen; curandCreateGenerator(&gen, CURAND_RNG_PSEUDO_DEFAULT); curandSetPseudoRandomGeneratorSeed(gen, 1); curandGenerateUniform(gen, du, streams * 16); u = to_cpu(du, streams * 16); mu = 0; for (float x : u) mu += x / u.size(); CHECK(fabs(mu - 0.5) < 0.02, "curandGenerateUniform mean %g", mu); curandDestroyGenerator(gen);
    return finish();
}
