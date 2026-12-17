// the language features whose translation depends on where a pointer points
#include <cuda_runtime.h>
#include "check.h"
#define N 16
#define SQ(x) ((x) * (x))
#define FIRST(p) (*(float*)(p))
namespace geometry {
struct Box { float lo, hi; __host__ __device__ float size() const { return hi - lo; } };
namespace { __device__ float half_of(const Box& b) { return b.size() * 0.5f; } }
}
template <typename T> struct View {
    T* data; int n;
    __host__ __device__ View(T* d, int count) : data(d), n(count) {}
    __device__ T& at(int i) const { return data[i]; }
    __device__ T* end() const { return data + n; }
    std::vector<T> host_only() { return std::vector<T>(n); }
};
struct Counter { int hits; float weight; __device__ void add(float w) { hits++; weight += w; } __device__ Counter& operator+=(const Counter& o) { hits += o.hits; weight += o.weight; return *this; } };
struct Node { float value; Node* next; };
typedef struct { float* samples; int count; geometry::Box box; } Params;
__constant__ float coef[4];
__constant__ int limits[2][3] = {{1, 2, 3}, {4, 5, 6}};
__device__ int counter = 5;
__device__ float table2d[3][2];
static const int lookup[4] = {10, 20, 30, 40};
constexpr int kOffset = 100;
enum Mode { kAdd, kMul };

template <typename T> __device__ T total(const T* p, int n) { T s = 0; for (int i = 0; i < n; i++) s += p[i]; return s; }
template <typename T> __device__ void exchange(T& a, T& b) { T t = a; a = b; b = t; }
template <Mode M> __device__ float combine(float a, float b) { if constexpr (M == kAdd) return a + b; else return a * b; }
template <typename T> __device__ T twice(T x) { return x + x; }
template <> __device__ int twice<int>(int x) { return 2 * x + 1; }
__device__ int linear() { return blockIdx.x * blockDim.x + threadIdx.x; }
__device__ float clamp(float x, const float& lo, float hi) { return x < lo ? lo : (x > hi ? hi : x); }
__device__ float* pick(float* a, float* b, bool first) { return first ? a : b; }
__device__ void min_max(const float* p, int n, float* lo, float* hi) { *lo = *hi = p[0]; for (int i = 1; i < n; ++i) { if (p[i] < *lo) *lo = p[i]; if (p[i] > *hi) *hi = p[i]; } }
__device__ float first_scratch() { __shared__ float tmp[N]; tmp[threadIdx.x] = threadIdx.x; __syncthreads(); float s = total(tmp, N); __syncthreads(); return s; }
__device__ float second_scratch(float x) { __shared__ float tmp[N]; tmp[threadIdx.x] = x; __syncthreads(); float s = tmp[N - 1]; __syncthreads(); return s; }
__device__ int later(int x);

template <typename T, int K>
__global__ void everything(View<T> v, T* out, int n, const bool flag) {
    __shared__ T block[N * 2];
    T local[2] = {1, 2};
    int i = linear();
    const T *p = out + i, *q;
    float a = 1, *r;
    if (n > 3) { __shared__ float inner[32]; inner[threadIdx.x] = SQ(2.0f); __syncthreads(); a += inner[0]; }
    q = block; r = &a; n--;
    block[threadIdx.x] = v.at(i) * coef[i & 3];
    __syncthreads();
    out[i] = K * 1000 + total(local, 2) + total(block, 4) + total(p, 1) + *q + clamp(*r, 0.f, 9.f) + lookup[1] + n * 100 + (flag ? 1 : 0);
    atomicAdd(&counter, 1);
}
__global__ void features(Params prm, float* out, Counter* counters) {
    int i = threadIdx.x, k = 0;
#define PUT(x) out[(k++) * N + i] = (x)
    float mine[4] = {3.f + i, 1, 4, 1}, lo, hi;
    min_max(mine, 4, &lo, &hi); PUT(lo + 10 * hi);
    min_max(prm.samples, prm.count, &lo, &hi); PUT(lo + 10 * hi);
    float x = i, y = 2 * i; exchange(x, y); PUT(x * 100 + y);
    if (i % 2 == 0) exchange(out[60 * N + i], out[60 * N + i + 1]);
    PUT(combine<kAdd>(i, 3) * 100 + combine<kMul>(i, 3));
    PUT(twice(i) + twice(0.5f));
    PUT(*pick(prm.samples, prm.samples + 4, i & 1));
    PUT(geometry::half_of(prm.box) + prm.box.size());
    PUT(limits[1][i % 3] + limits[0][2] + kOffset);
    PUT(table2d[i % 3][1]);
    PUT(FIRST(prm.samples + 2) + FIRST(mine));
    PUT(first_scratch()); PUT(second_scratch(i * 2.f));
    Counter c = {1, 0.5f}; c.add(i); counters[i].add(2); counters[i] += c; PUT(c.weight);
    PUT(later(i));
    int sum = 0; auto add = [&](int z) { sum += z * i; }; add(1); add(2); PUT(sum);
    const float *walk = prm.samples, *stop = walk + prm.count; float s = 0; while (walk != stop) s += *walk++; PUT(s);
    union { float f; unsigned u; } bitsof; bitsof.f = i; PUT(bitsof.u >> 23);
    float* rows[2] = {prm.samples, prm.samples + 4}; float** row = rows; PUT(row[1][0] + (*row)[i % 4]);
}
__device__ int later(int x) { return x * x - lookup[x % 4]; }
__global__ void dynamic_shared(const float* in, float* out) {
    extern __shared__ float window[];
    float* right = window + blockDim.x;
    window[threadIdx.x] = in[linear()]; right[threadIdx.x] = -window[threadIdx.x];
    __syncthreads();
    int m = blockDim.x - 1 - threadIdx.x;
    out[linear()] = window[m] * 10 + right[threadIdx.x];
}
__global__ void walk_list(Node* head, float* out) { float s = 0; for (Node* p = head; p; p = p->next) s += p->value; *out = s; }
__global__ void read_counter(int* out) { if (threadIdx.x == 0) *out = counter; }
__global__ void grid(int* out) {
    int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y, z = blockIdx.z * blockDim.z + threadIdx.z;
    out[(z * gridDim.y * blockDim.y + y) * gridDim.x * blockDim.x + x] = x + 100 * y + 10000 * z;
}
int main() {
    const int M = 64;
    std::vector<float> x(M), zero(M, 0.5f); for (int i = 0; i < M; i++) x[i] = i;
    float *dx = to_gpu(x), *dy = to_gpu(zero), c[4] = {1, 10, 100, 1000};
    OK(cudaMemcpyToSymbol(coef, c, sizeof c));
    View<float> v(dx, M);
    everything<float, -7><<<2, 32>>>(v, dy, 5, true);
    std::vector<float> y = to_cpu(dy, M);
    for (int b = 0; b < 2; b++) {
        float t[4]; for (int j = 0; j < 4; j++) t[j] = x[b * 32 + j] * c[j];
        for (int j = 0; j < 32; j++) CHECK(y[b * 32 + j] == -7000 + 3 + (t[0] + t[1] + t[2] + t[3]) + 0.5f + t[0] + 5 + 20 + 400 + 1, "everything[%d] = %g", b * 32 + j, y[b * 32 + j]);
    }
    int* n = gpu<int>(1); read_counter<<<1, 4>>>(n); CHECK(to_cpu(n, 1)[0] == 5 + 64, "device variable %d", to_cpu(n, 1)[0]);
    int back = 0; OK(cudaMemcpyFromSymbol(&back, counter, sizeof back)); CHECK(back == 69, "cudaMemcpyFromSymbol %d", back);

    float two[3][2] = {{0, 5}, {0, 6}, {0, 7}}; OK(cudaMemcpyToSymbol(table2d, two, sizeof two));
    Params p; p.samples = dx + 8; p.count = 8; p.box.lo = 1; p.box.hi = 5;
    std::vector<float> o0(64 * N); for (int i = 0; i < N; ++i) o0[60 * N + i] = i;
    float* dout = to_gpu(o0); Counter* dc = gpu<Counter>(N);
    features<<<1, N>>>(p, dout, dc);
    std::vector<float> o = to_cpu(dout, 64 * N); std::vector<Counter> hc = to_cpu(dc, N);
    for (int i = 0; i < N; ++i) {
        const int lim[2][3] = {{1, 2, 3}, {4, 5, 6}};
        union { float f; unsigned u; } b; b.f = i;
        const float want[] = {1 + 10 * fmaxf(4, 3 + i), 8 + 150, 2.f * i * 100 + i, (i + 3) * 100.f + i * 3, 2 * i + 1 + 1.f, i & 1 ? 8.f : 12.f, 6, (float)lim[1][i % 3] + 3 + 100, 5.f + i % 3, 10 + 3.f + i, 120, 30, 0.5f + i,
                              (float)(i * i - lookup[i % 4]), 3.f * i, 92, (float)(b.u >> 23), 12 + 8.f + i % 4};
        for (int k = 0; k < (int)(sizeof want / 4); ++k) CHECK(o[k * N + i] == want[k], "feature %d, thread %d: got %g, expected %g", k, i, o[k * N + i], want[k]);
        CHECK(o[60 * N + i] == (i ^ 1), "exchange through references to GPU memory");
        CHECK(hc[i].hits == 3 && hc[i].weight == 2.5f + i, "methods on GPU memory: %d %g", hc[i].hits, hc[i].weight);
    }
    float* dw = gpu<float>(M);
    dynamic_shared<<<2, 32, 2 * 32 * sizeof(float)>>>(dx, dw);
    y = to_cpu(dw, M);
    for (int i = 0; i < M; ++i) CHECK(y[i] == x[(i & ~31) + 31 - (i & 31)] * 10 - x[i], "dynamic shared memory [%d] = %g", i, y[i]);

    Node* nodes = gpu<Node>(5); std::vector<Node> hn(5); for (int i = 0; i < 5; ++i) { hn[i].value = i + 1; hn[i].next = i < 4 ? nodes + i + 1 : nullptr; }   // device pointers inside device memory
    OK(cudaMemcpy(nodes, hn.data(), 5 * sizeof(Node), cudaMemcpyHostToDevice));
    walk_list<<<1, 1>>>(nodes, dw); CHECK(to_cpu(dw, 1)[0] == 15, "linked list %g", to_cpu(dw, 1)[0]);
    int* dg = gpu<int>(8 * 6 * 4); grid<<<dim3(2, 3, 2), dim3(4, 2, 2)>>>(dg);
    std::vector<int> g = to_cpu(dg, 8 * 6 * 4); for (int i = 0; i < 8 * 6 * 4; ++i) CHECK(g[i] == i % 8 + 100 * (i / 8 % 6) + 10000 * (i / 48), "grid[%d] = %d", i, g[i]);
    return finish();
}
