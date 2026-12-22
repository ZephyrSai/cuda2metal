// Structs holding pointers, where one kernel uses the same struct on shared, device and local memory.
#include <cuda_runtime.h>
#include <cstdio>

template <class T> struct View {
    T* p;
    int n;
    __device__ T& operator[](int i) { return p[i]; }
    __device__ T last() const { return p[n - 1]; }
};

template <class T> __device__ T total(View<T> v) {
    T s = 0;
    for (int i = 0; i < v.n; ++i) s += v[i];
    return s;
}

struct Span {
    float* p;
    int n;
};

// has constructors, methods that return the same type, and one method defined outside
class Slice {
public:
    __device__ Slice() : p(nullptr), n(0) {}
    __device__ Slice(float* p_, int n_) : p(p_), n(n_) {}
    __device__ Slice from(int i) const { return Slice(p + i, n - i); }
    __device__ float sum() const;
    __device__ void move(float* to) { p = to; }
private:
    float* p;
    int n;
};

__device__ float Slice::sum() const {
    float s = 0;
    for (int i = 0; i < n; ++i) s += p[i];
    return s;
}

struct Both {
    Span in, tmp;
    float scale;
};

__device__ float add(const Span& v) {
    float s = 0;
    for (int i = 0; i < v.n; i++) s += v.p[i];
    return s;
}

__device__ void init(Span* s, float* p, int n) { s->p = p; s->n = n; }

__device__ Span half_of(Span s) { s.n /= 2; return s; }

__device__ float run(Both b) {
    for (int i = 0; i < b.tmp.n; ++i) b.tmp.p[i] = b.in.p[i] * b.scale;
    return add(b.tmp);
}

using Floats = View<float>;

__global__ void views(Span data, float* out) {
    __shared__ float t[64];
    __shared__ Span kept;
    t[threadIdx.x] = data.p[threadIdx.x] + 1;
    __syncthreads();
    if (threadIdx.x == 0) {
        float mine[4] = {1, 2, 3, 4};
        View<float> a{t, 64};
        View<float> b{data.p, 64};
        View<float> c{mine, 4};
        out[0] = total(a);
        out[1] = total(b);
        out[2] = total(c) + a.last() + b.last() + c.last();
        Span d{t, 64}, e{data.p, 64}, f = {mine, 4};
        out[3] = add(d) - add(e) + add(f);
        Slice g(t, 64), h(data.p, 64), k;
        k.move(mine);
        k = Slice(mine, 4);
        out[4] = g.from(32).sum() + h.from(60).sum() + k.from(1).sum();
        Span l, m;
        init(&l, t, 8);
        init(&m, data.p, 8);
        out[5] = add(l) * 100 + add(m) + add(half_of(l)) + add(half_of(m));
        Both both = {{data.p, 4}, {mine, 4}, 2.0f};
        out[6] = run(both);
        Floats n{t, 2};
        Floats o = {data.p, 2};
        out[7] = n[1] - o[1] + total(n);
        kept = d;
        kept.n = 3;
        out[8] = add(kept);
        const Span* q = &d;
        out[9] = q->p[2] + (*q).p[3] + e.p[4];
    }
}

int main() {
    const int n = 64;
    float *in, *out;
    cudaMalloc(&in, n * sizeof(float));
    cudaMalloc(&out, 16 * sizeof(float));
    float h[n], r[16];
    for (int i = 0; i < n; ++i) h[i] = i;
    cudaMemcpy(in, h, sizeof h, cudaMemcpyHostToDevice);
    Span s = {in, n};
    views<<<1, n>>>(s, out);
    cudaMemcpy(r, out, sizeof r, cudaMemcpyDeviceToHost);
    const float sum = 2016, want[10] = {sum + 64, sum, 10 + 64 + 63 + 4, 64 + 10, (33 + 64) * 16 + (60 + 61 + 62 + 63) + 9, 3600 + 28 + 10 + 6, 12, 2 - 1 + 3, 6, 3 + 4 + 4};
    int bad = 0;
    for (int i = 0; i < 10; ++i)
        if (r[i] != want[i]) { printf("%d: %g, expected %g\n", i, r[i], want[i]); ++bad; }
    puts(bad ? "FAIL" : "PASS");
    return bad;
}
