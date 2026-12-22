// Structs holding pointers, part two: bases, linked lists, structs inside structs, template classes, functors.
#include <cuda_runtime.h>
#include <cstdio>

struct Base { float* p; int n; __device__ float at(int i) const { return p[i]; } };
struct Derived : Base { float k; __device__ float times(int i) const { return at(i) * k; } };

struct Node { int v; Node* next; int* data; };
__device__ int sum(const Node* n, int most) {
    int s = 0;
    for (int i = 0; i < most && n; ++i) { s += n->v + *n->data; n = n->next; }
    return s;
}

template <class T, int N> class Ring {
    T* p;
    int at;
public:
    __device__ Ring(T* q);
    __device__ void push(T v);
    __device__ T sum() const;
};
template <class T, int N> __device__ Ring<T, N>::Ring(T* q) : p(q), at(0) {}
template <class T, int N> __device__ void Ring<T, N>::push(T v) { p[at] = v; at = (at + 1) % N; }
template <class T, int N> __device__ T Ring<T, N>::sum() const { T s = 0; for (int i = 0; i < N; ++i) s += p[i]; return s; }

typedef struct { float *x, *y; int n; } Pair;
__device__ float dot(Pair* v) { float s = 0; for (int i = 0; i < v->n; ++i) s += v->x[i] * v->y[i]; return s; }

struct Mat {
    float* rows;
    int w;
    __device__ float& at(int y, int x) { return rows[y * w + x]; }
    __device__ Mat sub(int y) { Mat m = *this; m.rows += y * w; return m; }
};
struct Pyramid { Mat level[2]; };
__device__ void fill(Mat m, float v) { for (int i = 0; i < 4; ++i) m.at(i / 2, i % 2) = v; }
__device__ void build(Pyramid& p, float* a, float* b) { p.level[0].rows = a; p.level[0].w = 2; p.level[1].rows = b; p.level[1].w = 2; }

struct Get { const float* p; __device__ float operator()(int i) const { return p[i]; } };
template <class F> __device__ float each(F f, int n) { float s = 0; for (int i = 0; i < n; ++i) s += f(i); return s; }
template <class F> __device__ float first(const F& f) { return f(0); }
__constant__ float table[4] = {1, 2, 3, 4};

__global__ void nested(Node* list, int* ints, float* data, float* o, Mat host) {
    __shared__ float t[8];
    t[threadIdx.x] = threadIdx.x + 1;
    __syncthreads();
    if (threadIdx.x) return;

    Derived a, b;
    a.p = t; a.n = 4; a.k = 2;
    b.p = data; b.n = 4; b.k = 3;
    o[0] = a.times(1) + b.times(2);

    int five = 5;
    Node x, y;
    x.v = 1; x.data = &five; x.next = &y;
    y.v = 2; y.data = &five; y.next = nullptr;
    o[1] = sum(&x, 4) + 100 * sum(list, 4);

    int local[4] = {0, 0, 0, 0};
    Ring<int, 4> r(local), q(ints);
    r.push(3); q.push(4); q.push(5);
    o[2] = r.sum() * 100 + q.sum();

    float l[4] = {0, 1, 2, 3};
    Pair c = {t, l, 4}, d = {data, data, 4};
    Pair e = data[0] > 0 ? c : c;
    o[3] = dot(&c) + dot(&d) + dot(&e);

    Get g{t}, h{data}, k{table};
    o[4] = each(g, 4) + each(h, 4) + each(k, 4) + first(g) + first(h) + first(Get{t + 1}) + each(Get{data + 1}, 2);

    Pyramid u, v;
    build(u, t, t + 4);
    build(v, data + 8, data + 12);
    fill(u.level[0], 1);
    fill(v.level[1].sub(0), 2);
    fill(host, 3);
    auto z = u.level[0].sub(1);
    o[5] = u.level[0].at(0, 1) + v.level[1].at(1, 0) + 10 * z.at(0, 0) + host.at(1, 1) * 100;
}

int main() {
    float *data, *out, *m;
    int *ints, *seven;
    Node* list;
    cudaMalloc(&data, 16 * sizeof(float));
    cudaMalloc(&out, 8 * sizeof(float));
    cudaMalloc(&m, 4 * sizeof(float));
    cudaMalloc(&ints, 4 * sizeof(int));
    cudaMalloc(&seven, sizeof(int));
    cudaMalloc(&list, sizeof(Node));
    float h[16], r[8];
    for (int i = 0; i < 16; ++i) h[i] = i + 1;
    cudaMemcpy(data, h, sizeof h, cudaMemcpyHostToDevice);
    cudaMemset(ints, 0, 4 * sizeof(int));
    cudaMemset(m, 0, 4 * sizeof(float));
    int s = 7;
    cudaMemcpy(seven, &s, sizeof s, cudaMemcpyHostToDevice);
    Node one = {3, nullptr, seven};
    cudaMemcpy(list, &one, sizeof one, cudaMemcpyHostToDevice);
    nested<<<1, 8>>>(list, ints, data, out, Mat{m, 2});
    cudaMemcpy(r, out, sizeof r, cudaMemcpyDeviceToHost);
    const float want[6] = {4 + 9, 13 + 1000, 309, 20 + 30 + 20, 10 + 10 + 10 + 1 + 1 + 2 + 5, 1 + 2 + 10 + 300};
    int bad = 0;
    for (int i = 0; i < 6; ++i)
        if (r[i] != want[i]) { printf("%d: %g, expected %g\n", i, r[i], want[i]); ++bad; }
    puts(bad ? "FAIL" : "PASS");
    return bad;
}
