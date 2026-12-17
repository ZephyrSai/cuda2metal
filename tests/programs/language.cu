// things the Metal compiler accepts, checked on the GPU rather than taken on trust
#include <cuda_runtime.h>
#include "check.h"
struct Packed { unsigned a : 5, b : 11; int c : 16; unsigned char d; bool e; short f; long long g; };
struct Shape { float r; __device__ float area() const { return 3.0f * r * r; } __device__ bool operator<(const Shape& o) const { return r < o.r; } };
template <typename Op> __device__ int apply(int a, int b, Op op) { return op(a, b); }
struct Plus { __device__ int operator()(int a, int b) const { return a + b; } };
struct Pow { int scale; __device__ int operator()(int a, int b) const { int r = scale; for (int i = 0; i < b; ++i) r *= a; return r; } };
template <int N> struct Stack { int v[N], top; __device__ Stack() : top(0) {} __device__ void push(int x) { v[top++] = x; } __device__ int pop() { return v[--top]; } __device__ bool empty() const { return top == 0; } };
template <typename T, int N> struct Vec { T v[N]; __host__ __device__ T& operator[](int i) { return v[i]; } __host__ __device__ const T& operator[](int i) const { return v[i]; } __host__ __device__ Vec operator+(const Vec& o) const { Vec r; for (int i = 0; i < N; ++i) r.v[i] = v[i] + o.v[i]; return r; } };
#define N 32
__global__ void language(Packed* p, const signed char* c, Shape* shapes, Vec<double, 3>* vecs, long long* out) {
    const int i = threadIdx.x; int k = 0;
#define PUT(x) out[(k++) * N + i] = (x)
    Packed q = p[i]; q.a += 3; q.b -= 1; q.c = -q.c; q.e = !q.e; q.f *= -2; q.g <<= 3; p[i] = q; PUT(q.a * 1000 + q.b);
    signed char s = c[i]; PUT(s < 0 ? -s : s * 100); PUT((int)s >> 2); PUT((int)s % 7); PUT((unsigned char)s >> 1); PUT((long long)s * 5000000000ll);
    int big[400]; for (int j = 0; j < 400; ++j) big[j] = j * i; int sum = 0; for (int j = 399; j >= 0; j -= 3) sum += big[j]; PUT(sum);
    PUT(apply(i, 5, Plus())); Pow pw = {2}; PUT(apply(3, i % 8, pw));
    Stack<16> st; for (int n = i; n; n >>= 1) st.push(n & 1); int bits = 0; while (!st.empty()) bits = bits * 10 + st.pop(); PUT(bits);
    PUT(shapes[i] < shapes[(i + 1) % N]); PUT((long long)shapes[i].area());
    vecs[i] = vecs[i] + vecs[i]; vecs[i][1] += 0.1; Vec<int, 4> w; w[0] = i; w[3] = w[0] * 2; PUT(w[3]);
    int state = 0; for (int step = 0; step < 10; ++step) { switch (state) { case 0: state = i % 3 + 1; break; case 1: state = 2; case 2: state += 3; continue; case 3: state = 0; default: if (state > 20) break; state += 2; } } PUT(state);
    unsigned u = 4000000000u + i; PUT(u + u); PUT((long long)(u * 1.5f) > 0); do { u /= 10; } while (u > 100); PUT(u);
    int grid[4][5]; for (int y = 0; y < 4; ++y) for (int x = 0; x < 5; ++x) grid[y][x] = y * 10 + x; int(*row)[5] = grid + 1; PUT(row[1][i % 5]);
    PUT(sizeof(Packed) * 100 + sizeof(Vec<double, 3>)); auto twice = [=](int v) { return v * 2 + i; }; PUT(twice(twice(1)));
}
int main() {
    std::vector<Packed> p(N); std::vector<signed char> c(N); std::vector<Shape> s(N); std::vector<Vec<double, 3>> v(N);
    for (int i = 0; i < N; ++i) { p[i].a = i; p[i].b = 100 + i; p[i].c = i - 7; p[i].d = 9; p[i].e = i & 1; p[i].f = i; p[i].g = -5000000000ll * i; c[i] = i * 9 - 128; s[i].r = (i * 7) % 11; for (int k = 0; k < 3; ++k) v[i][k] = i / 7.0 + k; }
    Packed* dp = to_gpu(p); signed char* dc = to_gpu(c); Shape* ds = to_gpu(s); Vec<double, 3>* dv = to_gpu(v); long long* dout = gpu<long long>(32 * N);
    language<<<1, N>>>(dp, dc, ds, dv, dout);
    std::vector<Packed> rp = to_cpu(dp, N); std::vector<Vec<double, 3>> rv = to_cpu(dv, N); std::vector<long long> o = to_cpu(dout, 32 * N);
    for (int i = 0; i < N; ++i) {
        Packed q = p[i]; q.a += 3; q.b -= 1; q.c = -q.c; q.e = !q.e; q.f *= -2; q.g *= 8;
        CHECK(rp[i].a == q.a && rp[i].b == q.b && rp[i].c == q.c && rp[i].d == 9 && rp[i].e == q.e && rp[i].f == q.f && rp[i].g == q.g, "bit-field struct %d: %u %u %d %d %lld", i, rp[i].a, rp[i].b, rp[i].c, rp[i].f, rp[i].g);
        for (int k = 0; k < 3; ++k) CHECK(rv[i][k] == v[i][k] + v[i][k] + (k == 1 ? 0.1 : 0), "Vec<double> %d,%d: %.17g", i, k, rv[i][k]);
        const int sc = c[i]; int sum = 0; for (int j = 399; j >= 0; j -= 3) sum += j * i; int pw = 2; for (int j = 0; j < i % 8; ++j) pw *= 3; long long bits = 0; for (int b = 4; b >= 0; --b) bits = bits * 10 + (i >> b & 1);
        int state = 0; for (int step = 0; step < 10; ++step) { switch (state) { case 0: state = i % 3 + 1; break; case 1: state = 2; case 2: state += 3; continue; case 3: state = 0; default: if (state > 20) break; state += 2; } }
        unsigned u = 4000000000u + i, u2 = u; do { u2 /= 10; } while (u2 > 100);
        const long long want[] = {(long long)q.a * 1000 + q.b, sc < 0 ? -sc : sc * 100, sc >> 2, sc % 7, (unsigned char)c[i] >> 1, sc * 5000000000ll, sum, i + 5, pw, bits, s[i].r < s[(i + 1) % N].r, (long long)(3 * s[i].r * s[i].r), 2 * i, state, (unsigned)(u + u), 1, u2, 20 + i % 5, (long long)sizeof(Packed) * 100 + 24, (2 + i) * 2 + i};
        for (int k = 0; k < (int)(sizeof want / 8); ++k) CHECK(o[k * N + i] == want[k], "check %d, thread %d: got %lld, expected %lld", k, i, o[k * N + i], want[k]);
    }
    return finish();
}
