// float3 is 12 bytes, element-wise operators disappear into Metal's own, and others must not
#include <cuda_runtime.h>
#include <cuComplex.h>
#include "check.h"
inline __host__ __device__ float3 operator+(float3 a, float3 b) { return make_float3(a.x + b.x, a.y + b.y, a.z + b.z); }
inline __host__ __device__ float3 operator*(float3 a, float s) { return make_float3(a.x * s, a.y * s, a.z * s); }
inline __host__ __device__ float3 operator*(float s, float3 a) { return make_float3(a.x * s, a.y * s, a.z * s); }
inline __host__ __device__ void operator+=(float4& a, float4 b) { a.x += b.x; a.y += b.y; a.z += b.z; a.w += b.w; }
inline __host__ __device__ float2 operator*(float2 a, float2 b) { return make_float2(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x); }   // complex, not element by element
inline __host__ __device__ float dot(float3 a, float3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
inline __host__ __device__ float3 cross(float3 a, float3 b) { return make_float3(a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x); }
inline __host__ __device__ float length(float4 v) { return sqrtf(v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w); }
struct Particle { float3 pos; float mass; float3 vel; int id; };
__global__ void update(Particle* p, const float3* force, float4* sum, float2* z, uchar4* color, int3* cells, float3 gravity, int n) {
    int i = threadIdx.x;
    Particle& q = p[i];
    q.vel = q.vel + (force[i] + gravity) * 0.5f;
    q.pos = q.pos + 2.0f * q.vel;
    q.mass = dot(q.pos, q.vel) + length(sum[i]);
    float4 add = make_float4(1, 2, 3, i); sum[i] += add;
    atomicAdd(&sum[n].y, 1.0f);
    z[i] = z[i] * z[i] * make_float2(0, 1);
    uchar4 c = color[i]; c.x = 255 - c.x; c.w += 1; color[i] = c;
    int3 cell = make_int3(q.pos.x, q.pos.y, q.pos.z); cells[i] = cell; cells[i].z = -cell.x;
    float3 k = cross(q.pos, gravity); q.id = (int)k.x;
    float parts[3]; *(float3*)parts = q.vel; ((float*)&q.vel)[1] = parts[2];
}
__global__ void complex_ops(cuFloatComplex* a, cuDoubleComplex* d) { int i = threadIdx.x; a[i] = cuCdivf(cuCmulf(a[i], cuConjf(a[i])), make_cuFloatComplex(0, 2)); d[i] = cuCmul(d[i], make_cuDoubleComplex(0.1, 1)); }
int main() {
    const int n = 32;
    std::vector<Particle> p(n); std::vector<float3> f(n); std::vector<float4> s(n + 1); std::vector<float2> z(n); std::vector<uchar4> c(n); std::vector<int3> cells(n);
    for (int i = 0; i < n; ++i) { p[i] = {make_float3(i, 2 * i, 3), 1, make_float3(1, i, -1), i}; f[i] = make_float3(i, 1, 2); s[i] = make_float4(i, 0, 0, 1); z[i] = make_float2(i, 1); c[i] = make_uchar4(i, 0, 0, 255); }
    s[n] = make_float4(0, 0, 0, 0);
    Particle* dp = to_gpu(p); float3* df = to_gpu(f); float4* ds = to_gpu(s); float2* dz = to_gpu(z); uchar4* dc = to_gpu(c); int3* di = to_gpu(cells);
    const float3 g = make_float3(0, -9.5f, 1);
    update<<<1, n>>>(dp, df, ds, dz, dc, di, g, n);
    std::vector<Particle> rp = to_cpu(dp, n); std::vector<float4> rs = to_cpu(ds, n + 1); std::vector<float2> rz = to_cpu(dz, n); std::vector<uchar4> rc = to_cpu(dc, n); std::vector<int3> ri = to_cpu(di, n);
    for (int i = 0; i < n; ++i) {
        Particle q = p[i]; q.vel = q.vel + (f[i] + g) * 0.5f; q.pos = q.pos + 2.0f * q.vel; q.mass = dot(q.pos, q.vel) + length(s[i]);
        const float3 k = cross(q.pos, g); const float vy = q.vel.z;
        CHECK(rp[i].pos.x == q.pos.x && rp[i].pos.y == q.pos.y && rp[i].pos.z == q.pos.z && rp[i].vel.x == q.vel.x && rp[i].vel.y == vy && rp[i].vel.z == q.vel.z, "particle %d moved to %g %g %g", i, rp[i].pos.x, rp[i].pos.y, rp[i].pos.z);
        CHECK(fabsf(rp[i].mass - q.mass) <= 1e-5f * fabsf(q.mass) + 1e-5f && rp[i].id == (int)k.x, "mass %g, expected %g", rp[i].mass, q.mass);
        CHECK(rs[i].x == s[i].x + 1 && rs[i].z == 3 && rs[i].w == 1 + i, "sum %d", i);
        const float2 w = z[i] * z[i] * make_float2(0, 1); CHECK(rz[i].x == w.x && rz[i].y == w.y, "complex product %g %g, expected %g %g", rz[i].x, rz[i].y, w.x, w.y);
        CHECK(rc[i].x == 255 - i && rc[i].w == 0, "color %d %d", rc[i].x, rc[i].w); CHECK(ri[i].y == (int)q.pos.y && ri[i].z == -(int)q.pos.x, "cell %d", i);
    }
    CHECK(rs[n].y == n, "atomic on one component: %g", rs[n].y);
    std::vector<cuFloatComplex> a(n); std::vector<cuDoubleComplex> d(n); for (int i = 0; i < n; ++i) { a[i] = make_cuFloatComplex(i, 3); d[i] = make_cuDoubleComplex(i / 3.0, 0.7); }
    cuFloatComplex* da = to_gpu(a); cuDoubleComplex* dd = to_gpu(d); complex_ops<<<1, n>>>(da, dd);
    std::vector<cuFloatComplex> ra = to_cpu(da, n); std::vector<cuDoubleComplex> rd = to_cpu(dd, n);
    for (int i = 0; i < n; ++i) { const float m = (i * i + 9) / 2.0f; CHECK(fabsf(ra[i].x) < 1e-4f && fabsf(ra[i].y + m) < 1e-4f * m, "cuCdivf %g %g", ra[i].x, ra[i].y); const cuDoubleComplex w = cuCmul(d[i], make_cuDoubleComplex(0.1, 1)); CHECK(fabs(rd[i].x - w.x) < 1e-15 * 20 && fabs(rd[i].y - w.y) < 1e-15 * 20, "cuCmul %.17g, expected %.17g", rd[i].x, w.x); }
    return finish();
}
