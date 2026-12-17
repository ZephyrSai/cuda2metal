/* curand_kernel.h for macOS: random numbers inside kernels. Part of cuda2metal (MIT License).
 * One generator (PCG) stands in for all of cuRAND's; the numbers differ from an NVIDIA GPU's. */
#pragma once
#include "curand.h"
struct curandState { unsigned long long state, step; float spare; int has_spare; };
typedef curandState curandState_t; typedef curandState curandStateXORWOW_t; typedef curandState curandStatePhilox4_32_10_t; typedef curandState curandStateMRG32k3a_t;
#ifdef C2M_PARSE
__device__ void curand_init(unsigned long long seed, unsigned long long stream, unsigned long long offset, curandState* s); __device__ unsigned curand(curandState* s); __device__ float curand_uniform(curandState* s); __device__ float curand_normal(curandState* s); __device__ float2 curand_normal2(curandState* s); __device__ float4 curand_uniform4(curandState* s); __device__ uint4 curand4(curandState* s);
#else
inline unsigned curand(curandState* s) { const unsigned long long o = s->state; s->state = o * 6364136223846793005ull + s->step; const unsigned x = (unsigned)(((o >> 18) ^ o) >> 27), r = (unsigned)(o >> 59); return x >> r | x << (-r & 31); }
inline void c2m_skip(unsigned long long n, curandState* s) { unsigned long long m = 6364136223846793005ull, p = s->step, M = 1, P = 0; for (int i = 0; i < 64 && n; ++i, n >>= 1) { if (n & 1) { M *= m; P = P * m + p; } p *= m + 1; m *= m; } s->state = M * s->state + P; }     /* n steps at once */
inline void curand_init(unsigned long long seed, unsigned long long stream, unsigned long long offset, curandState* s) { s->step = stream * 2 + 1; s->state = (seed + s->step) * 6364136223846793005ull + s->step; s->has_spare = 0; s->spare = 0; curand(s); c2m_skip(offset, s); }
inline float curand_uniform(curandState* s) { return ((curand(s) >> 9) + 1) * 0x1p-23f; }
inline float2 curand_normal2(curandState* s) { const float r = sqrtf(-2 * logf(curand_uniform(s))), a = 6.2831853f * curand_uniform(s); return make_float2(r * cosf(a), r * sinf(a)); }
inline float curand_normal(curandState* s) { if (s->has_spare) { s->has_spare = 0; return s->spare; } const float2 n = curand_normal2(s); s->spare = n.y; s->has_spare = 1; return n.x; }
inline float4 curand_uniform4(curandState* s) { const float a = curand_uniform(s), b = curand_uniform(s), c = curand_uniform(s); return make_float4(a, b, c, curand_uniform(s)); }
inline uint4 curand4(curandState* s) { const unsigned a = curand(s), b = curand(s), c = curand(s); return make_uint4(a, b, c, curand(s)); }
#endif
