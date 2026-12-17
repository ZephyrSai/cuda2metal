/* curand.h for macOS. Part of cuda2metal (MIT License).
 * Same interface and distributions as cuRAND, but not the same numbers: a seed gives a different sequence than on an
 * NVIDIA GPU. The host functions fill memory on the CPU. */
#pragma once
#include <random>
#include "cuda_runtime.h"
typedef enum { CURAND_STATUS_SUCCESS = 0, CURAND_STATUS_NOT_INITIALIZED = 101, CURAND_STATUS_ALLOCATION_FAILED = 102, CURAND_STATUS_TYPE_ERROR = 103 } curandStatus_t;
typedef curandStatus_t curandStatus;
typedef enum { CURAND_RNG_PSEUDO_DEFAULT = 100, CURAND_RNG_PSEUDO_XORWOW = 101, CURAND_RNG_PSEUDO_MRG32K3A = 121, CURAND_RNG_PSEUDO_MTGP32 = 141, CURAND_RNG_PSEUDO_MT19937 = 142, CURAND_RNG_PSEUDO_PHILOX4_32_10 = 161 } curandRngType_t;
typedef enum { CURAND_ORDERING_PSEUDO_BEST = 100, CURAND_ORDERING_PSEUDO_DEFAULT = 101, CURAND_ORDERING_PSEUDO_LEGACY = 103 } curandOrdering_t;
typedef struct c2mRandom { std::mt19937_64 g; }* curandGenerator_t;
inline curandStatus_t curandCreateGenerator(curandGenerator_t* g, curandRngType_t) { *g = new c2mRandom; return CURAND_STATUS_SUCCESS; }
inline curandStatus_t curandCreateGeneratorHost(curandGenerator_t* g, curandRngType_t t) { return curandCreateGenerator(g, t); }
inline curandStatus_t curandDestroyGenerator(curandGenerator_t g) { delete g; return CURAND_STATUS_SUCCESS; }
inline curandStatus_t curandSetPseudoRandomGeneratorSeed(curandGenerator_t g, unsigned long long s) { g->g.seed(s); return CURAND_STATUS_SUCCESS; }
inline curandStatus_t curandSetGeneratorOffset(curandGenerator_t g, unsigned long long n) { g->g.discard(n); return CURAND_STATUS_SUCCESS; }
inline curandStatus_t curandSetGeneratorOrdering(curandGenerator_t, curandOrdering_t) { return CURAND_STATUS_SUCCESS; }
inline curandStatus_t curandSetStream(curandGenerator_t, cudaStream_t) { return CURAND_STATUS_SUCCESS; }
#define C2M_RAND(N, T, E) inline curandStatus_t N(curandGenerator_t g, T* p, size_t n) { if (cudaDeviceSynchronize()) return CURAND_STATUS_NOT_INITIALIZED; for (size_t i = 0; i < n; ++i) p[i] = E; return CURAND_STATUS_SUCCESS; }
C2M_RAND(curandGenerate, unsigned int, (unsigned)(g->g() >> 32))
C2M_RAND(curandGenerateLongLong, unsigned long long, g->g())
C2M_RAND(curandGenerateUniform, float, ((g->g() >> 41) + 1) * 0x1p-23f)               /* above 0, up to 1, like cuRAND */
C2M_RAND(curandGenerateUniformDouble, double, ((g->g() >> 11) + 1) * 0x1p-53)
#undef C2M_RAND
template <class T> inline curandStatus_t c2m_normal(curandGenerator_t g, T* p, size_t n, T mean, T dev) { if (cudaDeviceSynchronize()) return CURAND_STATUS_NOT_INITIALIZED; std::normal_distribution<T> d(mean, dev); for (size_t i = 0; i < n; ++i) p[i] = d(g->g); return CURAND_STATUS_SUCCESS; }
inline curandStatus_t curandGenerateNormal(curandGenerator_t g, float* p, size_t n, float m, float s) { return c2m_normal(g, p, n, m, s); }
inline curandStatus_t curandGenerateNormalDouble(curandGenerator_t g, double* p, size_t n, double m, double s) { return c2m_normal(g, p, n, m, s); }
