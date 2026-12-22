/* Declarations only: lets clang read CUDA device code without the CUDA toolkit. Never compiled into anything. */
#pragma once
#define C2M_D __device__
#define C2M_DT template <class T> __device__
extern __device__ const uint3 threadIdx, blockIdx;
extern __device__ const dim3 blockDim, gridDim;
extern __device__ const int warpSize;
C2M_D void __syncthreads(); C2M_D void __syncwarp(unsigned = 0xffffffffu);
C2M_D int __syncthreads_count(int); C2M_D int __syncthreads_and(int); C2M_D int __syncthreads_or(int);
C2M_D void __threadfence(); C2M_D void __threadfence_block(); C2M_D void __threadfence_system();
#define C2M_AT(N, T) C2M_D T N(T* p, T v); C2M_D T N(volatile T* p, T v); C2M_D T N##_block(T* p, T v); C2M_D T N##_block(volatile T* p, T v); C2M_D T N##_system(T* p, T v); C2M_D T N##_system(volatile T* p, T v);
#define C2M_ATC(N, T) C2M_D T N(T* p, T c, T v); C2M_D T N(volatile T* p, T c, T v);
#define C2M_ATI(T) C2M_AT(atomicAdd, T) C2M_AT(atomicSub, T) C2M_AT(atomicExch, T) C2M_AT(atomicMin, T) C2M_AT(atomicMax, T) C2M_AT(atomicAnd, T) C2M_AT(atomicOr, T) C2M_AT(atomicXor, T) \
    C2M_ATC(atomicCAS, T) C2M_ATC(atomicCAS_block, T) C2M_ATC(atomicCAS_system, T)
C2M_ATI(int) C2M_ATI(unsigned int) C2M_ATI(unsigned long long) C2M_ATI(long long) C2M_ATI(unsigned long) C2M_ATI(long) C2M_ATI(short) C2M_ATI(unsigned short)     /* 16 bits: declared to be refused with a clear message */
C2M_AT(atomicAdd, float) C2M_AT(atomicAdd, double) C2M_AT(atomicSub, float) C2M_AT(atomicExch, float) C2M_AT(atomicMin, float) C2M_AT(atomicMax, float)
C2M_AT(atomicMin, double) C2M_AT(atomicMax, double) C2M_AT(atomicInc, unsigned int) C2M_AT(atomicDec, unsigned int) C2M_ATC(atomicCAS, float)
C2M_D unsigned short atomicCAS(unsigned short* p, unsigned short c, unsigned short v);
C2M_DT T __shfl_sync(unsigned m, T v, int src, int w = 32); C2M_DT T __shfl_down_sync(unsigned m, T v, unsigned d, int w = 32);
C2M_DT T __shfl_up_sync(unsigned m, T v, unsigned d, int w = 32); C2M_DT T __shfl_xor_sync(unsigned m, T v, unsigned x, int w = 32);
C2M_DT T __shfl(T v, int src, int w = 32); C2M_DT T __shfl_down(T v, unsigned d, int w = 32); C2M_DT T __shfl_up(T v, unsigned d, int w = 32); C2M_DT T __shfl_xor(T v, unsigned x, int w = 32);
C2M_D unsigned __ballot_sync(unsigned m, int p); C2M_D int __any_sync(unsigned m, int p); C2M_D int __all_sync(unsigned m, int p);
C2M_D unsigned __ballot(int p); C2M_D int __any(int p); C2M_D int __all(int p); C2M_D unsigned __activemask();
C2M_DT unsigned __match_any_sync(unsigned m, T v); C2M_DT unsigned __match_all_sync(unsigned m, T v, int* same);
#undef C2M_D
#define C2M_D __host__ __device__   /* plain arithmetic: shared functions may call these too */
C2M_D int __popc(unsigned); C2M_D int __popcll(unsigned long long); C2M_D int __clz(int); C2M_D int __clzll(long long); C2M_D int __ffs(int); C2M_D int __ffsll(long long);
C2M_D unsigned __brev(unsigned); C2M_D unsigned long long __brevll(unsigned long long); C2M_D int __mul24(int, int); C2M_D unsigned __umul24(unsigned, unsigned);
C2M_D int __mulhi(int, int); C2M_D unsigned __umulhi(unsigned, unsigned); C2M_D long long __mul64hi(long long, long long); C2M_D unsigned long long __umul64hi(unsigned long long, unsigned long long);
C2M_D unsigned __sad(int, int, unsigned); C2M_D unsigned __usad(unsigned, unsigned, unsigned); C2M_D unsigned __byte_perm(unsigned, unsigned, unsigned);
C2M_D unsigned __funnelshift_l(unsigned, unsigned, unsigned); C2M_D unsigned __funnelshift_r(unsigned, unsigned, unsigned);
C2M_D int __float_as_int(float); C2M_D unsigned __float_as_uint(float); C2M_D float __int_as_float(int); C2M_D float __uint_as_float(unsigned);
C2M_D long long __double_as_longlong(double); C2M_D double __longlong_as_double(long long); C2M_D int __double2hiint(double); C2M_D int __double2loint(double); C2M_D double __hiloint2double(int, int);
C2M_DT T __ldg(const T* p);
#undef C2M_D
#define C2M_D __device__
#define C2M_DF1(N) C2M_D float N(float);
#define C2M_DF2(N) C2M_D float N(float, float);
C2M_DF1(__sinf) C2M_DF1(__cosf) C2M_DF1(__tanf) C2M_DF1(__expf) C2M_DF1(__exp10f) C2M_DF1(__logf) C2M_DF1(__log2f) C2M_DF1(__log10f) C2M_DF1(__saturatef) C2M_DF1(__frsqrt_rn) 
C2M_DF2(__powf) C2M_DF2(__fdividef) 
C2M_D void __sincosf(float, float*, float*);
C2M_HD float rsqrtf(float) { return 0; } C2M_HD double rsqrt(double) { return 0; } C2M_HD float rcbrtf(float) { return 0; } C2M_HD double rcbrt(double) { return 0; }
C2M_HD float exp10f(float) { return 0; } C2M_HD double exp10(double) { return 0; } C2M_HD float sinpif(float) { return 0; } C2M_HD float cospif(float) { return 0; } C2M_HD double sinpi(double) { return 0; } C2M_HD double cospi(double) { return 0; }
C2M_HD double erfinv(double) { return 0; } C2M_HD float erfinvf(float) { return 0; } C2M_HD double erfcinv(double) { return 0; } C2M_HD float erfcinvf(float) { return 0; } C2M_HD double erfcx(double) { return 0; } C2M_HD float erfcxf(float) { return 0; } C2M_HD double normcdf(double) { return 0; } C2M_HD float normcdff(float) { return 0; } C2M_HD double normcdfinv(double) { return 0; } C2M_HD float normcdfinvf(float) { return 0; }
C2M_HD double rhypot(double, double) { return 0; } C2M_HD float rhypotf(float, float) { return 0; } C2M_HD double norm3d(double, double, double) { return 0; } C2M_HD float norm3df(float, float, float) { return 0; } C2M_HD double norm4d(double, double, double, double) { return 0; } C2M_HD float norm4df(float, float, float, float) { return 0; }
C2M_HD double rnorm3d(double, double, double) { return 0; } C2M_HD float rnorm3df(float, float, float) { return 0; } C2M_HD double rnorm4d(double, double, double, double) { return 0; } C2M_HD float rnorm4df(float, float, float, float) { return 0; } C2M_HD void sincospi(double, double*, double*) {}
C2M_HD void sincosf(float, float*, float*) {} C2M_HD void sincos(double, double*, double*) {} C2M_HD void sincospif(float, float*, float*) {}
C2M_D long long clock64(); C2M_D int clock(); C2M_D void __trap(); C2M_D void __nanosleep(unsigned);
C2M_HD int min(int a, int) { return a; } C2M_HD unsigned min(unsigned a, unsigned) { return a; } C2M_HD unsigned min(int, unsigned a) { return a; } C2M_HD unsigned min(unsigned a, int) { return a; }
C2M_HD long min(long a, long) { return a; } C2M_HD unsigned long min(unsigned long a, unsigned long) { return a; } C2M_HD long long min(long long a, long long) { return a; } C2M_HD unsigned long long min(unsigned long long a, unsigned long long) { return a; }
C2M_HD float min(float a, float) { return a; } C2M_HD double min(double a, double) { return a; } C2M_HD double min(float, double a) { return a; } C2M_HD double min(double a, float) { return a; }
C2M_HD int max(int a, int) { return a; } C2M_HD unsigned max(unsigned a, unsigned) { return a; } C2M_HD unsigned max(int, unsigned a) { return a; } C2M_HD unsigned max(unsigned a, int) { return a; }
C2M_HD long max(long a, long) { return a; } C2M_HD unsigned long max(unsigned long a, unsigned long) { return a; } C2M_HD long long max(long long a, long long) { return a; } C2M_HD unsigned long long max(unsigned long long a, unsigned long long) { return a; }
C2M_HD float max(float a, float) { return a; } C2M_HD double max(double a, double) { return a; } C2M_HD double max(float, double a) { return a; } C2M_HD double max(double a, float) { return a; }
C2M_DT T tex1D(cudaTextureObject_t, float); C2M_DT T tex2D(cudaTextureObject_t, float, float); C2M_DT T tex2DLod(cudaTextureObject_t, float, float, float); C2M_DT T tex3D(cudaTextureObject_t, float, float, float); C2M_DT T tex1Dfetch(cudaTextureObject_t, int);
#undef C2M_AT
#undef C2M_ATI
#undef C2M_DF1
#undef C2M_DF2
/* math.h on the device: clang keeps host and device versions apart, and only the host ones come from the SDK */
__device__ float sqrtf(float);
__device__ double sqrt(double);
__device__ float sqrt(float);
__device__ float expf(float);
__device__ double exp(double);
__device__ float exp(float);
__device__ float exp2f(float);
__device__ double exp2(double);
__device__ float exp2(float);
__device__ float expm1f(float);
__device__ double expm1(double);
__device__ float expm1(float);
__device__ float logf(float);
__device__ double log(double);
__device__ float log(float);
__device__ float log2f(float);
__device__ double log2(double);
__device__ float log2(float);
__device__ float log10f(float);
__device__ double log10(double);
__device__ float log10(float);
__device__ float log1pf(float);
__device__ double log1p(double);
__device__ float log1p(float);
__device__ float sinf(float);
__device__ double sin(double);
__device__ float sin(float);
__device__ float cosf(float);
__device__ double cos(double);
__device__ float cos(float);
__device__ float tanf(float);
__device__ double tan(double);
__device__ float tan(float);
__device__ float asinf(float);
__device__ double asin(double);
__device__ float asin(float);
__device__ float acosf(float);
__device__ double acos(double);
__device__ float acos(float);
__device__ float atanf(float);
__device__ double atan(double);
__device__ float atan(float);
__device__ float sinhf(float);
__device__ double sinh(double);
__device__ float sinh(float);
__device__ float coshf(float);
__device__ double cosh(double);
__device__ float cosh(float);
__device__ float tanhf(float);
__device__ double tanh(double);
__device__ float tanh(float);
__device__ float asinhf(float);
__device__ double asinh(double);
__device__ float asinh(float);
__device__ float acoshf(float);
__device__ double acosh(double);
__device__ float acosh(float);
__device__ float atanhf(float);
__device__ double atanh(double);
__device__ float atanh(float);
__device__ float floorf(float);
__device__ double floor(double);
__device__ float floor(float);
__device__ float ceilf(float);
__device__ double ceil(double);
__device__ float ceil(float);
__device__ float truncf(float);
__device__ double trunc(double);
__device__ float trunc(float);
__device__ float roundf(float);
__device__ double round(double);
__device__ float round(float);
__device__ float rintf(float);
__device__ double rint(double);
__device__ float rint(float);
__device__ float nearbyintf(float);
__device__ double nearbyint(double);
__device__ float nearbyint(float);
__device__ float fabsf(float);
__device__ double fabs(double);
__device__ float fabs(float);
__device__ float cbrtf(float);
__device__ double cbrt(double);
__device__ float cbrt(float);
__device__ float erff(float);
__device__ double erf(double);
__device__ float erf(float);
__device__ float erfcf(float);
__device__ double erfc(double);
__device__ float erfc(float);
__device__ float lgammaf(float);
__device__ double lgamma(double);
__device__ float lgamma(float);
__device__ float tgammaf(float);
__device__ double tgamma(double);
__device__ float tgamma(float);
__device__ float logbf(float);
__device__ double logb(double);
__device__ float logb(float);
__device__ float powf(float, float);
__device__ double pow(double, double);
__device__ float pow(float, float);
__device__ float atan2f(float, float);
__device__ double atan2(double, double);
__device__ float atan2(float, float);
__device__ float fmodf(float, float);
__device__ double fmod(double, double);
__device__ float fmod(float, float);
__device__ float fminf(float, float);
__device__ double fmin(double, double);
__device__ float fmin(float, float);
__device__ float fmaxf(float, float);
__device__ double fmax(double, double);
__device__ float fmax(float, float);
__device__ float hypotf(float, float);
__device__ double hypot(double, double);
__device__ float hypot(float, float);
__device__ float copysignf(float, float);
__device__ double copysign(double, double);
__device__ float copysign(float, float);
__device__ float fdimf(float, float);
__device__ double fdim(double, double);
__device__ float fdim(float, float);
__device__ float remainderf(float, float);
__device__ double remainder(double, double);
__device__ float remainder(float, float);
__device__ float nextafterf(float, float);
__device__ double nextafter(double, double);
__device__ float nextafter(float, float);
__device__ double pow(double, int);
__device__ float pow(float, int);
__device__ double pow(float, double);
__device__ double pow(double, float);
__device__ double pow(int, int);
__device__ double pow(int, double);
__device__ double fmax(float, double);
__device__ double fmax(double, float);
__device__ double fmin(float, double);
__device__ double fmin(double, float);
__device__ double sqrt(int);
__device__ double sqrt(unsigned);
__device__ double sqrt(long);
__device__ double sqrt(unsigned long);
__device__ double log(int);
__device__ double log2(int);
__device__ double exp(int);
__device__ double floor(int);
__device__ double ceil(int);
__device__ double cos(int);
__device__ double sin(int);
__device__ double fabs(int);
__device__ int abs(int);
__device__ long abs(long);
__device__ long long abs(long long);
__device__ float abs(float);
__device__ double abs(double);
__device__ long labs(long);
__device__ long long llabs(long long);
__device__ float fmaf(float, float, float);
__device__ double fma(double, double, double);
__device__ float fma(float, float, float);
__device__ float ldexpf(float, int);
__device__ double ldexp(double, int);
__device__ float ldexp(float, int);
__device__ float scalbnf(float, int);
__device__ double scalbn(double, int);
__device__ float frexpf(float, int*);
__device__ double frexp(double, int*);
__device__ float frexp(float, int*);
__device__ float modff(float, float*);
__device__ double modf(double, double*);
__device__ float modf(float, float*);
__device__ int ilogbf(float); __device__ int ilogb(double); __device__ int ilogb(float); __device__ float scalblnf(float, long); __device__ double scalbln(double, long); __device__ float scalbln(float, long);
__device__ long long llrintf(float); __device__ long long llrint(double); __device__ long long llrint(float); __device__ long long llroundf(float); __device__ long long llround(double); __device__ long long llround(float);
__device__ long lrintf(float);
__device__ long lrint(double);
__device__ long lroundf(float);
__device__ long lround(double);
__device__ long lround(float);
__device__ long lrint(float);
__device__ float nanf(const char*);
__device__ double nan(const char*);
__device__ bool isnan(float);
__device__ bool isnan(double);
__device__ bool isinf(float);
__device__ bool isinf(double);
__device__ bool isfinite(float);
__device__ bool isfinite(double);
__device__ bool signbit(float);
__device__ bool signbit(double);
__device__ void* memcpy(void*, const void*, size_t);
__device__ void* memset(void*, int, size_t);
__device__ int printf(const char*, ...);
__device__ void* malloc(size_t);
__device__ void free(void*);
__device__ void __assert_fail(const char*, const char*, unsigned, const char*);
__device__ void exit(int);
__device__ void abort();
namespace std {
using ::abs; using ::acos; using ::acosf; using ::acosh; using ::acoshf; using ::asin; using ::asinf; using ::asinh; using ::asinhf; using ::atan; using ::atan2; using ::atan2f; using ::atanf; using ::atanh; using ::atanhf; using ::cbrt; using ::cbrtf; using ::ceil; using ::ceilf; using ::copysign; using ::copysignf; using ::cos; using ::cosf; using ::cosh; using ::coshf; using ::erf; using ::erfc; using ::erfcf; using ::erff; using ::exp; using ::exp2; using ::exp2f; using ::expf; using ::expm1; using ::expm1f; using ::fabs; using ::fabsf; using ::fdim; using ::fdimf; using ::floor; using ::floorf; using ::fma; using ::fmaf; using ::fmax; using ::fmaxf; using ::fmin; using ::fminf; using ::fmod; using ::fmodf; using ::frexp; using ::frexpf; using ::hypot; using ::hypotf; using ::isfinite; using ::isinf; using ::isnan; using ::labs; using ::ldexp; using ::ldexpf; using ::lgamma; using ::lgammaf; using ::llabs; using ::log; using ::log10; using ::log10f; using ::log1p; using ::log1pf; using ::log2; using ::log2f; using ::logb; using ::logbf; using ::logf; using ::lrint; using ::lrintf; using ::lround; using ::lroundf; using ::memcpy; using ::memset; using ::modf; using ::modff; using ::nan; using ::nanf; using ::nearbyint; using ::nearbyintf; using ::nextafter; using ::nextafterf; using ::pow; using ::powf; using ::remainder; using ::remainderf; using ::rint; using ::rintf; using ::round; using ::roundf; using ::scalbn; using ::scalbnf; using ::signbit; using ::sin; using ::sinf; using ::sinh; using ::sinhf; using ::sqrt; using ::sqrtf; using ::tan; using ::tanf; using ::tanh; using ::tanhf; using ::tgamma; using ::tgammaf; using ::trunc; using ::truncf;
}
__device__ float __fabsf(float);
template <class T> __device__ T __nv_atomic_load_n(T* p, int); template <class T> __device__ void __nv_atomic_store_n(T* p, T v, int);
C2M_DT T __ldcg(const T*); C2M_DT T __ldcs(const T*); C2M_DT void __stcg(T*, T); C2M_DT void __stcs(T*, T);
__device__ void __assert_rtn(const char*, const char*, int, const char*);
__device__ unsigned long long atomicMax_system(unsigned long long*, unsigned long long); __device__ int atomicMax_system(int*, int); __device__ int atomicMin_system(int*, int); __device__ unsigned atomicMax_system(unsigned*, unsigned); __device__ unsigned atomicMin_system(unsigned*, unsigned);
