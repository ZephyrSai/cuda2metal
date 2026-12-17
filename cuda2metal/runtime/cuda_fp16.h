/* cuda_fp16.h for macOS. Part of cuda2metal (MIT License). On the GPU, __half is Metal's half. */
#pragma once
#include "cuda_runtime.h"
struct __half {
    unsigned short __x;
    __half() = default;
#ifdef C2M_PARSE
    __host__ __device__ __half(float); __host__ __device__ __half(double); __host__ __device__ __half(int); __host__ __device__ __half(unsigned); __host__ __device__ __half(long long);
    __host__ __device__ operator float() const;
    __host__ __device__ __half& operator+=(__half); __host__ __device__ __half& operator-=(__half); __host__ __device__ __half& operator*=(__half); __host__ __device__ __half& operator/=(__half);
#else
    __half(float f) { const __fp16 h = f; memcpy(&__x, &h, 2); }
    __half(double f) : __half((float)f) {}
    __half(int f) : __half((float)f) {}
    __half(unsigned f) : __half((float)f) {}
    operator float() const { __fp16 h; memcpy(&h, &__x, 2); return h; }
    __half& operator+=(__half b) { return *this = __half((float)*this + (float)b); }
    __half& operator-=(__half b) { return *this = __half((float)*this - (float)b); }
    __half& operator*=(__half b) { return *this = __half((float)*this * (float)b); }
    __half& operator/=(__half b) { return *this = __half((float)*this / (float)b); }
#endif
};
struct __attribute__((aligned(4))) __half2 { __half x, y; };
typedef __half half;
typedef __half2 half2;
#ifdef C2M_PARSE
#define C2M_H(decl, expr) __host__ __device__ decl;
#else
#define C2M_H(decl, expr) inline decl { return expr; }
#endif
C2M_H(__half operator+(__half a, __half b), __half((float)a + (float)b))
C2M_H(__half operator-(__half a, __half b), __half((float)a - (float)b))
C2M_H(__half operator*(__half a, __half b), __half((float)a * (float)b))
C2M_H(__half operator/(__half a, __half b), __half((float)a / (float)b))
C2M_H(__half operator-(__half a), __half(-(float)a))
C2M_H(__half __float2half(float f), __half(f))
C2M_H(__half __float2half_rn(float f), __half(f))
C2M_H(__half __double2half(double f), __half(f))
C2M_H(float __half2float(__half h), (float)h)
C2M_H(double __half2double(__half h), (double)(float)h)
C2M_H(unsigned short __half_as_ushort(__half h), h.__x)
#ifdef C2M_PARSE
__host__ __device__ __half __ushort_as_half(unsigned short); __host__ __device__ __half2 __halves2half2(__half, __half); __host__ __device__ __half2 __floats2half2_rn(float, float);
__host__ __device__ __half2 __float2half2_rn(float); __host__ __device__ __half2 __float22half2_rn(float2); __host__ __device__ float2 __half22float2(__half2); __host__ __device__ __half2 make_half2(__half, __half);
__host__ __device__ __half2 __half2half2(__half); __host__ __device__ __half __low2half(__half2); __host__ __device__ __half __high2half(__half2); __host__ __device__ float __low2float(__half2); __host__ __device__ float __high2float(__half2);
#define C2M_HH1(N) __host__ __device__ __half N(__half); __host__ __device__ __half2 N##2(__half2);
#define C2M_HH2(N) __host__ __device__ __half N(__half, __half); __host__ __device__ __half2 N##2(__half2, __half2);
C2M_HH2(__hadd) C2M_HH2(__hsub) C2M_HH2(__hmul) C2M_HH2(__hdiv) C2M_HH1(__hneg) __host__ __device__ __half __hfma(__half, __half, __half); __host__ __device__ __half2 __hfma2(__half2, __half2, __half2);
__device__ __half2 __hmin2(__half2, __half2); __device__ __half2 __hmax2(__half2, __half2); __device__ __half __hmin(__half, __half); __device__ __half __hmax(__half, __half);
__device__ __half hsqrt(__half); __device__ __half hexp(__half); __device__ __half hlog(__half); __device__ __half hsin(__half); __device__ __half hcos(__half); __device__ __half hrsqrt(__half); __device__ __half hrcp(__half); __device__ __half hfloor(__half); __device__ __half hceil(__half); __device__ __half habs(__half); __device__ __half htanh(__half);
__host__ __device__ __half2 operator+(__half2, __half2); __host__ __device__ __half2 operator-(__half2, __half2); __host__ __device__ __half2 operator*(__half2, __half2); __host__ __device__ __half2 operator/(__half2, __half2);
__host__ __device__ __half2 operator-(__half2); __host__ __device__ int __half2int_rn(__half); __host__ __device__ __half __int2half_rn(int); __host__ __device__ __half2& operator+=(__half2&, __half2); __host__ __device__ __half2& operator*=(__half2&, __half2); __host__ __device__ bool __hisnan(__half); __host__ __device__ int __hisinf(__half); __device__ __half hsqrt(__half);
__device__ __half max(__half, __half); __device__ __half min(__half, __half); __device__ __half fma(__half, __half, __half); __device__ __half sqrt(__half); __device__ __half exp(__half); __device__ __half fabs(__half); __device__ __half tanh(__half);
#else
inline __half __ushort_as_half(unsigned short x) { __half h; h.__x = x; return h; }
inline __half2 __halves2half2(__half a, __half b) { __half2 r; r.x = a; r.y = b; return r; }
inline __half2 make_half2(__half a, __half b) { return __halves2half2(a, b); }
inline __half2 __floats2half2_rn(float a, float b) { return __halves2half2(__half(a), __half(b)); }
inline __half2 __float2half2_rn(float a) { return __floats2half2_rn(a, a); }
inline __half2 __float22half2_rn(float2 a) { return __floats2half2_rn(a.x, a.y); }
inline float2 __half22float2(__half2 a) { return make_float2((float)a.x, (float)a.y); }
inline float __low2float(__half2 a) { return (float)a.x; }
inline float __high2float(__half2 a) { return (float)a.y; }
inline __half __low2half(__half2 a) { return a.x; }
inline __half __high2half(__half2 a) { return a.y; }
inline __half2 __half2half2(__half a) { return __halves2half2(a, a); }
#define C2M_PAIR(N, OP) inline __half N(__half a, __half b) { return a OP b; } inline __half2 N##2(__half2 a, __half2 b) { return __halves2half2(a.x OP b.x, a.y OP b.y); } inline __half2 operator OP(__half2 a, __half2 b) { return N##2(a, b); }
C2M_PAIR(__hadd, +) C2M_PAIR(__hsub, -) C2M_PAIR(__hmul, *) C2M_PAIR(__hdiv, /)
#undef C2M_PAIR
inline __half __hfma(__half a, __half b, __half c) { return __half((double)(float)a * (double)(float)b + (double)(float)c); }     /* exact before the one rounding that matters */
inline __half2 __hfma2(__half2 a, __half2 b, __half2 c) { return __halves2half2(__hfma(a.x, b.x, c.x), __hfma(a.y, b.y, c.y)); }
inline __half __int2half_rn(int a) { return __half(a); }
inline int __half2int_rn(__half a) { return (int)rintf((float)a); }
inline __half __hneg(__half a) { return -a; }
inline __half2 __hneg2(__half2 a) { return __halves2half2(-a.x, -a.y); }
inline __half2 operator-(__half2 a) { return __hneg2(a); }
inline __half __hmin(__half a, __half b) { return __half(fminf(a, b)); }
inline __half __hmax(__half a, __half b) { return __half(fmaxf(a, b)); }
inline __half2 __hmin2(__half2 a, __half2 b) { return __halves2half2(__hmin(a.x, b.x), __hmin(a.y, b.y)); }
inline __half2 __hmax2(__half2 a, __half2 b) { return __halves2half2(__hmax(a.x, b.x), __hmax(a.y, b.y)); }
#define C2M_HF(N, F) inline __half N(__half a) { return __half(F((float)a)); }
C2M_HF(hsqrt, sqrtf) C2M_HF(hexp, expf) C2M_HF(hlog, logf) C2M_HF(hsin, sinf) C2M_HF(hcos, cosf) C2M_HF(hfloor, floorf) C2M_HF(hceil, ceilf) C2M_HF(habs, fabsf) C2M_HF(htanh, tanhf) C2M_HF(hrsqrt, 1 / sqrtf) C2M_HF(hrcp, 1 /)
#undef C2M_HF
inline bool __hisnan(__half a) { return (float)a != (float)a; }
inline int __hisinf(__half a) { return std::isinf((float)a); }
#endif
#undef C2M_H
template <> struct c2mChannel<__half> { static const int bits = 16, n = 1; static const cudaChannelFormatKind kind = cudaChannelFormatKindFloat; };
