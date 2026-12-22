/* cuda_bf16.h for macOS. Part of cuda2metal (MIT License). On the GPU, __nv_bfloat16 is Metal's bfloat. */
#pragma once
#include "cuda_runtime.h"
struct __nv_bfloat16 {
    unsigned short __x;
    __nv_bfloat16() = default;
#ifdef C2M_PARSE
    __host__ __device__ __nv_bfloat16(float); __host__ __device__ __nv_bfloat16(double); __host__ __device__ __nv_bfloat16(int);
    __host__ __device__ operator float() const;
    __host__ __device__ __nv_bfloat16& operator+=(__nv_bfloat16); __host__ __device__ __nv_bfloat16& operator-=(__nv_bfloat16); __host__ __device__ __nv_bfloat16& operator*=(__nv_bfloat16); __host__ __device__ __nv_bfloat16& operator/=(__nv_bfloat16);
#else
    __nv_bfloat16(float f) {                         /* round to nearest even, NaN stays NaN */
        uint32_t u; memcpy(&u, &f, 4);
        if (f != f) { __x = 0x7fff; return; }
        u += 0x7fff + ((u >> 16) & 1);
        __x = (unsigned short)(u >> 16);
    }
    __nv_bfloat16(double f) : __nv_bfloat16(c2m::odd(f)) {}
    __nv_bfloat16(int f) : __nv_bfloat16((float)f) {}
    operator float() const { const uint32_t u = (uint32_t)__x << 16; float f; memcpy(&f, &u, 4); return f; }
    __nv_bfloat16& operator+=(__nv_bfloat16 b) { return *this = __nv_bfloat16((float)*this + (float)b); }
    __nv_bfloat16& operator-=(__nv_bfloat16 b) { return *this = __nv_bfloat16((float)*this - (float)b); }
    __nv_bfloat16& operator*=(__nv_bfloat16 b) { return *this = __nv_bfloat16((float)*this * (float)b); }
    __nv_bfloat16& operator/=(__nv_bfloat16 b) { return *this = __nv_bfloat16((float)*this / (float)b); }
#endif
};
struct __attribute__((aligned(4))) __nv_bfloat162 { __nv_bfloat16 x, y; };
#ifdef C2M_PARSE
#define C2M_B(decl, expr) __host__ __device__ decl;
#else
#define C2M_B(decl, expr) inline decl { return expr; }
#endif
C2M_B(__nv_bfloat16 operator+(__nv_bfloat16 a, __nv_bfloat16 b), __nv_bfloat16((float)a + (float)b))
C2M_B(__nv_bfloat16 operator-(__nv_bfloat16 a, __nv_bfloat16 b), __nv_bfloat16((float)a - (float)b))
C2M_B(__nv_bfloat16 operator*(__nv_bfloat16 a, __nv_bfloat16 b), __nv_bfloat16((float)a * (float)b))
C2M_B(__nv_bfloat16 operator/(__nv_bfloat16 a, __nv_bfloat16 b), __nv_bfloat16((float)a / (float)b))
C2M_B(__nv_bfloat16 operator-(__nv_bfloat16 a), __nv_bfloat16(-(float)a))
C2M_B(__nv_bfloat16 __float2bfloat16(float f), __nv_bfloat16(f))
C2M_B(__nv_bfloat16 __float2bfloat16_rn(float f), __nv_bfloat16(f))
C2M_B(__nv_bfloat16 __double2bfloat16(double f), __nv_bfloat16(f))
C2M_B(float __bfloat162float(__nv_bfloat16 h), (float)h)
C2M_B(unsigned short __bfloat16_as_ushort(__nv_bfloat16 h), h.__x)
#ifdef C2M_PARSE
__host__ __device__ __nv_bfloat16 __ushort_as_bfloat16(unsigned short); __host__ __device__ float2 __bfloat1622float2(__nv_bfloat162); __host__ __device__ __nv_bfloat162 __float22bfloat162_rn(float2); __host__ __device__ __nv_bfloat162 __floats2bfloat162_rn(float, float);
__host__ __device__ __nv_bfloat162 __float2bfloat162_rn(float); __host__ __device__ __nv_bfloat162 __halves2bfloat162(__nv_bfloat16, __nv_bfloat16); __host__ __device__ __nv_bfloat162 __bfloat162bfloat162(__nv_bfloat16); __host__ __device__ float __low2float(__nv_bfloat162); __host__ __device__ float __high2float(__nv_bfloat162);
__host__ __device__ __nv_bfloat162 __hadd2(__nv_bfloat162, __nv_bfloat162); __host__ __device__ __nv_bfloat162 __hmul2(__nv_bfloat162, __nv_bfloat162); __host__ __device__ __nv_bfloat162 __hsub2(__nv_bfloat162, __nv_bfloat162); __host__ __device__ __nv_bfloat162 __hfma2(__nv_bfloat162, __nv_bfloat162, __nv_bfloat162);
__host__ __device__ __nv_bfloat16 __hadd(__nv_bfloat16, __nv_bfloat16); __host__ __device__ __nv_bfloat16 __hmul(__nv_bfloat16, __nv_bfloat16); __host__ __device__ __nv_bfloat16 __hfma(__nv_bfloat16, __nv_bfloat16, __nv_bfloat16);
__host__ __device__ __nv_bfloat162 operator+(__nv_bfloat162, __nv_bfloat162); __host__ __device__ __nv_bfloat162 operator*(__nv_bfloat162, __nv_bfloat162);
#else
inline __nv_bfloat16 __ushort_as_bfloat16(unsigned short x) { __nv_bfloat16 h; h.__x = x; return h; }
inline float2 __bfloat1622float2(__nv_bfloat162 a) { return make_float2((float)a.x, (float)a.y); }
inline __nv_bfloat162 __floats2bfloat162_rn(float a, float b) { __nv_bfloat162 r; r.x = a; r.y = b; return r; }
inline __nv_bfloat162 __float22bfloat162_rn(float2 a) { return __floats2bfloat162_rn(a.x, a.y); }
inline __nv_bfloat162 __float2bfloat162_rn(float a) { return __floats2bfloat162_rn(a, a); }
inline __nv_bfloat162 __halves2bfloat162(__nv_bfloat16 a, __nv_bfloat16 b) { __nv_bfloat162 r; r.x = a; r.y = b; return r; }
inline __nv_bfloat162 __bfloat162bfloat162(__nv_bfloat16 a) { return __halves2bfloat162(a, a); }
inline __nv_bfloat16 __hadd(__nv_bfloat16 a, __nv_bfloat16 b) { return a + b; }
inline __nv_bfloat16 __hmul(__nv_bfloat16 a, __nv_bfloat16 b) { return a * b; }
inline __nv_bfloat162 __hadd2(__nv_bfloat162 a, __nv_bfloat162 b) { return __halves2bfloat162(a.x + b.x, a.y + b.y); }
inline __nv_bfloat162 __hsub2(__nv_bfloat162 a, __nv_bfloat162 b) { return __halves2bfloat162(a.x - b.x, a.y - b.y); }
inline __nv_bfloat162 __hmul2(__nv_bfloat162 a, __nv_bfloat162 b) { return __halves2bfloat162(a.x * b.x, a.y * b.y); }
#endif
#undef C2M_B
#include "c2m_half.h"
C2M_HALF_BF16(__nv_bfloat16, __nv_bfloat162, __halves2bfloat162)
C2M_HALF_BOTH(__nv_bfloat16, __nv_bfloat162, __halves2bfloat162)
C2M_HALF_CASTS(__nv_bfloat16, __bfloat162, 2bfloat16)
typedef __nv_bfloat16 nv_bfloat16;
typedef __nv_bfloat162 nv_bfloat162;
