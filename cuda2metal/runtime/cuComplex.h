/* cuComplex.h for macOS. Part of cuda2metal (MIT License). */
#pragma once
#include "cuda_runtime.h"
typedef float2 cuFloatComplex;
typedef double2 cuDoubleComplex;
typedef cuFloatComplex cuComplex;
#define C2M_COMPLEX(C, R, MAKE, P, SQRT)                                                                                         \
    C2M_HD R cuCreal##P(C a) { return a.x; }                                                                                     \
    C2M_HD R cuCimag##P(C a) { return a.y; }                                                                                     \
    C2M_HD C cuConj##P(C a) { return MAKE(a.x, -a.y); }                                                                          \
    C2M_HD C cuCadd##P(C a, C b) { return MAKE(a.x + b.x, a.y + b.y); }                                                          \
    C2M_HD C cuCsub##P(C a, C b) { return MAKE(a.x - b.x, a.y - b.y); }                                                          \
    C2M_HD C cuCmul##P(C a, C b) { return MAKE(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x); }                                  \
    C2M_HD C cuCdiv##P(C a, C b) {                                                                                               \
        const R s = (R)1 / ((b.x < 0 ? -b.x : b.x) + (b.y < 0 ? -b.y : b.y)), px = a.x * s, py = a.y * s, qx = b.x * s, qy = b.y * s; \
        const R o = (R)1 / (qx * qx + qy * qy);                                                                                  \
        return MAKE((px * qx + py * qy) * o, (py * qx - px * qy) * o);                                                           \
    }                                                                                                                            \
    C2M_HD R cuCabs##P(C a) { return SQRT(a.x * a.x + a.y * a.y); }
C2M_COMPLEX(cuFloatComplex, float, make_float2, f, sqrtf)
C2M_COMPLEX(cuDoubleComplex, double, make_double2, , sqrt)
#undef C2M_COMPLEX
C2M_HD cuFloatComplex make_cuFloatComplex(float r, float i) { return make_float2(r, i); }
C2M_HD cuComplex make_cuComplex(float r, float i) { return make_float2(r, i); }
C2M_HD cuDoubleComplex make_cuDoubleComplex(double r, double i) { return make_double2(r, i); }
