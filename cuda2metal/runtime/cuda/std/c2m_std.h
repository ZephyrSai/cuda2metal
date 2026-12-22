/* cuda::std, the part of the C++ standard library that works inside kernels. Part of cuda2metal (MIT License).
 * This is ordinary CUDA C++: what a kernel uses of it goes through the translator like your own code, so that an
 * array in GPU memory, in shared memory and in a register each get the version they need. Everything that is already
 * constexpr or maths in std:: is simply taken from there. */
#pragma once
#include "../../cuda_runtime.h"
#include <algorithm>
#include <climits>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <tuple>
#include <type_traits>
#include <utility>
#ifndef _CCCL_HOST_DEVICE
#define _CCCL_HOST_DEVICE __host__ __device__
#define _CCCL_DEVICE __device__
#define _CCCL_HOST __host__
#define _CCCL_FORCEINLINE inline
#define _CCCL_API __host__ __device__ inline
#define _CCCL_TRIVIAL_API __host__ __device__ inline
#endif
#define C2M_STD __host__ __device__ inline
#define C2M_MEMBER __host__ __device__

namespace cuda { namespace std {
using namespace ::std;
using ::std::abs; using ::std::exp; using ::std::log; using ::std::sqrt; using ::std::pow; using ::std::sin; using ::std::cos; using ::std::swap;

/* ------------------------------------------------------------------ utility */
template <class T, class U> C2M_STD T exchange(T& object, U value) { T old = object; object = value; return old; }
template <class A, class B> struct pair {
    typedef A first_type;
    typedef B second_type;
    A first;
    B second;
    C2M_MEMBER pair() : first(), second() {}
    C2M_MEMBER pair(const A& a, const B& b) : first(a), second(b) {}
};
template <class A, class B> C2M_STD pair<A, B> make_pair(A a, B b) { return pair<A, B>(a, b); }
template <class A, class B> C2M_STD bool operator==(const pair<A, B>& a, const pair<A, B>& b) { return a.first == b.first && a.second == b.second; }
template <class A, class B> C2M_STD bool operator!=(const pair<A, B>& a, const pair<A, B>& b) { return !(a == b); }
template <class A, class B> C2M_STD bool operator<(const pair<A, B>& a, const pair<A, B>& b) { return a.first < b.first || (!(b.first < a.first) && a.second < b.second); }

/* ------------------------------------------------------------------ array */
template <class T, ::std::size_t N> struct array {
    typedef T value_type;
    T elems[N];
    C2M_MEMBER T& operator[](::std::size_t i) { return elems[i]; }
    C2M_MEMBER const T& operator[](::std::size_t i) const { return elems[i]; }
    C2M_MEMBER T& at(::std::size_t i) { return elems[i]; }
    C2M_MEMBER const T& at(::std::size_t i) const { return elems[i]; }
    C2M_MEMBER T& front() { return elems[0]; }
    C2M_MEMBER const T& front() const { return elems[0]; }
    C2M_MEMBER T& back() { return elems[N - 1]; }
    C2M_MEMBER const T& back() const { return elems[N - 1]; }
    C2M_MEMBER T* data() { return elems; }
    C2M_MEMBER const T* data() const { return elems; }
    C2M_MEMBER T* begin() { return elems; }
    C2M_MEMBER const T* begin() const { return elems; }
    C2M_MEMBER T* end() { return elems + N; }
    C2M_MEMBER const T* end() const { return elems + N; }
    C2M_MEMBER constexpr ::std::size_t size() const { return N; }
    C2M_MEMBER constexpr ::std::size_t max_size() const { return N; }
    C2M_MEMBER constexpr bool empty() const { return N == 0; }
    C2M_MEMBER void fill(const T& v) { for (::std::size_t i = 0; i < N; ++i) elems[i] = v; }
};
template <class T, ::std::size_t N> C2M_STD bool operator==(const array<T, N>& a, const array<T, N>& b) { for (::std::size_t i = 0; i < N; ++i) if (!(a.elems[i] == b.elems[i])) return false; return true; }
template <class T, ::std::size_t N> C2M_STD bool operator!=(const array<T, N>& a, const array<T, N>& b) { return !(a == b); }

/* ------------------------------------------------------------------ optional */
struct nullopt_t { int unused; };
constexpr nullopt_t nullopt = {0};
template <class T> struct optional {
    T held;
    bool full;
    C2M_MEMBER optional() : held(), full(false) {}
    C2M_MEMBER optional(nullopt_t) : held(), full(false) {}
    C2M_MEMBER optional(const T& v) : held(v), full(true) {}
    C2M_MEMBER bool has_value() const { return full; }
    C2M_MEMBER explicit operator bool() const { return full; }
    C2M_MEMBER T& value() { return held; }
    C2M_MEMBER const T& value() const { return held; }
    C2M_MEMBER T& operator*() { return held; }
    C2M_MEMBER const T& operator*() const { return held; }
    C2M_MEMBER T* operator->() { return &held; }
    C2M_MEMBER const T* operator->() const { return &held; }
    C2M_MEMBER T value_or(T other) const { return full ? held : other; }
    C2M_MEMBER void reset() { full = false; }
};

/* ------------------------------------------------------------------ span: a pointer and a length */
constexpr ::std::size_t dynamic_extent = (::std::size_t)-1;
template <class T, ::std::size_t Extent = dynamic_extent> struct span {
    typedef T element_type;
    T* first_;
    ::std::size_t count_;
    C2M_MEMBER span() : first_(nullptr), count_(0) {}
    C2M_MEMBER span(T* p, ::std::size_t n) : first_(p), count_(n) {}
    C2M_MEMBER T* data() const { return first_; }
    C2M_MEMBER ::std::size_t size() const { return count_; }
    C2M_MEMBER ::std::size_t size_bytes() const { return count_ * sizeof(T); }
    C2M_MEMBER bool empty() const { return count_ == 0; }
    C2M_MEMBER T& operator[](::std::size_t i) const { return first_[i]; }
    C2M_MEMBER T& front() const { return first_[0]; }
    C2M_MEMBER T& back() const { return first_[count_ - 1]; }
    C2M_MEMBER T* begin() const { return first_; }
    C2M_MEMBER T* end() const { return first_ + count_; }
    C2M_MEMBER span<T> subspan(::std::size_t at, ::std::size_t n = dynamic_extent) const { return span<T>(first_ + at, n == dynamic_extent ? count_ - at : n); }
    C2M_MEMBER span<T> first(::std::size_t n) const { return span<T>(first_, n); }
    C2M_MEMBER span<T> last(::std::size_t n) const { return span<T>(first_ + (count_ - n), n); }
};

/* ------------------------------------------------------------------ bits */
C2M_STD int c2m_ones(unsigned x) { return __popc(x); }
C2M_STD int c2m_ones(unsigned long long x) { return __popcll(x); }
C2M_STD int c2m_leading(unsigned x) { return __clz((int)x); }
C2M_STD int c2m_leading(unsigned long long x) { return __clzll((long long)x); }
/* what an unsigned number of this size is counted in */
template <class T> struct c2m_wide { typedef typename ::std::conditional<sizeof(T) == 8, unsigned long long, unsigned>::type type; };
template <class T> C2M_STD int popcount(T x) { return c2m_ones((typename c2m_wide<T>::type)x); }
template <class T> C2M_STD int countl_zero(T x) { return c2m_leading((typename c2m_wide<T>::type)x) - (int)(8 * (sizeof(typename c2m_wide<T>::type) - sizeof(T))); }
template <class T> C2M_STD int countl_one(T x) { return countl_zero((T)~x); }
template <class T> C2M_STD int countr_zero(T x) { return x ? popcount((T)((x & (T)(0 - x)) - 1)) : (int)(8 * sizeof(T)); }
template <class T> C2M_STD int countr_one(T x) { return countr_zero((T)~x); }
template <class T> C2M_STD int bit_width(T x) { return (int)(8 * sizeof(T)) - countl_zero(x); }
template <class T> C2M_STD bool has_single_bit(T x) { return x && !(x & (T)(x - 1)); }
template <class T> C2M_STD T bit_floor(T x) { return x ? (T)((T)1 << (bit_width(x) - 1)) : (T)0; }
template <class T> C2M_STD T bit_ceil(T x) { return x <= 1 ? (T)1 : (T)((T)1 << bit_width((T)(x - 1))); }
template <class T> C2M_STD T rotl(T x, int s) { const int n = 8 * sizeof(T), r = s & (n - 1); return r ? (T)(x << r | x >> (n - r)) : x; }
template <class T> C2M_STD T rotr(T x, int s) { const int n = 8 * sizeof(T), r = s & (n - 1); return r ? (T)(x >> r | x << (n - r)) : x; }
template <class To, class From> C2M_STD To bit_cast(const From& v) { From from = v; To to; memcpy(&to, &from, sizeof(To)); return to; }

/* ------------------------------------------------------------------ complex */
template <class T> struct alignas(2 * sizeof(T)) complex {
    typedef T value_type;
    T re, im;
    C2M_MEMBER complex(T r = T(0), T i = T(0)) : re(r), im(i) {}
    C2M_MEMBER T real() const { return re; }
    C2M_MEMBER T imag() const { return im; }
    C2M_MEMBER void real(T v) { re = v; }
    C2M_MEMBER void imag(T v) { im = v; }
    C2M_MEMBER complex& operator+=(const complex& o) { re += o.re; im += o.im; return *this; }
    C2M_MEMBER complex& operator-=(const complex& o) { re -= o.re; im -= o.im; return *this; }
    C2M_MEMBER complex& operator*=(const complex& o) { const T r = re * o.re - im * o.im; im = re * o.im + im * o.re; re = r; return *this; }
    C2M_MEMBER complex& operator+=(T v) { re += v; return *this; }
    C2M_MEMBER complex& operator-=(T v) { re -= v; return *this; }
    C2M_MEMBER complex& operator*=(T v) { re *= v; im *= v; return *this; }
    C2M_MEMBER complex& operator/=(T v) { re /= v; im /= v; return *this; }
};
template <class T> C2M_STD complex<T> operator+(const complex<T>& a, const complex<T>& b) { return complex<T>(a.re + b.re, a.im + b.im); }
template <class T> C2M_STD complex<T> operator-(const complex<T>& a, const complex<T>& b) { return complex<T>(a.re - b.re, a.im - b.im); }
template <class T> C2M_STD complex<T> operator*(const complex<T>& a, const complex<T>& b) { return complex<T>(a.re * b.re - a.im * b.im, a.re * b.im + a.im * b.re); }
/* Smith's way: divides by the larger part first, so that nothing overflows on the way */
template <class T> C2M_STD complex<T> operator/(const complex<T>& a, const complex<T>& b) {
    if (::std::fabs(b.re) >= ::std::fabs(b.im)) { const T r = b.im / b.re, d = b.re + b.im * r; return complex<T>((a.re + a.im * r) / d, (a.im - a.re * r) / d); }
    const T r = b.re / b.im, d = b.re * r + b.im;
    return complex<T>((a.re * r + a.im) / d, (a.im * r - a.re) / d);
}
template <class T> C2M_STD complex<T> operator-(const complex<T>& a) { return complex<T>(-a.re, -a.im); }
template <class T> C2M_STD complex<T> operator+(const complex<T>& a, T b) { return complex<T>(a.re + b, a.im); }
template <class T> C2M_STD complex<T> operator+(T a, const complex<T>& b) { return complex<T>(a + b.re, b.im); }
template <class T> C2M_STD complex<T> operator-(const complex<T>& a, T b) { return complex<T>(a.re - b, a.im); }
template <class T> C2M_STD complex<T> operator-(T a, const complex<T>& b) { return complex<T>(a - b.re, -b.im); }
template <class T> C2M_STD complex<T> operator*(const complex<T>& a, T b) { return complex<T>(a.re * b, a.im * b); }
template <class T> C2M_STD complex<T> operator*(T a, const complex<T>& b) { return complex<T>(a * b.re, a * b.im); }
template <class T> C2M_STD complex<T> operator/(const complex<T>& a, T b) { return complex<T>(a.re / b, a.im / b); }
template <class T> C2M_STD bool operator==(const complex<T>& a, const complex<T>& b) { return a.re == b.re && a.im == b.im; }
template <class T> C2M_STD bool operator!=(const complex<T>& a, const complex<T>& b) { return !(a == b); }
template <class T> C2M_STD T real(const complex<T>& z) { return z.re; }
template <class T> C2M_STD T imag(const complex<T>& z) { return z.im; }
template <class T> C2M_STD T norm(const complex<T>& z) { return z.re * z.re + z.im * z.im; }
template <class T> C2M_STD T abs(const complex<T>& z) { return ::std::hypot(z.re, z.im); }
template <class T> C2M_STD T arg(const complex<T>& z) { return ::std::atan2(z.im, z.re); }
template <class T> C2M_STD complex<T> conj(const complex<T>& z) { return complex<T>(z.re, -z.im); }
template <class T> C2M_STD complex<T> polar(T r, T angle = T(0)) { return complex<T>(r * ::std::cos(angle), r * ::std::sin(angle)); }
template <class T> C2M_STD complex<T> exp(const complex<T>& z) { return polar(::std::exp(z.re), z.im); }
template <class T> C2M_STD complex<T> log(const complex<T>& z) { return complex<T>(::std::log(abs(z)), arg(z)); }
template <class T> C2M_STD complex<T> sqrt(const complex<T>& z) { return polar(::std::sqrt(abs(z)), arg(z) / T(2)); }
template <class T> C2M_STD complex<T> pow(const complex<T>& z, const complex<T>& w) { return exp(w * log(z)); }
template <class T> C2M_STD complex<T> pow(const complex<T>& z, T w) { return polar(::std::pow(abs(z), w), arg(z) * w); }
template <class T> C2M_STD complex<T> sin(const complex<T>& z) { return complex<T>(::std::sin(z.re) * ::std::cosh(z.im), ::std::cos(z.re) * ::std::sinh(z.im)); }
template <class T> C2M_STD complex<T> cos(const complex<T>& z) { return complex<T>(::std::cos(z.re) * ::std::cosh(z.im), -(::std::sin(z.re) * ::std::sinh(z.im))); }
}}
#undef C2M_STD
#undef C2M_MEMBER
