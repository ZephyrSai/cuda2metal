/* Thrust for macOS, the part most programs use. Part of cuda2metal (MIT License).
 * Algorithms run after waiting for the GPU, on memory that it shares with the CPU. Sorts of numbers, and sums, minima, maxima and
 * running ones of 4 and 8 byte numbers (but not double) run on the GPU if there are enough elements, see c2m_parallel.h;
 * everything else runs on the CPU. */
#pragma once
#include <algorithm>
#include <complex>
#include <functional>
#include <iterator>
#include <numeric>
#include <random>
#include <tuple>
#include <utility>
#include <vector>
#include "../cuda_runtime.h"
#include "../c2m_parallel.h"
#define C2M_H __host__ inline
#define C2M_BOTH __host__ __device__

#define THRUST_VERSION 200600
#define THRUST_MAJOR_VERSION 2
#define THRUST_MINOR_VERSION 6
#define THRUST_SUBMINOR_VERSION 0
#define CCCL_VERSION 2006000
namespace thrust {
/* ------------------------------------------------------------------ where to run: every policy means the same here */
struct execution_policy { __host__ execution_policy on(cudaStream_t) const { return *this; } template <class A> __host__ execution_policy operator()(A&&) const { return *this; } };
static const execution_policy device = {}, host = {}, seq = {};
namespace cuda { static const execution_policy par = {}, par_nosync = {}; }
namespace cuda_cub { using thrust::cuda::par; using thrust::cuda::par_nosync; }
namespace system { namespace cuda { using thrust::cuda::par; } }
namespace detail { C2M_H void ready() { cudaDeviceSynchronize(); } }

/* ------------------------------------------------------------------ pointers and vectors */
template <class T> class device_ptr {
    T* p;
public:
    typedef typename std::remove_cv<T>::type value_type; typedef T element_type; typedef T* pointer; typedef T& reference; typedef ptrdiff_t difference_type; typedef std::random_access_iterator_tag iterator_category;
    C2M_BOTH device_ptr() : p(nullptr) {}
    C2M_BOTH device_ptr(std::nullptr_t) : p(nullptr) {}
    C2M_BOTH explicit device_ptr(T* q) : p(q) {}
    template <class U, class = typename std::enable_if<std::is_convertible<U*, T*>::value>::type> C2M_BOTH device_ptr(const device_ptr<U>& q) : p(q.get()) {}
    C2M_BOTH T* get() const { return p; }
    C2M_BOTH T& operator*() const { return *p; }
    C2M_BOTH T* operator->() const { return p; }
    C2M_BOTH T& operator[](ptrdiff_t i) const { return p[i]; }
    C2M_BOTH device_ptr& operator++() { ++p; return *this; } C2M_BOTH device_ptr operator++(int) { return device_ptr(p++); } C2M_BOTH device_ptr& operator--() { --p; return *this; } C2M_BOTH device_ptr operator--(int) { return device_ptr(p--); }
    C2M_BOTH device_ptr& operator+=(ptrdiff_t n) { p += n; return *this; } C2M_BOTH device_ptr& operator-=(ptrdiff_t n) { p -= n; return *this; }
    C2M_BOTH friend device_ptr operator+(device_ptr a, ptrdiff_t n) { return device_ptr(a.p + n); } C2M_BOTH friend device_ptr operator+(ptrdiff_t n, device_ptr a) { return device_ptr(a.p + n); } C2M_BOTH friend device_ptr operator-(device_ptr a, ptrdiff_t n) { return device_ptr(a.p - n); }
    C2M_BOTH friend ptrdiff_t operator-(device_ptr a, device_ptr b) { return a.p - b.p; }
    C2M_BOTH friend bool operator==(device_ptr a, device_ptr b) { return a.p == b.p; } C2M_BOTH friend bool operator!=(device_ptr a, device_ptr b) { return a.p != b.p; } C2M_BOTH friend bool operator<(device_ptr a, device_ptr b) { return a.p < b.p; }
};
template <class T> C2M_H device_ptr<T> device_pointer_cast(T* p) { return device_ptr<T>(p); }
template <class T> C2M_H device_ptr<T> device_pointer_cast(device_ptr<T> p) { return p; }
template <class T> C2M_H T* raw_pointer_cast(T* p) { return p; }
template <class T> C2M_H T* raw_pointer_cast(device_ptr<T> p) { return p.get(); }
template <class T, bool GPU> class basic_vector {
    T* p = nullptr;
    size_t n = 0, room = 0;
    __host__ static T* get(size_t k) { if (!k) return nullptr; void* q = nullptr; if (GPU) cudaMallocManaged(&q, k * sizeof(T), 0); else q = ::malloc(k * sizeof(T)); if (!q) throw std::bad_alloc(); return (T*)q; }
    __host__ static void drop(T* q) { if (GPU) cudaFree(q); else ::free(q); }
    __host__ void sync() const { if (GPU) detail::ready(); }
public:
    typedef T value_type; typedef T* iterator; typedef const T* const_iterator; typedef T& reference; typedef const T& const_reference; typedef size_t size_type; typedef ptrdiff_t difference_type;
    typedef typename std::conditional<GPU, device_ptr<T>, T*>::type pointer;
    __host__ basic_vector() {}
    __host__ explicit basic_vector(size_t k, const T& v = T()) { resize(k, v); }
    template <class I, class = typename std::iterator_traits<I>::iterator_category> __host__ basic_vector(I a, I b) { assign(a, b); }
    __host__ basic_vector(std::initializer_list<T> l) { assign(l.begin(), l.end()); }
    __host__ basic_vector(const basic_vector& o) { o.sync(); assign(o.p, o.p + o.n); }
    template <bool G> __host__ basic_vector(const basic_vector<T, G>& o) { assign(o.begin(), o.end()); }
    template <class A> __host__ basic_vector(const std::vector<T, A>& o) { assign(o.begin(), o.end()); }
    __host__ basic_vector(basic_vector&& o) : p(o.p), n(o.n), room(o.room) { o.p = nullptr; o.n = o.room = 0; }
    __host__ ~basic_vector() { drop(p); }
    __host__ basic_vector& operator=(const basic_vector& o) { if (this != &o) { o.sync(); assign(o.p, o.p + o.n); } return *this; }
    __host__ basic_vector& operator=(basic_vector&& o) { std::swap(p, o.p); std::swap(n, o.n); std::swap(room, o.room); return *this; }
    template <bool G> __host__ basic_vector& operator=(const basic_vector<T, G>& o) { assign(o.begin(), o.end()); return *this; }
    template <class A> __host__ basic_vector& operator=(const std::vector<T, A>& o) { assign(o.begin(), o.end()); return *this; }
    template <class I, class = typename std::iterator_traits<I>::iterator_category> __host__ void assign(I a, I b) { const size_t k = std::distance(a, b); std::vector<T> t(a, b); sync(); if (k > room) { drop(p); p = get(k); room = k; } std::uninitialized_copy(t.begin(), t.end(), p); n = k; }
    __host__ void assign(size_t k, const T& v) { resize(0); resize(k, v); }
    __host__ void reserve(size_t k) { if (k <= room) return; sync(); T* q = get(k); if (n) memcpy((void*)q, (const void*)p, n * sizeof(T)); drop(p); p = q; room = k; }
    __host__ void resize(size_t k, const T& v = T()) { if (k > room) reserve(k); if (k > n) { sync(); std::uninitialized_fill(p + n, p + k, v); } n = k; }
    __host__ void push_back(const T& v) { if (n == room) reserve(room ? 2 * room : 8); sync(); p[n++] = v; }
    __host__ void pop_back() { --n; } __host__ void clear() { n = 0; } __host__ void shrink_to_fit() {}
    __host__ iterator erase(iterator a, iterator b) { sync(); std::move(b, end(), a); n -= b - a; return a; } __host__ iterator erase(iterator a) { return erase(a, a + 1); }
    __host__ iterator insert(iterator at, const T& v) { const size_t i = at - p; push_back(v); std::rotate(p + i, p + n - 1, p + n); return p + i; }
    __host__ void swap(basic_vector& o) { std::swap(p, o.p); std::swap(n, o.n); std::swap(room, o.room); }
    __host__ size_t size() const { return n; } __host__ size_t capacity() const { return room; } __host__ bool empty() const { return !n; }
    __host__ iterator begin() { return p; } __host__ iterator end() { return p + n; } __host__ const_iterator begin() const { return p; } __host__ const_iterator end() const { return p + n; } __host__ const_iterator cbegin() const { return p; } __host__ const_iterator cend() const { return p + n; }
    __host__ std::reverse_iterator<iterator> rbegin() { return std::reverse_iterator<iterator>(end()); } __host__ std::reverse_iterator<iterator> rend() { return std::reverse_iterator<iterator>(begin()); }
    __host__ pointer data() { return pointer(p); } __host__ typename std::conditional<GPU, device_ptr<const T>, const T*>::type data() const { return typename std::conditional<GPU, device_ptr<const T>, const T*>::type(p); }
    __host__ T& operator[](size_t i) { sync(); return p[i]; } __host__ const T& operator[](size_t i) const { sync(); return p[i]; } __host__ T& front() { return (*this)[0]; } __host__ T& back() { return (*this)[n - 1]; }
    __host__ friend bool operator==(const basic_vector& a, const basic_vector& b) { a.sync(); return a.n == b.n && std::equal(a.p, a.p + a.n, b.p); } __host__ friend bool operator!=(const basic_vector& a, const basic_vector& b) { return !(a == b); }
};
template <class T, class A = void> using device_vector = basic_vector<T, true>;
template <class T, class A = void> using host_vector = basic_vector<T, false>;
template <class T, class A = void> using universal_vector = basic_vector<T, true>;

/* ------------------------------------------------------------------ functions */
#define C2M_FN(N, E) template <class T = void> struct N { typedef T first_argument_type; typedef T second_argument_type; C2M_BOTH auto operator()(const T& a, const T& b) const { return E; } }; template <> struct N<void> { template <class T> C2M_BOTH auto operator()(const T& a, const T& b) const { return E; } };
C2M_FN(plus, a + b) C2M_FN(minus, a - b) C2M_FN(multiplies, a * b) C2M_FN(divides, a / b) C2M_FN(modulus, a % b) C2M_FN(less, a < b) C2M_FN(greater, b < a) C2M_FN(less_equal, !(b < a)) C2M_FN(greater_equal, !(a < b)) C2M_FN(equal_to, a == b) C2M_FN(not_equal_to, !(a == b))
C2M_FN(maximum, a < b ? b : a) C2M_FN(minimum, b < a ? b : a) C2M_FN(bit_and, a & b) C2M_FN(bit_or, a | b) C2M_FN(bit_xor, a ^ b) C2M_FN(logical_and, a && b) C2M_FN(logical_or, a || b)
#undef C2M_FN
template <class T = void> struct negate { C2M_BOTH T operator()(const T& a) const { return -a; } };
template <class T = void> struct logical_not { C2M_BOTH bool operator()(const T& a) const { return !a; } };
template <class T = void> struct square { C2M_BOTH T operator()(const T& a) const { return a * a; } };
template <class T = void> struct identity { C2M_BOTH const T& operator()(const T& a) const { return a; } };
template <class A, class R> struct unary_function { typedef A argument_type; typedef R result_type; };
template <class A, class B, class R> struct binary_function { typedef A first_argument_type; typedef B second_argument_type; typedef R result_type; };
using std::pair; using std::make_pair; using std::tuple; using std::make_tuple; using std::tie; using std::get; using std::tuple_element; using std::tuple_size; using std::swap; using std::distance; using std::advance;
template <class T> using complex = std::complex<T>;

/* ------------------------------------------------------------------ iterators that compute */
namespace detail {
template <class Self, class V, class R = V> struct indexed {            /* everything follows from at() and the position */
    typedef V value_type; typedef R reference; typedef const V* pointer; typedef ptrdiff_t difference_type; typedef std::random_access_iterator_tag iterator_category;
    ptrdiff_t i = 0;
    C2M_BOTH const Self& self() const { return (const Self&)*this; }
    C2M_BOTH R operator*() const { return self().at(i); } C2M_BOTH R operator[](ptrdiff_t n) const { return self().at(i + n); }
    C2M_BOTH Self& operator++() { ++i; return (Self&)*this; } C2M_BOTH Self operator++(int) { Self o = self(); ++i; return o; } C2M_BOTH Self& operator--() { --i; return (Self&)*this; } C2M_BOTH Self operator--(int) { Self o = self(); --i; return o; }
    C2M_BOTH Self& operator+=(ptrdiff_t n) { i += n; return (Self&)*this; } C2M_BOTH Self& operator-=(ptrdiff_t n) { i -= n; return (Self&)*this; }
    C2M_BOTH friend Self operator+(Self a, ptrdiff_t n) { a.i += n; return a; } C2M_BOTH friend Self operator+(ptrdiff_t n, Self a) { a.i += n; return a; } C2M_BOTH friend Self operator-(Self a, ptrdiff_t n) { a.i -= n; return a; }
    C2M_BOTH friend ptrdiff_t operator-(const Self& a, const Self& b) { return a.i - b.i; }
    C2M_BOTH friend bool operator==(const Self& a, const Self& b) { return a.i == b.i; } C2M_BOTH friend bool operator!=(const Self& a, const Self& b) { return a.i != b.i; } C2M_BOTH friend bool operator<(const Self& a, const Self& b) { return a.i < b.i; } C2M_BOTH friend bool operator>(const Self& a, const Self& b) { return a.i > b.i; } C2M_BOTH friend bool operator<=(const Self& a, const Self& b) { return a.i <= b.i; } C2M_BOTH friend bool operator>=(const Self& a, const Self& b) { return a.i >= b.i; }
};
template <class I> using value_t = typename std::iterator_traits<I>::value_type;
}
template <class T, class = void, class = void, class = void> struct counting_iterator : detail::indexed<counting_iterator<T>, T> { T rest; C2M_BOTH counting_iterator() : rest() {} C2M_BOTH explicit counting_iterator(T f) : rest(f - (T)(ptrdiff_t)f) { this->i = (ptrdiff_t)f; } C2M_BOTH T at(ptrdiff_t i) const { return rest + (T)i; } };
template <class T> C2M_H counting_iterator<T> make_counting_iterator(T f) { return counting_iterator<T>(f); }
template <class T, class = void, class = void> struct constant_iterator : detail::indexed<constant_iterator<T>, T> { T v; C2M_BOTH constant_iterator() : v() {} C2M_BOTH explicit constant_iterator(T x) : v(x) {} C2M_BOTH T at(ptrdiff_t) const { return v; } };
template <class T> C2M_H constant_iterator<T> make_constant_iterator(T v) { return constant_iterator<T>(v); }
template <class F, class I, class R = void, class V = void> struct transform_iterator : detail::indexed<transform_iterator<F, I, R, V>, typename std::decay<decltype(std::declval<F>()(*std::declval<I>()))>::type> { I from; F f; C2M_BOTH transform_iterator() {} C2M_BOTH transform_iterator(I i, F g) : from(i), f(g) {} C2M_BOTH explicit transform_iterator(I i) : from(i), f() {} C2M_BOTH auto at(ptrdiff_t i) const { return f(from[i]); } };
template <class I, class F> C2M_H transform_iterator<F, I> make_transform_iterator(I i, F f) { return transform_iterator<F, I>(i, f); }
template <class E, class M> struct permutation_iterator : detail::indexed<permutation_iterator<E, M>, detail::value_t<E>, typename std::iterator_traits<E>::reference> { E from; M map; C2M_BOTH permutation_iterator() {} C2M_BOTH permutation_iterator(E e, M m) : from(e), map(m) {} C2M_BOTH typename std::iterator_traits<E>::reference at(ptrdiff_t i) const { return from[map[i]]; } };
template <class E, class M> C2M_H permutation_iterator<E, M> make_permutation_iterator(E e, M m) { return permutation_iterator<E, M>(e, m); }
template <class... I> struct zip_iterator_of : detail::indexed<zip_iterator_of<I...>, std::tuple<detail::value_t<I>...>, std::tuple<typename std::iterator_traits<I>::reference...>> {
    std::tuple<I...> from; __host__ zip_iterator_of() {} __host__ zip_iterator_of(std::tuple<I...> t) : from(t) {}
    template <size_t... K> __host__ std::tuple<typename std::iterator_traits<I>::reference...> pick(ptrdiff_t i, std::index_sequence<K...>) const { return std::tuple<typename std::iterator_traits<I>::reference...>(std::get<K>(from)[i]...); }
    __host__ std::tuple<typename std::iterator_traits<I>::reference...> at(ptrdiff_t i) const { return pick(i, std::index_sequence_for<I...>()); }
};
namespace detail { template <class T> struct zip; template <class... I> struct zip<std::tuple<I...>> { typedef zip_iterator_of<I...> type; }; }
template <class T> using zip_iterator = typename detail::zip<T>::type;
template <class... I> C2M_H zip_iterator_of<I...> make_zip_iterator(std::tuple<I...> t) { return zip_iterator_of<I...>(t); }
template <class... I> C2M_H zip_iterator_of<I...> make_zip_iterator(I... i) { return zip_iterator_of<I...>(std::make_tuple(i...)); }
struct discard_iterator : detail::indexed<discard_iterator, int, int&> { __host__ int& at(ptrdiff_t) const { static thread_local int sink; return sink; } };
C2M_H discard_iterator make_discard_iterator() { return discard_iterator(); }

/* ------------------------------------------------------------------ algorithms, each with and without a policy in front */
#define C2M_POLICY class P, class = typename std::enable_if<std::is_base_of<execution_policy, typename std::decay<P>::type>::value>::type
#define C2M_ALSO(N) template <C2M_POLICY, class... A> __host__ auto N(P&&, A&&... a) -> decltype(thrust::N(std::forward<A>(a)...)) { return thrust::N(std::forward<A>(a)...); }
template <class I, class O> C2M_H O copy(I a, I b, O o) { detail::ready(); for (; a != b; ++a, ++o) *o = *a; return o; }
template <class I, class O> C2M_H O copy_n(I a, size_t n, O o) { return thrust::copy(a, a + n, o); }
template <class I, class O, class F> C2M_H O copy_if(I a, I b, O o, F f) { detail::ready(); for (; a != b; ++a) if (f(*a)) { *o = *a; ++o; } return o; }
template <class I, class S, class O, class F> C2M_H O copy_if(I a, I b, S s, O o, F f) { detail::ready(); for (; a != b; ++a, ++s) if (f(*s)) { *o = *a; ++o; } return o; }
template <class I, class T> C2M_H void fill(I a, I b, const T& v) { detail::ready(); for (; a != b; ++a) *a = v; }
template <class I, class T> C2M_H I fill_n(I a, size_t n, const T& v) { thrust::fill(a, a + n, v); return a + n; }
template <class I, class F> C2M_H void generate(I a, I b, F f) { detail::ready(); for (; a != b; ++a) *a = f(); }
template <class I> C2M_H void sequence(I a, I b) { detail::ready(); detail::value_t<I> v = detail::value_t<I>(0); for (; a != b; ++a, v = v + detail::value_t<I>(1)) *a = v; }
template <class I, class T> C2M_H void sequence(I a, I b, T start) { detail::ready(); detail::value_t<I> v = start; for (; a != b; ++a, v = v + detail::value_t<I>(1)) *a = v; }
template <class I, class T> C2M_H void sequence(I a, I b, T start, T step) { detail::ready(); detail::value_t<I> v = start; for (; a != b; ++a, v = v + step) *a = v; }
template <class I, class F> C2M_H I for_each(I a, I b, F f) { detail::ready(); for (; a != b; ++a) f(*a); return a; }
template <class I, class F> C2M_H I for_each_n(I a, size_t n, F f) { return thrust::for_each(a, a + n, f); }
template <class I, class O, class F> C2M_H O transform(I a, I b, O o, F f) { detail::ready(); for (; a != b; ++a, ++o) *o = f(*a); return o; }
template <class I, class J, class O, class F> C2M_H O transform(I a, I b, J c, O o, F f) { detail::ready(); for (; a != b; ++a, ++c, ++o) *o = f(*a, *c); return o; }
template <class I, class S, class O, class F, class G> C2M_H O transform_if(I a, I b, S s, O o, F f, G g) { detail::ready(); for (; a != b; ++a, ++s, ++o) if (g(*s)) *o = f(*a); return o; }
namespace detail {
/* what the GPU can take: numbers in a row in memory, and an order or a sum that it knows */
template <class I> struct in_a_row { static const bool ok = false; };
template <class T> struct in_a_row<T*> { static const bool ok = true; __host__ static T* get(T* p) { return p; } };
template <class T> struct in_a_row<device_ptr<T>> { static const bool ok = true; __host__ static T* get(device_ptr<T> p) { return p.get(); } };
/* F: the order or sum; T: the elements. thrust::less<int> puts floats in another order than their own, so the types have to agree */
template <class F, class T> struct known { static const int order = 0, sum = -1; };
#define C2M_KNOWN(F, ORDER, SUM) template <class T> struct known<F<T>, T> { static const int order = ORDER, sum = SUM; }; template <class T> struct known<F<void>, T> { static const int order = ORDER, sum = SUM; };
C2M_KNOWN(thrust::less, 1, -1) C2M_KNOWN(std::less, 1, -1) C2M_KNOWN(thrust::greater, -1, -1) C2M_KNOWN(std::greater, -1, -1)
C2M_KNOWN(thrust::plus, 0, c2m::parallel::add) C2M_KNOWN(std::plus, 0, c2m::parallel::add) C2M_KNOWN(thrust::minimum, 0, c2m::parallel::least) C2M_KNOWN(thrust::maximum, 0, c2m::parallel::most)
#undef C2M_KNOWN
template <class I, class F> C2M_H bool gpu_sort(I a, I b, F) {
    if constexpr (in_a_row<I>::ok && known<F, value_t<I>>::order != 0) return c2m::parallel::sort(in_a_row<I>::get(a), in_a_row<I>::get(a), b - a, known<F, value_t<I>>::order < 0);
    else return false;
}
template <class K, class V, class F> C2M_H bool gpu_sort(K a, K b, V c, F) {
    if constexpr (in_a_row<K>::ok && in_a_row<V>::ok && known<F, value_t<K>>::order != 0) return c2m::parallel::sort(in_a_row<K>::get(a), in_a_row<K>::get(a), in_a_row<V>::get(c), in_a_row<V>::get(c), b - a, known<F, value_t<K>>::order < 0);
    else return false;
}
template <class I, class T, class F> C2M_H bool gpu_reduce(I a, I b, T* r, F) {
    if constexpr (in_a_row<I>::ok && known<F, value_t<I>>::sum >= 0 && std::is_same<value_t<I>, T>::value) return c2m::parallel::reduce(in_a_row<I>::get(a), b - a, (c2m::parallel::op)known<F, value_t<I>>::sum, r);
    else return false;
}
template <class I, class O, class T, class F> C2M_H bool gpu_scan(I a, I b, O o, const T* start, F) {      /* no start: inclusive */
    if constexpr (in_a_row<I>::ok && in_a_row<O>::ok && known<F, value_t<I>>::sum >= 0 && std::is_same<value_t<I>, T>::value) {
        if constexpr (std::is_same<value_t<O>, T>::value) return c2m::parallel::scan(in_a_row<I>::get(a), in_a_row<O>::get(o), b - a, (c2m::parallel::op)known<F, value_t<I>>::sum, start ? *start : c2m::parallel::nothing<T>((c2m::parallel::op)known<F, value_t<I>>::sum), !start);
        else return false;
    } else return false;
}
}
template <class I, class T, class F> C2M_H T reduce(I a, I b, T r, F f) { detail::ready(); T all; if (detail::gpu_reduce(a, b, &all, f)) return f(r, all); for (; a != b; ++a) r = f(r, (T)*a); return r; }
template <class I, class T> C2M_H T reduce(I a, I b, T r) { return thrust::reduce(a, b, r, thrust::plus<T>()); }
template <class I> C2M_H detail::value_t<I> reduce(I a, I b) { return thrust::reduce(a, b, detail::value_t<I>(0)); }
template <class I, class F, class T, class G> C2M_H T transform_reduce(I a, I b, F f, T r, G g) { detail::ready(); for (; a != b; ++a) r = g(r, f(*a)); return r; }
template <class I, class J, class T> C2M_H T inner_product(I a, I b, J c, T r) { detail::ready(); for (; a != b; ++a, ++c) r = r + *a * *c; return r; }
template <class I, class J, class T, class F, class G> C2M_H T inner_product(I a, I b, J c, T r, F f, G g) { detail::ready(); for (; a != b; ++a, ++c) r = f(r, g(*a, *c)); return r; }
template <class I, class O, class F> C2M_H O inclusive_scan(I a, I b, O o, F f) { detail::ready(); if (a == b) return o; if (detail::gpu_scan(a, b, o, (const detail::value_t<I>*)nullptr, f)) return o + (b - a); detail::value_t<I> r = *a; *o = r; for (++a, ++o; a != b; ++a, ++o) { r = f(r, (detail::value_t<I>)*a); *o = r; } return o; }
template <class I, class O> C2M_H O inclusive_scan(I a, I b, O o) { return thrust::inclusive_scan(a, b, o, thrust::plus<detail::value_t<I>>()); }
template <class I, class O, class T, class F> C2M_H O exclusive_scan(I a, I b, O o, T r, F f) { detail::ready(); if (detail::gpu_scan(a, b, o, (const T*)&r, f)) return o + (b - a); for (; a != b; ++a, ++o) { const T v = *a; *o = r; r = f(r, v); } return o; }
template <class I, class O, class T> C2M_H O exclusive_scan(I a, I b, O o, T r) { return thrust::exclusive_scan(a, b, o, r, thrust::plus<T>()); }
template <class I, class O> C2M_H O exclusive_scan(I a, I b, O o) { return thrust::exclusive_scan(a, b, o, detail::value_t<I>(0)); }
template <class I, class F> C2M_H void sort(I a, I b, F f) { detail::ready(); if (detail::gpu_sort(a, b, f)) return; std::vector<detail::value_t<I>> v(a, b); std::sort(v.begin(), v.end(), f); std::copy(v.begin(), v.end(), a); }
template <class I> C2M_H void sort(I a, I b) { thrust::sort(a, b, thrust::less<detail::value_t<I>>()); }
template <class I, class F> C2M_H void stable_sort(I a, I b, F f) { detail::ready(); if (detail::gpu_sort(a, b, f)) return; std::vector<detail::value_t<I>> v(a, b); std::stable_sort(v.begin(), v.end(), f); std::copy(v.begin(), v.end(), a); }
template <class I> C2M_H void stable_sort(I a, I b) { thrust::stable_sort(a, b, thrust::less<detail::value_t<I>>()); }
template <class K, class V, class F> C2M_H void sort_by_key(K a, K b, V c, F f) { detail::ready(); if (detail::gpu_sort(a, b, c, f)) return; const size_t n = b - a; std::vector<detail::value_t<K>> k(a, b); std::vector<detail::value_t<V>> v(c, c + n); std::vector<size_t> at(n); std::iota(at.begin(), at.end(), (size_t)0); std::stable_sort(at.begin(), at.end(), [&](size_t x, size_t y) { return f(k[x], k[y]); }); for (size_t i = 0; i < n; ++i) { a[i] = k[at[i]]; c[i] = v[at[i]]; } }
template <class K, class V> C2M_H void sort_by_key(K a, K b, V c) { thrust::sort_by_key(a, b, c, thrust::less<detail::value_t<K>>()); }
template <class K, class V> C2M_H void stable_sort_by_key(K a, K b, V c) { thrust::sort_by_key(a, b, c); }
template <class K, class V, class F> C2M_H void stable_sort_by_key(K a, K b, V c, F f) { thrust::sort_by_key(a, b, c, f); }
template <class I> C2M_H bool is_sorted(I a, I b) { detail::ready(); return std::is_sorted(a, b); }
template <class I, class F> C2M_H bool is_sorted(I a, I b, F f) { detail::ready(); return std::is_sorted(a, b, f); }
template <class I, class F> C2M_H I unique(I a, I b, F f) { detail::ready(); if (a == b) return b; I o = a; for (I i = a + 1; i != b; ++i) if (!f(*o, *i)) { ++o; *o = *i; } return o + 1; }
template <class I> C2M_H I unique(I a, I b) { return thrust::unique(a, b, thrust::equal_to<detail::value_t<I>>()); }
template <class I, class O> C2M_H O unique_copy(I a, I b, O o) { detail::ready(); for (I i = a; i != b; ++i) if (i == a || !(*i == *(i - 1))) { *o = *i; ++o; } return o; }
template <class K, class V> C2M_H std::pair<K, V> unique_by_key(K a, K b, V v) { detail::ready(); if (a == b) return {a, v}; K o = a; V w = v; for (K i = a + 1; i != b; ++i) { ++v; if (!(*o == *i)) { ++o; ++w; *o = *i; *w = *v; } } return {o + 1, w + 1}; }
template <class K, class V, class KO, class VO, class E, class F> C2M_H std::pair<KO, VO> reduce_by_key(K a, K b, V v, KO ko, VO vo, E e, F f) { detail::ready(); while (a != b) { const detail::value_t<K> k = *a; detail::value_t<V> r = *v; for (++a, ++v; a != b && e(k, *a); ++a, ++v) r = f(r, *v); *ko = k; *vo = r; ++ko; ++vo; } return {ko, vo}; }
template <class K, class V, class KO, class VO, class E> C2M_H std::pair<KO, VO> reduce_by_key(K a, K b, V v, KO ko, VO vo, E e) { return thrust::reduce_by_key(a, b, v, ko, vo, e, thrust::plus<detail::value_t<V>>()); }
template <class K, class V, class KO, class VO> C2M_H std::pair<KO, VO> reduce_by_key(K a, K b, V v, KO ko, VO vo) { return thrust::reduce_by_key(a, b, v, ko, vo, thrust::equal_to<detail::value_t<K>>()); }
template <class K, class V, class O> C2M_H O inclusive_scan_by_key(K a, K b, V v, O o) { detail::ready(); detail::value_t<V> r = detail::value_t<V>(0); for (K i = a; i != b; ++i, ++v, ++o) { if (i != a && !(*i == *(i - 1))) r = detail::value_t<V>(0); r = r + *v; *o = r; } return o; }
template <class K, class V, class O> C2M_H O exclusive_scan_by_key(K a, K b, V v, O o) { detail::ready(); detail::value_t<V> r = detail::value_t<V>(0); for (K i = a; i != b; ++i, ++v, ++o) { if (i != a && !(*i == *(i - 1))) r = detail::value_t<V>(0); const detail::value_t<V> x = *v; *o = r; r = r + x; } return o; }
template <class I, class T> C2M_H ptrdiff_t count(I a, I b, const T& v) { detail::ready(); return std::count(a, b, v); }
template <class I, class F> C2M_H ptrdiff_t count_if(I a, I b, F f) { detail::ready(); return std::count_if(a, b, f); }
template <class I, class T> C2M_H I find(I a, I b, const T& v) { detail::ready(); return std::find(a, b, v); }
template <class I, class F> C2M_H I find_if(I a, I b, F f) { detail::ready(); return std::find_if(a, b, f); }
template <class I> C2M_H I max_element(I a, I b) { detail::ready(); return std::max_element(a, b); }
template <class I, class F> C2M_H I max_element(I a, I b, F f) { detail::ready(); return std::max_element(a, b, f); }
template <class I> C2M_H I min_element(I a, I b) { detail::ready(); return std::min_element(a, b); }
template <class I, class F> C2M_H I min_element(I a, I b, F f) { detail::ready(); return std::min_element(a, b, f); }
template <class I> C2M_H std::pair<I, I> minmax_element(I a, I b) { detail::ready(); return {std::min_element(a, b), std::max_element(a, b)}; }
template <class I, class F> C2M_H bool all_of(I a, I b, F f) { detail::ready(); return std::all_of(a, b, f); }
template <class I, class F> C2M_H bool any_of(I a, I b, F f) { detail::ready(); return std::any_of(a, b, f); }
template <class I, class F> C2M_H bool none_of(I a, I b, F f) { detail::ready(); return std::none_of(a, b, f); }
template <class I, class J> C2M_H bool equal(I a, I b, J c) { detail::ready(); return std::equal(a, b, c); }
template <class I, class T> C2M_H I remove(I a, I b, const T& v) { detail::ready(); return std::remove(a, b, v); }
template <class I, class F> C2M_H I remove_if(I a, I b, F f) { detail::ready(); return std::remove_if(a, b, f); }
template <class I, class S, class F> C2M_H I remove_if(I a, I b, S s, F f) { detail::ready(); I o = a; for (; a != b; ++a, ++s) if (!f(*s)) { *o = *a; ++o; } return o; }
template <class I, class T> C2M_H void replace(I a, I b, const T& x, const T& y) { detail::ready(); std::replace(a, b, x, y); }
template <class I, class F, class T> C2M_H void replace_if(I a, I b, F f, const T& y) { detail::ready(); std::replace_if(a, b, f, y); }
template <class I, class F> C2M_H I partition(I a, I b, F f) { detail::ready(); return std::stable_partition(a, b, f); }
template <class I> C2M_H void reverse(I a, I b) { detail::ready(); std::reverse(a, b); }
template <class M, class I, class O> C2M_H O gather(M a, M b, I from, O o) { detail::ready(); for (; a != b; ++a, ++o) *o = from[*a]; return o; }
template <class I, class M, class O> C2M_H void scatter(I a, I b, M m, O o) { detail::ready(); for (; a != b; ++a, ++m) o[*m] = *a; }
template <class I, class O> C2M_H O adjacent_difference(I a, I b, O o) { detail::ready(); if (a == b) return o; detail::value_t<I> last = *a; *o = last; for (++a, ++o; a != b; ++a, ++o) { const detail::value_t<I> v = *a; *o = v - last; last = v; } return o; }
template <class I, class J, class O> C2M_H O merge(I a, I b, J c, J d, O o) { detail::ready(); return std::merge(a, b, c, d, o); }
template <class I, class T> C2M_H I lower_bound(I a, I b, const T& v) { detail::ready(); return std::lower_bound(a, b, v); }
template <class I, class T> C2M_H I upper_bound(I a, I b, const T& v) { detail::ready(); return std::upper_bound(a, b, v); }
template <class I, class F> C2M_H std::pair<I, I> minmax_element(I a, I b, F f) { detail::ready(); return {std::min_element(a, b, f), std::max_element(a, b, f)}; }
template <class I, class F> C2M_H void tabulate(I a, I b, F f) { detail::ready(); for (ptrdiff_t i = 0; a != b; ++a, ++i) *a = f(i); }
template <class I, class O, class F> C2M_H O remove_copy_if(I a, I b, O o, F f) { detail::ready(); for (; a != b; ++a) if (!f(*a)) { *o = *a; ++o; } return o; }
template <class I, class O, class T> C2M_H O remove_copy(I a, I b, O o, const T& v) { detail::ready(); for (; a != b; ++a) if (!(*a == v)) { *o = *a; ++o; } return o; }
template <class I, class O, class F, class T> C2M_H O replace_copy_if(I a, I b, O o, F f, const T& v) { detail::ready(); for (; a != b; ++a, ++o) if (f(*a)) *o = v; else *o = *a; return o; }
template <class I, class O, class Q, class F> C2M_H std::pair<O, Q> partition_copy(I a, I b, O yes, Q no, F f) { detail::ready(); for (; a != b; ++a) if (f(*a)) { *yes = *a; ++yes; } else { *no = *a; ++no; } return {yes, no}; }
template <class I, class F> C2M_H I stable_partition(I a, I b, F f) { return thrust::partition(a, b, f); }
template <class I, class F> C2M_H I partition_point(I a, I b, F f) { detail::ready(); return std::partition_point(a, b, f); }
template <class I, class J> C2M_H std::pair<I, J> mismatch(I a, I b, J c) { detail::ready(); for (; a != b && *a == *c; ++a, ++c) {} return {a, c}; }
template <class I, class J, class F> C2M_H std::pair<I, J> mismatch(I a, I b, J c, F f) { detail::ready(); for (; a != b && f(*a, *c); ++a, ++c) {} return {a, c}; }
template <class I, class J> C2M_H J swap_ranges(I a, I b, J c) { detail::ready(); for (; a != b; ++a, ++c) { const detail::value_t<I> v = *a; *a = *c; *c = v; } return c; }
template <class I, class O> C2M_H O uninitialized_copy(I a, I b, O o) { return thrust::copy(a, b, o); }
template <class I, class T> C2M_H void uninitialized_fill(I a, I b, const T& v) { thrust::fill(a, b, v); }
template <class I, class O, class F, class T, class G> C2M_H O transform_exclusive_scan(I a, I b, O o, F f, T r, G g) { detail::ready(); for (; a != b; ++a, ++o) { const T v = f(*a); *o = r; r = g(r, v); } return o; }
template <class I, class O, class F, class G> C2M_H O transform_inclusive_scan(I a, I b, O o, F f, G g) { detail::ready(); if (a == b) return o; auto r = f(*a); *o = r; for (++a, ++o; a != b; ++a, ++o) { r = g(r, f(*a)); *o = r; } return o; }
#define C2M_SET(N) template <class I, class J, class O> C2M_H O N(I a, I b, J c, J d, O o) { detail::ready(); return std::N(a, b, c, d, o); } template <class I, class J, class O, class F> C2M_H O N(I a, I b, J c, J d, O o, F f) { detail::ready(); return std::N(a, b, c, d, o, f); }
C2M_SET(set_union) C2M_SET(set_intersection) C2M_SET(set_difference) C2M_SET(set_symmetric_difference)
#undef C2M_SET
typedef std::minstd_rand default_random_engine; typedef std::minstd_rand minstd_rand;
template <class T = float> using uniform_real_distribution = std::uniform_real_distribution<T>;
template <class T = int> using uniform_int_distribution = std::uniform_int_distribution<T>;
template <class T = float> using normal_distribution = std::normal_distribution<T>;
namespace random { using thrust::normal_distribution; }
template <class I, class G> C2M_H void shuffle(I a, I b, G& g) { detail::ready(); std::shuffle(a, b, g); }
C2M_ALSO(copy) C2M_ALSO(copy_n) C2M_ALSO(copy_if) C2M_ALSO(fill) C2M_ALSO(fill_n) C2M_ALSO(generate) C2M_ALSO(sequence) C2M_ALSO(for_each) C2M_ALSO(for_each_n) C2M_ALSO(transform) C2M_ALSO(transform_if) C2M_ALSO(reduce) C2M_ALSO(transform_reduce) C2M_ALSO(inner_product) C2M_ALSO(inclusive_scan) C2M_ALSO(exclusive_scan)
C2M_ALSO(sort) C2M_ALSO(stable_sort) C2M_ALSO(sort_by_key) C2M_ALSO(stable_sort_by_key) C2M_ALSO(is_sorted) C2M_ALSO(unique) C2M_ALSO(unique_copy) C2M_ALSO(unique_by_key) C2M_ALSO(reduce_by_key) C2M_ALSO(inclusive_scan_by_key) C2M_ALSO(exclusive_scan_by_key) C2M_ALSO(count) C2M_ALSO(count_if) C2M_ALSO(find) C2M_ALSO(find_if)
C2M_ALSO(max_element) C2M_ALSO(min_element) C2M_ALSO(minmax_element) C2M_ALSO(all_of) C2M_ALSO(any_of) C2M_ALSO(none_of) C2M_ALSO(equal) C2M_ALSO(remove) C2M_ALSO(remove_if) C2M_ALSO(replace) C2M_ALSO(replace_if) C2M_ALSO(partition) C2M_ALSO(reverse) C2M_ALSO(gather) C2M_ALSO(scatter) C2M_ALSO(adjacent_difference) C2M_ALSO(merge) C2M_ALSO(lower_bound) C2M_ALSO(upper_bound) C2M_ALSO(shuffle) C2M_ALSO(tabulate) C2M_ALSO(remove_copy) C2M_ALSO(remove_copy_if) C2M_ALSO(replace_copy_if) C2M_ALSO(partition_copy) C2M_ALSO(stable_partition) C2M_ALSO(partition_point)
C2M_ALSO(mismatch) C2M_ALSO(swap_ranges) C2M_ALSO(uninitialized_copy) C2M_ALSO(uninitialized_fill) C2M_ALSO(transform_exclusive_scan) C2M_ALSO(transform_inclusive_scan) C2M_ALSO(set_union) C2M_ALSO(set_intersection) C2M_ALSO(set_difference) C2M_ALSO(set_symmetric_difference)
#undef C2M_ALSO
#undef C2M_POLICY
}
#undef C2M_H
#undef C2M_BOTH
