// the C++ standard library inside kernels: std:: for what is constexpr or maths, cuda::std:: for the rest
#include <cuda_runtime.h>
#include <cuda/std/array>
#include <cuda/std/bit>
#include <cuda/std/cmath>
#include <cuda/std/functional>
#include <cuda/std/complex>
#include <cuda/std/limits>
#include <cuda/std/optional>
#include <cuda/std/span>
#include <cuda/std/type_traits>
#include <cuda/std/utility>
#include <algorithm>
#include <cmath>
#include <limits>
#include <type_traits>
#include <utility>
#include "check.h"

template <class T> __host__ __device__ int maths(T a, T b, T* o) {          // a in 1..5, b in -1..1
    int k = 0;
    o[k++] = std::cbrt(a); o[k++] = std::hypot(a, b); o[k++] = std::erf(b); o[k++] = std::erfc(b); o[k++] = std::exp2(b); o[k++] = std::expm1(b); o[k++] = std::log1p(a); o[k++] = std::log2(a); o[k++] = std::log10(a);
    o[k++] = std::fmin(a, b); o[k++] = std::fmax(a, b); o[k++] = std::fma(a, b, a); o[k++] = std::fdim(a, b); o[k++] = std::copysign(a, b); o[k++] = std::trunc(a * b); o[k++] = std::rint(a * b); o[k++] = std::nearbyint(a * b);
    o[k++] = std::ldexp(a, 3); o[k++] = std::remainder(a, T(0.75)); o[k++] = std::asinh(b); o[k++] = std::acosh(a); o[k++] = std::atanh(b * T(0.5)); o[k++] = std::sinh(b); o[k++] = std::cosh(b); o[k++] = (T)std::lround(a * b);
    o[k++] = std::sqrt(a) + std::pow(a, b) + std::exp(b) + std::log(a) + std::sin(a) + std::cos(b) + std::tan(b) + std::tanh(a) + std::atan2(a, b) + std::acos(b) + std::asin(b) + std::atan(a);
    o[k++] = std::abs(b) + std::fabs(b) + std::floor(a) + std::ceil(a) + std::round(a) + std::fmod(a, T(0.6)); o[k++] = std::tgamma(a); o[k++] = std::lgamma(a); o[k++] = std::nextafter(a, b);
    return k;
}
template <class T> __global__ void maths_on_gpu(const T* a, const T* b, T* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    T o[40];
    const int k = maths(a[i], b[i], o);
    for (int j = 0; j < k; ++j) out[j * n + i] = o[j];
}
template <class T, class U> __host__ __device__ typename std::common_type<T, U>::type half_of(const T& a, const U& b) { typedef std::decay_t<const T&> plain; plain s = a; return (s + b) / 2; }
template <class T> __host__ __device__ int kind() {
    return std::is_floating_point<T>::value + 2 * std::is_arithmetic_v<T> + 4 * std::is_same<std::remove_cv_t<T>, int>::value + 8 * std::is_signed<T>::value + 16 * std::is_pointer<T>::value + 32 * (std::is_same_v<T, double> ? 1 : 0) + 64 * std::is_void<T>::value;
}
template <class T> __host__ __device__ int bounds(T* o) { o[0] = std::numeric_limits<T>::max(); o[1] = std::numeric_limits<T>::lowest(); o[2] = std::numeric_limits<T>::min(); o[3] = std::numeric_limits<T>::epsilon(); return std::numeric_limits<T>::digits; }
__host__ __device__ int language(int i, float* o) {
    int k = 0;
    int a = i, b = i * 3 % 7;
    std::swap(a, b); int c = std::move(a);
    o[k++] = a + 10 * b + 100 * c; o[k++] = std::min(a, b) + 10 * std::max(a, b) + 100 * std::clamp(i, 2, 5);
    o[k++] = half_of(3, 4.5f) + half_of(i, 1); o[k++] = kind<float>(); o[k++] = kind<const int>(); o[k++] = kind<unsigned>(); o[k++] = kind<int*>(); o[k++] = kind<double>(); o[k++] = kind<void>();
    float lf[4]; o[k++] = bounds(lf); for (int j = 0; j < 4; ++j) o[k++] = lf[j];
    int li[4]; o[k++] = bounds(li); for (int j = 0; j < 3; ++j) o[k++] = (float)li[j];
    o[k++] = std::plus<int>()(i, 2) + std::less<>()(i, 9) + cuda::std::multiplies<float>{}(i, 0.5f) + cuda::std::bit_xor<int>()(i, 5) + std::negate<int>()(i);
    return k;
}
struct Cell { cuda::std::array<int, 3> n; cuda::std::pair<int, float> p; };
__host__ __device__ cuda::std::pair<int, float> both(int i) { return cuda::std::make_pair(i + 1, i * 0.5f); }
__host__ __device__ cuda::std::optional<int> maybe(int i) { if (i % 3 == 0) return cuda::std::nullopt; return i * 2; }
__host__ __device__ int sum(cuda::std::span<const int> s) { int t = 0; for (int v : s) t += v; return t * 10 + (int)s.size(); }
__host__ __device__ int library(int i, float* o) {
    int k = 0;
    cuda::std::array<float, 4> a{{1, 2, 3, 4}}; a[i & 3] += i; float s = 0; for (float v : a) s = s * 2 + v;
    o[k++] = s; o[k++] = a.size() + a.front() + 10 * a.back() + (a.empty() ? 100 : 0); a.fill(2.5f); o[k++] = a[0] + a.data()[3];
    cuda::std::array<int, 2> x{{i, 1}}, y{{3, 1}}; o[k++] = (x == y) + 2 * (x != y);
    auto p = both(i); cuda::std::swap(p.first, x[1]); o[k++] = p.first * 100 + p.second + x[1];
    auto m = maybe(i); o[k++] = m ? *m + m.value() : -1; o[k++] = m.value_or(77) + 1000 * m.has_value(); m.reset(); o[k++] = m.has_value();
    unsigned u = i * 2654435761u; o[k++] = cuda::std::popcount(u) + 100 * cuda::std::countl_zero(u >> 5) + 10000 * cuda::std::countr_zero(u << 3); o[k++] = (float)(cuda::std::rotl(u, 7) ^ cuda::std::rotr(u, 9));
    o[k++] = cuda::std::bit_ceil((unsigned)i + 1) + cuda::std::bit_floor((unsigned)i + 1) * 1000 + cuda::std::bit_width((unsigned)i) * 100000; o[k++] = cuda::std::has_single_bit((unsigned)i); o[k++] = (float)cuda::std::bit_cast<unsigned>(1.0f + i);
    cuda::std::complex<float> z(i * 0.25f, 1), w(2, -0.5f); z = z * w + w / z - cuda::std::conj(z); z *= 2.0f; z += w;
    o[k++] = z.real(); o[k++] = z.imag(); o[k++] = cuda::std::abs(z); o[k++] = cuda::std::arg(w); o[k++] = cuda::std::norm(z); auto e = cuda::std::exp(w); o[k++] = e.real(); o[k++] = e.imag(); auto r = cuda::std::polar(2.0f, 0.5f); o[k++] = r.real() + r.imag();
    int raw[5] = {i, 2, 3, 4, 5}; o[k++] = sum(cuda::std::span<const int>(raw, 4)); cuda::std::span<int> view(raw, 5); view[2] = 9; o[k++] = raw[2] + view.subspan(1, 2).back(); int was = cuda::std::exchange(raw[0], 50); o[k++] = was + raw[0];
    o[k++] = cuda::std::min(i, 4) + cuda::std::max(i, 9) + cuda::std::clamp(i, 1, 3) + cuda::std::sqrt(4.0f) + cuda::std::numeric_limits<short>::max() + cuda::std::is_same_v<int, float>;
    return k;
}
__global__ void everything(Cell* cells, const cuda::std::array<int, 3>* in, float* out, int n) {
    int i = threadIdx.x;
    float o[40];
    int k = language(i, o);
    for (int j = 0; j < k; ++j) out[j * n + i] = o[j];
    int m = library(i, o);
    for (int j = 0; j < m; ++j) out[(k + j) * n + i] = o[j];
    // the same types in GPU memory
    cells[i].n = in[i]; cells[i].n[1] += in[i][2]; cells[i].p.first = i; cells[i].p.second = in[i].back() * 0.5f;
    __shared__ cuda::std::array<int, 64> box;
    box[i] = i; __syncthreads();
    cells[i].n[2] = box[(i + 5) % 64];
}
int main() {
    const int n = 64;
    std::vector<float> a(n), b(n); std::vector<double> da(n), db(n);
    for (int i = 0; i < n; ++i) { a[i] = da[i] = 1.03125 + i / 16.0; b[i] = db[i] = (i - 31.5) / 32; }
    float* out = gpu<float>(40 * n); double* dout = gpu<double>(40 * n);
    maths_on_gpu<<<1, n>>>(to_gpu(a), to_gpu(b), out, n);
    maths_on_gpu<<<1, n>>>(to_gpu(da), to_gpu(db), dout, n);
    std::vector<float> o = to_cpu(out, 40 * n); std::vector<double> d = to_cpu(dout, 40 * n);
    for (int i = 0; i < n; ++i) {
        float w[40]; double e[40]; const int k = maths(a[i], b[i], w); maths(da[i], db[i], e);
        for (int j = 0; j < k; ++j) { CHECK(fabsf(o[j * n + i] - w[j]) <= 3e-6f * fabsf(w[j]) + 1e-6f, "std:: function %d of %g, %g: %.9g, expected %.9g", j, a[i], b[i], o[j * n + i], w[j]); CHECK(fabs(d[j * n + i] - e[j]) <= 4e-15 * fabs(e[j]) + 1e-15, "std:: function %d of %g, %g: %.17g, expected %.17g", j, da[i], db[i], d[j * n + i], e[j]); }
    }
    std::vector<cuda::std::array<int, 3>> in(n); for (int i = 0; i < n; ++i) in[i] = {{i, i * 2, i * 3}};
    Cell* cells = gpu<Cell>(n); float* many = gpu<float>(80 * n);
    everything<<<1, n>>>(cells, to_gpu(in), many, n);
    std::vector<Cell> c = to_cpu(cells, n); o = to_cpu(many, 80 * n);
    OK(cudaGetLastError());
    for (int i = 0; i < n; ++i) {
        float w[80]; int k = language(i, w); k += library(i, w + k);
        for (int j = 0; j < k; ++j) CHECK(o[j * n + i] == w[j] || fabsf(o[j * n + i] - w[j]) <= 2e-6f * fabsf(w[j]) + 1e-6f, "value %d, thread %d: %g, expected %g", j, i, o[j * n + i], w[j]);
        CHECK(c[i].n[0] == i && c[i].n[1] == i * 5 && c[i].n[2] == (i + 5) % 64 && c[i].p.first == i && c[i].p.second == i * 1.5f, "cell %d: %d %d %d %d %g", i, c[i].n[0], c[i].n[1], c[i].n[2], c[i].p.first, c[i].p.second);
    }
    return finish();
}
