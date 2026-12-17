// shared by the test programs: every check prints what was wrong, and the last line is PASS or FAIL
#pragma once
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
static int g_failures = 0;
#define CHECK(cond, ...) do { if (!(cond)) { if (g_failures++ < 20) { printf("FAIL line %d: ", __LINE__); printf(__VA_ARGS__); printf("\n"); } } } while (0)
#define OK(call) do { cudaError_t e_ = (call); CHECK(e_ == cudaSuccess, "%s -> %s", #call, cudaGetErrorString(e_)); } while (0)
static int finish() {
    OK(cudaDeviceSynchronize());
    OK(cudaGetLastError());
    printf(g_failures ? "FAIL (%d)\n" : "PASS\n", g_failures);
    return g_failures != 0;
}
template <class T> T* to_gpu(const std::vector<T>& v) { T* p; OK(cudaMalloc((void**)&p, v.size() * sizeof(T))); OK(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice)); return p; }
template <class T> std::vector<T> to_cpu(const T* p, size_t n) { std::vector<T> v(n); OK(cudaMemcpy(v.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost)); return v; }
template <class T> T* gpu(size_t n) { T* p; OK(cudaMalloc((void**)&p, n * sizeof(T))); OK(cudaMemset(p, 0, n * sizeof(T))); return p; }
