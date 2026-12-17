// included by the other files, as many projects do
static __global__ void scale(float* p, float by, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) p[i] *= by;
}
