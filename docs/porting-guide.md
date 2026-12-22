# Porting guide

How CUDA's ideas map to Metal, where the two behave differently, and what to do about the parts a translator cannot decide for you.

## The short version

1. `cuda2metal scan my_project/` tells you what you are in for.
2. `cuda2metal port my_project/ -o out/` writes the port. Read `out/PORTING.md`.
3. Fix what it lists under "Needs a person".
4. `make -C out check ARGS="..."` runs every kernel on the CPU as well, from the original source, and compares.
5. Then make it idiomatic and fast, one kernel at a time, running `make check` as you go.

If you still have an NVIDIA machine, save the CUDA version's outputs to files too. `make check` tells you that the Metal code does what the CUDA source says, not that the CUDA program was right.

## The same thing under another name

| CUDA | Metal | Notes |
|---|---|---|
| thread, warp, block, grid | thread, SIMD group, threadgroup, grid | a SIMD group is 32 wide on Apple GPUs, like a warp |
| `__global__ void f(...)` | `kernel void f(...)` | |
| `threadIdx` | `[[thread_position_in_threadgroup]]` | arguments, not globals: helpers that need them take them as parameters |
| `blockIdx` | `[[threadgroup_position_in_grid]]` | |
| `blockDim`, `gridDim` | `[[threads_per_threadgroup]]`, `[[threadgroups_per_grid]]` | |
| `blockIdx.x * blockDim.x + threadIdx.x` | `[[thread_position_in_grid]]` | Metal has it ready-made |
| global memory, `T*` | `device T*` | |
| `__shared__` | `threadgroup` | 32 KB per block |
| local variables, `T*` to them | `thread T*` | |
| `__constant__` | `constant`, passed as an argument | a table with fixed contents can stay at file scope |
| `__syncthreads()` | `threadgroup_barrier(mem_flags::mem_device \| mem_flags::mem_threadgroup)` | use only `mem_threadgroup` if the block shares nothing through global memory |
| `__syncwarp()` | `simdgroup_barrier(...)` | |
| `__shfl_down_sync(m, v, d)` | `simd_shuffle_down(v, d)` | differs at the edge: CUDA returns your own value, Metal leaves it undefined |
| the warp reduction loop with `__shfl_xor_sync` | `simd_sum(v)`, `simd_max(v)`... | shorter and faster |
| `__ballot_sync` | `simd_ballot` | |
| `atomicAdd(p, v)` | `atomic_fetch_add_explicit((device atomic_int*)p, v, memory_order_relaxed)` | |
| `sqrtf`, `expf`... | `sqrt`, `exp`... | in `precise::` and `fast::` versions |
| `__sinf`, `__expf`... | `fast::sin`, `fast::exp`... | |
| `float3` (12 bytes) | `packed_float3` | Metal's own `float3` takes 16 bytes |
| `cudaMalloc` | `newBufferWithLength:options:` | shared storage: the CPU can read it without copying |
| `cudaStream_t` | `MTLCommandQueue` | |
| `cudaEvent_t` | `MTLSharedEvent`, or a command buffer's `GPUStartTime` and `GPUEndTime` | |
| `cudaTextureObject_t` | `texture2d<float>` and `sampler` arguments | |

`cuda2metal_device.h` defines the CUDA names in terms of the Metal ones, so translated code keeps its CUDA spelling. Replace it call by call whenever you like.

## Where they behave differently

**Pointers have a memory space.** A function taking `device float*` cannot be given a `thread float*`. cuda2metal prints one overload for each combination in use. If you write new helpers, decide early which memory they work on.

**There are no writable globals.** `__device__` and `__constant__` variables become arguments that are passed down to whoever needs them.

**The compiler is fast and loose by default.** `metal` assumes there are no NaNs or infinities and reorders arithmetic unless told not to. CUDA does not. Build with `-fno-fast-math` (the generated Makefile does), and turn fast math on later, kernel by kernel, if the results allow. For shaders compiled while the program runs, the setting is `MTLCompileOptions.mathMode`.

**Subnormal floats become zero.** Adding 1e-38 to itself gives 0 on an Apple GPU and 2e-38 on an NVIDIA one. It matters for code that divides by tiny differences.

**Constants like `0.5` are float.** In C++ they are double, so `x * 0.1` is computed in double and rounded back. Metal does it in float, which can change the last digit. With integers it can matter more: `n * 0.5` goes wrong above 16,777,216. `--strict-double` reproduces C++ exactly, slowly.

**`double` does not exist.** The emulation in `cuda2metal_double.h` gives the right bits at 11 to 60 times the cost. Good for a few accumulators; for a hot loop, consider float with compensated summation, or a pair of floats.

**Recursion compiles and gives wrong answers.** Apple's compiler accepts it. In a test, a recursive Fibonacci returned 1 for every input above 1. Use a loop and an array as the stack.

**Shared memory is 32 KB, not 48 or more,** and the limit on threads per block drops below 1024 for kernels that use many registers. The runtime rebuilds the kernel for the block size you ask for and tells you if it cannot.

**A kernel that never ends can freeze the Mac.** The same GPU draws the screen, and macOS does not reliably stop a runaway kernel. Typical causes: a loop that waits for another thread, a lock, a wrong exit condition. `run` and `check` count loop steps and stop in time; a plain port does not, unless you use `--guard`. Try new kernels with `check`, and small grids, first.

**Every thread has to reach every barrier.** CUDA lets the rest of a block carry on when some threads have returned. Metal expects all of them, and may wait for ever. Instead of `if (i >= n) return;` before a `__syncthreads()`, keep the thread and skip its work. C2M011 points at such kernels, and `check` refuses to send one to the GPU if it really happens.

**Do not build locks.** Threads of a SIMD group run in step. If one holds a lock while its neighbours spin on it, the compiler may have arranged things so that it can never let go. This is also why there is no emulation of 64-bit compare-and-swap here: the attempt froze the test machine.

**Memory is one pool.** Memory from `cudaMalloc`, `cudaMallocManaged` and `cudaMallocHost` can be used by the CPU and the GPU through the same pointer. A `cudaMemcpy` is an ordinary copy and often unnecessary: once the port works, write into the buffer directly. Wait for the GPU (`cudaDeviceSynchronize`) before touching memory that a kernel is using. Memory you allocated yourself and passed to `cudaHostRegister` has two addresses: your own, for the CPU, and the one from `cudaHostGetDevicePointer`, which works on both sides. Store the second one if a kernel has to follow it from inside a struct.

## Libraries

These headers are included and work without changes to your code:

| CUDA | Here |
|---|---|
| cuBLAS (`cublas_v2.h`) | vector, matrix and batched routines in all four types, and mixed-precision `cublasGemmEx`, on Apple's Accelerate |
| cuFFT (`cufft.h`) | any size, 1 to 3 dimensions, batches and strides, single and double |
| cuRAND (`curand.h`, `curand_kernel.h`) | uniform and normal numbers on the host and in kernels. Not NVIDIA's sequences |
| Thrust | vectors, the usual iterators, and about 60 algorithms: sorting, scans, reductions, copying, searching, set operations. Not `merge_by_key` or `binary_search` |
| CUB | in kernels `BlockReduce`, `WarpReduce` and `BlockScan`; from the host `DeviceReduce`, `DeviceScan`, `DeviceRadixSort`, `DeviceSelect`, `DevicePartition`, `DeviceSegmentedReduce`, `DeviceHistogram`, `DeviceRunLengthEncode`, `DeviceFor` |
| cooperative groups | blocks, tiles up to 32, reductions and scans. No barrier across the grid |

Library functions called from the host wait for the GPU and then work on the same memory. They run on the CPU, except these of Thrust and CUB, which go to the GPU if there is enough to do:

| On the GPU | From | Which elements |
|---|---|---|
| `sort`, `stable_sort`, `sort_by_key`, `DeviceRadixSort`, up or down | 20,000 | whole numbers, `float` and `double` as keys, any plain type as values. With your own comparison function: CPU |
| `reduce`, `inclusive_scan`, `exclusive_scan`, `DeviceReduce`, `DeviceScan` for sum, minimum and maximum | 500,000 | `int`, `long long`, their unsigned versions, `float`. `double`: CPU |

Milliseconds on an M4 Pro, one CPU core against the GPU, best of a few runs:

| Elements | sort `int` | sort pairs of `int` | sort `double` | sum `float` | running sum `float` |
|---|---|---|---|---|---|
| 64,000 | 2.4 / 0.5 | 3.1 / 0.6 | 2.8 / 1.0 | 0.04 / 0.15 | 0.03 / 0.20 |
| 1,000,000 | 39 / 2.4 | 73 / 1.2 | 51 / 1.5 | 0.55 / 0.14 | 0.49 / 0.17 |
| 16,000,000 | 762 / 8.5 | 3347 / 13 | 991 / 21 | 9.0 / 0.4 | 7.9 / 1.0 |

`c2m::parallel::sort_from` and `sum_from` hold the two limits; set them to `~(size_t)0` to keep everything on the CPU. A sum of floats depends on the order of adding, so the last digits can differ between CPU and GPU, as they do between any two GPUs. If a profile says the rest is too slow, or the library is not in the list, this is the nearest thing on a Mac:

| CUDA | Closest on Apple platforms |
|---|---|
| cuBLAS, cuBLASLt | `MPSMatrixMultiplication`, MPSGraph |
| cuFFT | MPSGraph's Fourier transform operations |
| cuSOLVER | `MPSMatrixDecompositionLU` and `...Cholesky`, or LAPACK in Accelerate |
| cuSPARSE | Accelerate's sparse solvers, on the CPU |
| cuDNN | MPSGraph, MLX, Core ML |
| NPP | Metal Performance Shaders image filters, vImage |
| OptiX | Metal's ray tracing API |
| NCCL, GPUDirect | none: a Mac has one GPU |

## Calling the kernels from Swift

`PORTING.md` lists the buffer slot of every argument. The `.metal` files do not need the C++ runtime:

```swift
let pipeline = try device.makeComputePipelineState(function: library.makeFunction(name: "vector_add")!)
encoder.setComputePipelineState(pipeline)
encoder.setBuffer(a, offset: 0, index: 0)
encoder.setBuffer(b, offset: 0, index: 1)
encoder.setBuffer(c, offset: 0, index: 2)
var n = Int32(count)
encoder.setBytes(&n, length: 4, index: 3)
// vector_add<<<(n + 255) / 256, 256>>>(a, b, c, n)
encoder.dispatchThreadgroups(MTLSize(width: (count + 255) / 256, height: 1, depth: 1),
                             threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
```

Set the `-fno-fast-math` equivalent in Xcode under Metal Compiler, Math Mode: Safe. Structs holding pointers need the memory they point to made resident with `useResource` or an `MTLResidencySet`.

To mix your own Metal code with the C++ runtime, `c2m::metal_buffer(pointer, &offset)` returns the `MTLBuffer` behind any CUDA pointer.

## Making it fast

In the order that usually pays:

1. **Remove copies.** See "Memory is one pool" above.
2. **Compute shared values once.** CUDA code often recomputes per-frame values in every block because it is cheap there. One small kernel that writes them to a buffer can beat any tuning of the big one.
3. **Use the whole-SIMD-group functions:** `simd_sum` instead of shuffle loops.
4. **Narrow the barriers** to `mem_threadgroup` where that is all the block shares.
5. **Use `half`** where 11 bits of precision are enough. It needs half the registers and half the memory traffic.
6. **Try larger blocks** for kernels that were tuned for an NVIDIA card's cache, and smaller ones if `C2M_TRACE=1` shows the thread limit dropping.

Measure with `cudaEventElapsedTime`, which reads the GPU's own clock, or with Xcode's Metal debugger, which works on the generated code as on any other.

## Checking the result

- `make check` compares each kernel's first 5 launches (`C2M_CHECK_LAUNCHES`) with its original source running on the CPU. Integers must be equal; floats may differ by a thousandth of their value before it complains, and the report shows the largest difference. Kernels that read textures are skipped.
- A kernel whose result depends on which thread comes first differs without being wrong. If that surprises you, you may have found a race in the original: the first run of this tool on its own tests did.
- Programs that branch on a rounded number differ in a few places. The ray tracer in `examples` shows 327 visibly different pixels of 819,200 between CPU and GPU. Compiled for the CPU twice with different rounding, it differs from itself in 315. The same average brightness and a similar count say the port is right; thousands of wrong values would not.
- Set `C2M_TRACE=1` to see every kernel built and launched.
- Set `MTL_SHADER_VALIDATION=1` to have Metal catch reads and writes outside buffers.
- Check `cudaGetLastError()` after launches: a launch that fails leaves memory unchanged, and zeros can look like a result.
- Compare with the CUDA version's saved outputs. Expect differences in the last one or two digits of `float` results and treat anything larger as a bug until you can explain it.
