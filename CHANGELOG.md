# Changes

## 0.3.0

Wrong results that are now right. If you ported something with 0.2.0, translate it again or copy the new `c2m` folder:

- A kernel that reaches its memory through a pointer inside a struct could run before the kernel ahead of it in the same stream had finished. Metal orders kernels by the buffers they are given and does not see such pointers. Each kernel now waits for the one before it.
- `cub::DeviceRadixSort` ignored its first and last bit and always sorted by the whole key.
- Conversion from `double` to half and bfloat16 rounded twice, which could give the neighbouring value.
- `cuda2metal check` used the host's branch of `#ifdef __CUDA_ARCH__` inside kernels, so it compared the GPU with the wrong code.

New:

- Structs whose pointers lead to different kinds of memory: one struct per combination, like functions.
- Lambdas written on the host and handed to kernels. Kernels as values: tables, members and arguments that are launched later. Functions as values inside kernels (C2M013).
- Large sorts, sums and scans of Thrust and CUB run on the GPU: 16 million integers in 8 ms instead of 760 on an M4 Pro.
- An error from Metal's compiler or clang names the line of the CUDA source (C2M204), and `port` asks Metal's compiler without being told to. Mistakes inside a library call are reported where the program calls it.
- `cuda::atomic`, `cuda::atomic_ref`, much of `cuda::std`, cooperative groups of every kind up to one block.
- The driver API for modules, functions and variables; graphs and stream capture; memory pools; 3D copies.
- The rest of CUDA's integer, packed, half and bfloat16 functions, directed rounding, gamma and error functions.
- More of Thrust (set operations, `tabulate`), CUB (`DeviceHistogram`, `DevicePartition`, `DeviceRunLengthEncode`, `DeviceFor`) and NVTX.
- Multiplying and dividing `__int128` is refused with a message: Metal accepts it, and then its driver's compiler crashes.

## 0.2.0

- `cuda2metal check` and `make check`: every kernel runs on the CPU as well, from its original source, and the results are compared. `--cpu-only` leaves the GPU alone.
- Safe mode: loops stop after a set number of steps, so that a bug cannot freeze the Mac. On in `run` and `check`, optional in `port`.
- One address for CPU and GPU: managed and pinned memory can hold pointers that kernels follow.
- cuBLAS, cuFFT, cuRAND, and the much-used parts of Thrust and CUB.
- Cooperative groups up to one block, votes at barriers, kernels with more than 31 arguments, pointers to pointers, simple base classes.
- `cudaHostGetDevicePointer` gives an address the CPU can use too.
- New warning C2M011 for kernels that return before a barrier.
- HeCBench: 360 of 578 programs build without changes, up from 319.

## 0.1.0

First version.
