# Changes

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
