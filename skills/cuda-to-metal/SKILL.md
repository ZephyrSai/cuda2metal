---
name: cuda-to-metal
description: Port CUDA code to Apple's Metal. Use when asked to run, port or convert CUDA (.cu files, kernels, cudaMalloc, __global__, <<<grid, block>>>) on a Mac or Apple silicon, or to write a Metal version of a CUDA kernel.
---

# Porting CUDA to Metal

Use the translator for the mechanical part and your judgement for the rest. Do not rewrite kernels by hand that the tool can translate: hand-written ports lose details such as edge lanes in shuffles and 12-byte `float3`.

## Steps

1. Get the tool if it is missing: `git clone https://github.com/ZephyrSai/cuda2metal`, then `python3 -m cuda2metal doctor` from that folder.
2. Look for a reference: saved outputs from the CUDA version, or a CPU version in the project. If there is none, `check` (step 6) still compares the port with the original kernels running on the CPU.
3. `python3 -m cuda2metal port <files> -I <include folders> -D <macros> -o <out>`. Take flags from the project's build files.
4. Read `<out>/PORTING.md`. Work through "Needs a person" first. `python3 -m cuda2metal explain <code>` gives the reason and the usual fix.
5. Prefer fixing the CUDA source and translating again over editing the output, until nothing is left that the tool can do. Then edit the output.
6. `make -C <out> check ARGS="..."`. It runs every kernel on the CPU first and then compares the GPU's results, so nothing that hangs on the CPU reaches the GPU. Use at least two inputs, one of them not a multiple of the block size. Fix everything marked DIFFERENT, or explain it (results that depend on thread order).
7. Only then build and run the port itself, and compare with the reference if you have one.

## Fixes that come up most

| Message | Do this |
|---|---|
| C2M103 two memory spaces | move the code after the branch into a function, call it from both sides |
| C2M104, C2M116 64-bit atomics | 32-bit counters per block, combined at the end |
| C2M117 atomic on double | accumulate in shared memory, then one thread per block adds; or use float |
| C2M118 recursion | loop with an explicit stack array. Never silence this: Metal compiles recursion and returns wrong values |
| C2M011 return before a barrier | keep the thread and wrap its work in `if (...)`. On Metal the others may wait for ever |
| C2M102 virtual functions | make the base a member; switch on a tag for virtual calls |
| C2M201 library | cuBLAS, cuFFT, cuRAND, Thrust and CUB are built in; for others see docs/porting-guide.md |

## Rules

- **Never run a kernel that might not end.** The GPU also draws the user's screen: an endless kernel can freeze the whole Mac and cost them their open work. Use `check` or `run`, which stop runaway loops, before anything else. Give every loop that waits for something a fixed limit. Start with one small block. If a run hangs, do not run it again: find the cause on the CPU with `check --cpu-only`.
- Do not write locks or spin loops in Metal kernels. Lanes of a SIMD group can block each other for good.
- Check `cudaGetLastError()` after launches when testing. A failed launch leaves buffers unchanged, and zeros look plausible.
- Keep `-fno-fast-math` until results match. Turn it off per kernel afterwards, and compare again.
- Differences in the last one or two digits of `float` are normal. Anything larger is a bug until explained.
- Subnormal floats are flushed to zero on Apple GPUs. `double` is emulated and slow.
- Run with `MTL_SHADER_VALIDATION=1` once to catch out-of-bounds access.
- Report what you verified and against what. "It compiles" is not a result.
