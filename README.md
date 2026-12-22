# cuda2metal

Port CUDA projects to Metal. You give it `.cu` files; it gives you Metal shaders you can read and maintain, host code that builds on a Mac, and a check that the GPU gets the same answers as the original code.

![A path tracer written in CUDA, running on an Apple GPU](docs/raytracer.jpg)

*[examples/raytracer.cu](examples/raytracer.cu) is ordinary CUDA. This is its output on an M4 Pro after translation, with no edits: 1280×640, 400 samples per pixel, 0.6 seconds.*

- **Nothing to install** beyond Apple's command line tools: no CUDA toolkit, no NVIDIA GPU, no Python packages.
- **The output is yours.** It does not depend on this tool. Comments, names and formatting survive.
- **It checks the port.** `cuda2metal check` runs your kernels twice, the original source on the CPU and the Metal version on the GPU, and shows the first value that differs. You do not need an NVIDIA card.
- **It says what it could not do.** Code with no faithful Metal equivalent gets a message with the line, the reason and a fix, instead of a guess. If a compiler rejects the result, you get the line of your CUDA source, not of a generated file.
- **Pointers work as in CUDA.** Memory has one address for CPU and GPU, so linked structures and pointers inside structs just work.

## Try it

Needs an Apple silicon Mac with macOS 15 or later.

```bash
git clone https://github.com/ZephyrSai/cuda2metal
cd cuda2metal
python3 -m cuda2metal run examples/vector_add.cu
```

Port a project into a new folder and build it:

```bash
python3 -m cuda2metal port my_project/ -I my_project/include -o my_project_metal
make -C my_project_metal
```

Then see whether the port is right:

```bash
make -C my_project_metal check
```

```
cuda2metal check: every kernel on the CPU and on the GPU
  scan_block                        2 launches,   2 checked: identical
  matmul                            1 launches,   1 checked: identical
  nbody                             1 launches,   1 checked: DIFFERENT
      launch 1, acc[0] (byte 0): 38.344532 on the CPU, 1.98950851 on the GPU (1024 of 1024 differ)
  bitonic                          78 launches,   5 checked: identical
```

That is part of the output for [tests/programs/algorithms.cu](tests/programs/algorithms.cu) after I removed one `* inv` from the n-body kernel in the Metal file. The check works on Metal files you have edited by hand, which is when you need it most.

To get a `cuda2metal` command instead, run `pip install .` in the folder.

| Command | What it does |
|---|---|
| `port <files or folder> -o <folder>` | translate; `--build` also builds |
| `run <files> --args ...` | translate, build and run once, for a quick look |
| `check <files> --args ...` | the same, comparing every kernel with the CPU; `--cpu-only` leaves the GPU alone |
| `scan <files or folder>` | report what a port would involve, without writing anything |
| `explain C2M103` | explain a message |
| `doctor` | check this machine |

`-I`, `-D` and `--std` work as they do for a compiler.

### Endless loops and your screen

The GPU that runs your kernel also draws your desktop. A kernel that never ends can freeze the whole Mac until you hold down the power button; that happened while this tool was being written. So `run` and `check` build kernels in a safe mode that counts loop steps and stops a thread after 2 million (`--max-steps` changes it), and `check` tries each kernel on the CPU first. Ports are built without the counting; `port --guard` adds it. Run `check` before your first real run.

## What you get

This CUDA:

```cpp
// sum of a row, kept in shared memory while the block works on it
__device__ float total(const float* p, int n) {
    float s = 0;
    for (int i = 0; i < n; ++i) s += p[i];
    return s;
}

__global__ void normalize_rows(float* m, int width) {
    __shared__ float row[256];
    row[threadIdx.x] = m[blockIdx.x * width + threadIdx.x];
    __syncthreads();
    m[blockIdx.x * width + threadIdx.x] /= total(row, width);
}

normalize_rows<<<rows, 256>>>(m, 256);
```

becomes this Metal:

```cpp
// sum of a row, kept in shared memory while the block works on it
float total(threadgroup const float* p, int n) {
    float s = 0;
    for (int i = 0; i < n; ++i) s += p[i];
    return s;
}

kernel void normalize_rows(
    device float* m [[buffer(0)]],
    constant int& width [[buffer(1)]],
    uint3 threadIdx [[thread_position_in_threadgroup]],
    uint3 blockIdx [[threadgroup_position_in_grid]])
{
    threadgroup float row[256];
    row[threadIdx.x] = m[blockIdx.x * width + threadIdx.x];
    __syncthreads();
    m[blockIdx.x * width + threadIdx.x] /= total(row, width);
}
```

and this C++, which you can step through:

```cpp
void normalize_rows(const c2m::launch& launch, float* m, int width) {
    static c2m::kernel shader("rows", "normalize_rows");
    shader.dispatch(launch, m, width);
}

normalize_rows(c2m::launch(rows, 256), m, 256);
```

The hard part is `threadgroup` in `total`. CUDA pointers do not say what memory they point to; Metal's must. cuda2metal follows every pointer from the kernels through variables, structs, calls and returns, and writes the answer into the types. If `total` were also called on GPU memory, you would get a second overload, and structs that hold pointers get a second version in the same way.

The folder contains:

```
PORTING.md      what was translated, which buffer is which argument, and what needs you
Makefile        builds it
metal/*.metal   the kernels
*.cpp, *.h      your host code; cudaMalloc, cudaMemcpy, streams and events still work
c2m/            the CUDA runtime API on Metal and CUDA's device functions, to keep, trim or replace
check/          the original kernels as CPU code, for `make check`; delete it when you are done
```

## How well it works

**Correctness.** 113 tests. 34 programs run on the GPU and compare every result with the CPU: the math functions, every atomic, warp shuffles and votes, textures, streams, graphs, half precision, C++ features, cooperative groups, the libraries, and whole algorithms (sorting, prefix sums, matrix products, n-body). Emulated `double` matches the CPU **bit for bit** on 3.1 million cases for each of 12 operations.

**Coverage.** I ran version 0.2.0 over [HeCBench](https://github.com/zjin-lcf/HeCBench), 578 CUDA programs written by other people, with no changes to any of them. Version 0.3.0 closes many of the gaps but has not been measured yet:

| | Programs |
|---|---|
| Need a GPU library with no version here (cuSPARSE, cuBLASLt, cuSOLVER, cuDNN, ...) | 38 |
| Need a file or package that was not on my machine (MPI, Boost, ...) | 55 |
| **The other 485:** translated and built | **360** (1,235 kernels) |
| ... stopped with a message saying what needs a person | 32 |
| ... failed because of a gap in cuda2metal | 93 |

Building is not the same as giving right answers, and I have **not** run those 360 programs. [docs/hecbench.md](docs/hecbench.md) has the details and how to repeat it.

**Tested on** an M4 Pro with macOS 26.7 and Xcode 27. Other Macs should work but have not been tried.

## What to expect

- **`double` works but is slow.** Apple GPUs have none, so it is done with integers: about 60 times the cost of `float` for adding and multiplying, 11 for dividing.
- **32 KB of shared memory per block**, and no recursion, goto, virtual functions, 64-bit compare-and-swap, atomics on `double`, or barriers across the whole grid. The messages tell you when you hit one of these.
- **Very small floats become zero.** Apple GPUs flush subnormal numbers (below about 10⁻³⁸); NVIDIA GPUs keep them.
- **Most library calls run on the CPU.** cuBLAS (through Apple's Accelerate), cuFFT, cuRAND, and the much-used parts of Thrust and CUB are included. They share memory with the GPU, so nothing is copied. Sorts of 20,000 numbers or more, and sums and running sums of 500,000 or more, go to the GPU: 16 million integers sort in 8 ms on an M4 Pro, against 760 ms on one CPU core. A huge matrix product or Fourier transform will be slower than on a GPU. cuRAND gives different numbers than NVIDIA's. [The guide](docs/porting-guide.md#libraries) covers the rest.

## Is this the right tool?

| You want to | Use |
|---|---|
| Move a code base to Metal and maintain it there | this |
| Run existing CUDA programs on a Mac without porting them | [CuMetal](https://github.com/Lulzx/cuda-metal), a full CUDA compiler for Apple GPUs. It covers more of CUDA than this does |
| Get Metal kernels plus Swift launch code from small files | [CUDAM](https://github.com/MEHDI342/CUDAM) |
| Run Numba `@cuda.jit` functions | [MetaXuda](https://github.com/Perinban/MetaXuda) |
| Run PyTorch or other machine learning models | PyTorch's MPS backend, or [MLX](https://github.com/ml-explore/mlx) |

Reading those projects shaped this one: CuMetal's rule of refusing what it cannot prove, CUDAM's readable output, and the numbered messages of Intel's [SYCLomatic](https://github.com/oneapi-src/SYCLomatic).

## Documentation

- [Porting guide](docs/porting-guide.md): how CUDA ideas map to Metal, what behaves differently, libraries, performance, calling the kernels from Swift
- [What is covered](docs/api-coverage.md) and [every message](docs/messages.md)
- [How it works](docs/how-it-works.md)
- [skills/cuda-to-metal](skills/cuda-to-metal/SKILL.md): instructions for AI coding agents that finish the parts a translator cannot

## Contributing

The most useful thing is a small `.cu` file that translates wrongly. Run the tests with `python3 -m unittest discover tests`. See [CONTRIBUTING.md](CONTRIBUTING.md).

## Licence

MIT, including the runtime files that end up in your project. Not affiliated with NVIDIA or Apple. CUDA is a trademark of NVIDIA Corporation; Metal is a trademark of Apple Inc.
