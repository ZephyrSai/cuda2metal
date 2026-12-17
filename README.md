# cuda2metal

Port CUDA projects to Metal. You give it `.cu` files; it gives you Metal shaders you can read and maintain, host code that builds on a Mac, and a list of what is left for you to do.

![A path tracer written in CUDA, running on an Apple GPU](docs/raytracer.jpg)

*[examples/raytracer.cu](examples/raytracer.cu) is ordinary CUDA. This is its output on an M4 Pro after translation, with no edits: 1280×640, 400 samples per pixel, 0.6 seconds.*

- **Nothing to install** beyond Apple's command line tools: no CUDA toolkit, no NVIDIA GPU, no Python packages.
- **The output is yours.** It does not depend on this tool. Comments, names and formatting survive.
- **It says what it could not do.** Code with no faithful Metal equivalent gets a message with the line, the reason and a fix, instead of a guess.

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

To get a `cuda2metal` command instead, run `pip install .` in the folder.

| Command | What it does |
|---|---|
| `port <files or folder> -o <folder>` | translate; `--build` also builds |
| `run <files> --args ...` | translate, build and run once, for a quick look |
| `scan <files or folder>` | report what a port would involve, without writing anything |
| `explain C2M103` | explain a message |
| `doctor` | check this machine |

`-I`, `-D` and `--std` work as they do for a compiler.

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

The hard part is `threadgroup` in `total`. CUDA pointers do not say what memory they point to; Metal's must. cuda2metal follows every pointer from the kernels through variables, structs, calls and returns, and writes the answer into the types. If `total` were also called on GPU memory, you would get a second overload.

The folder contains:

```
PORTING.md      what was translated, which buffer is which argument, and what needs you
Makefile        builds it
metal/*.metal   the kernels
*.cpp, *.h      your host code; cudaMalloc, cudaMemcpy, streams and events still work
c2m/            the CUDA runtime API on Metal and CUDA's device functions, to keep, trim or replace
```

## How well it works

**Correctness.** 53 tests. Eleven programs run on the GPU and compare every result with the CPU: 34 math functions, every atomic, warp shuffles and votes, textures, streams, half precision, C++ features, and whole algorithms (sorting, prefix sums, matrix products, n-body). Emulated `double` matches the CPU **bit for bit** on 3.1 million cases for each of 12 operations.

**Coverage.** I ran it over [HeCBench](https://github.com/zjin-lcf/HeCBench), 578 CUDA programs written by other people, with no changes to any of them:

| | Programs |
|---|---|
| Need a GPU library with no Mac version here (cuBLAS, Thrust, ...) | 108 |
| Need a file or package that was not on my machine (MPI, Boost, ...) | 61 |
| **The other 409:** translated and built | **319** (1,089 kernels) |
| ... stopped with a message saying what needs a person | 33 |
| ... failed because of a gap in cuda2metal | 57 |

Building is not the same as giving right answers, and I have **not** run those 319 programs. [docs/hecbench.md](docs/hecbench.md) has the details and how to repeat it.

**Tested on** an M4 Pro with macOS 26.7 and Xcode 27. Other Macs should work but have not been tried.

## What to expect

- **`double` works but is slow.** Apple GPUs have none, so it is done with integers: about 60 times the cost of `float` for adding and multiplying, 11 for dividing.
- **32 KB of shared memory per block**, 31 kernel arguments, and no recursion, function pointers, goto, inheritance or cooperative groups. The messages tell you when you hit one of these.
- **Very small floats become zero.** Apple GPUs flush subnormal numbers (below about 10⁻³⁸); NVIDIA GPUs keep them.
- **CUDA libraries are not translated.** [The guide](docs/porting-guide.md#libraries) lists the Apple framework closest to each.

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
