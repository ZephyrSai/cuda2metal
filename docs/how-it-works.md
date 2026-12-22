# How it works

About 5,300 lines of Python with no dependencies, plus a runtime in Objective-C++ and headers that define CUDA's functions in Metal.

```
foo.cu ──> clang.py ──> analyze.py ──> metal.py ──> metal/foo.metal
             │                    └──> host.py  ──> foo.cpp
             │                                  └─> check/foo.cpp   the kernels as CPU code, for make check
             └ Xcode's own libclang reads CUDA; parse/ declares what the CUDA toolkit would
```

**Reading.** Apple's `libclang.dylib` understands CUDA syntax, including `<<<...>>>`. `clang.py` binds the sixty or so functions needed with `ctypes`. `parse/c2m_device_api.h` and `runtime/cuda_runtime.h` stand in for NVIDIA's headers.

**Memory spaces.** `analyze.py` starts at each kernel, whose pointer arguments are in `device` memory, and evaluates every expression to two things: where the value is stored, and what its pointers point to. Assignments, initialisers, returns and calls pass that along until nothing changes. A function called with a new combination of spaces is analysed again for that combination. Templates are analysed per instantiation and printed once. A pointer that would need two spaces at once is reported (C2M103), not guessed.

**Structs with pointers** work the same way. A `Span` over GPU memory and a `Span` over shared memory are different types in Metal, so `shapes.py` finds out where the pointers of each value lead and the file gets one struct per combination: `Span`, which is what the host fills in, and for example `Span_threadgroup`. Methods, nested structs and templates follow.

**Lambdas and functions as values.** A lambda that the host hands to a kernel becomes a struct in the Metal file, with the captured variables copied into it. A kernel that is used as a value on the host (`auto k = &blur; k<<<grid, block>>>(...)`) is a real function pointer there. Functions kept in variables or tables inside kernels are translated as they are, with a warning (C2M013).

**Printing.** The output is the original text with small edits, not a re-rendered syntax tree. That is why comments and layout survive. Edits come from the analysis (spaces, hidden arguments, renamed functions) and from a word list (`float3` to `packed_float3`, `long long` to `long`). Headers of the kit that hold device code, such as `cuda/atomic`, are translated along with the program. Only what the kernels reach is printed. `#if` blocks are resolved, because the analysis only saw one side.

**Macros** stay macros, unless one hides something that has to change, such as a pointer cast. Then that macro is written out in the functions that use it and the file is analysed again.

**Host code.** Kernels become ordinary functions that bind arguments and launch. Device-only functions are removed. Everything else is untouched.

**The runtime.** `cudaMalloc` takes fresh pages, wraps them in an `MTLBuffer` without copying, asks for the buffer's GPU address, and maps the same pages into the process a second time at exactly that address (`mach_vm_remap`). From then on one pointer is valid on both sides, also inside structs and linked lists. Pointer arguments are looked up and bound as buffers. A residency set keeps everything reachable. Each stream is a command queue with a shared event that counts finished work; the default stream waits for the others and they for it. Launches start at once if the GPU is idle and are batched otherwise. Metal orders kernels by the buffers they are given and cannot see memory that is reached through a pointer inside a struct, so a fence makes each kernel of a stream wait for the one before it.

**Sorting and sums.** `c2m_parallel.metal` has a radix sort, reductions and scans, and is added to programs that use Thrust or CUB. Large sorts and sums of plain numbers go there; everything else, and anything small, runs on the CPU. The fastest algorithms published for this let one threadgroup wait for another. Metal does not promise that the other one is running, so these take one more pass over the data instead: no loop here depends on another thread.

**Checking.** `check/c2m_cpu.h` defines CUDA's device functions for the CPU, and the kernel's original source is compiled against it. Each thread of a block is a fiber, with a small stack and a hand-written context switch, so a barrier is a switch to the next thread. Lanes of a warp meet at each shuffle or vote; if they arrive at different ones, those furthest back in the source go first, which is how a GPU brings them together again after a branch. Around each launch the checker saves all GPU memory, runs the CPU version, keeps its result, restores the memory, runs the GPU and compares.

**Errors from the compilers.** The generated files are compiled as part of `port`, and an error in one of them is traced back: the line is matched to the line of the CUDA source with the same words (C2M204). An error inside a library's header is reported at the line of the program that called it.

**Safe mode.** With `--guard` every loop starts with `if (c2m_guard.stop()) break;`, which counts the thread's steps. Loops with a barrier inside count rounds instead, because every thread goes round those equally often: they all leave together, and nobody waits for a thread that has gone.

**Other guards.** Every struct shared by host and GPU gets a `static_assert` on its size in the Metal file. Where Apple's compiler accepts code that the GPU runs wrongly (recursion), the file contains an `#error`.

**Why not Metal 4.1?** It adds pointers without a memory space, which would make most of this unnecessary. Libraries built for it do not load on macOS 26 or earlier, so the output targets Metal 3.2 (macOS 15).
