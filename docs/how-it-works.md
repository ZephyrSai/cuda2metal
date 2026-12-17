# How it works

About 3,600 lines of Python with no dependencies, plus a runtime in Objective-C++ and two Metal headers.

```
foo.cu ──> clang.py ──> analyze.py ──> metal.py ──> metal/foo.metal
             │                    └──> host.py  ──> foo.cpp
             └ Xcode's own libclang reads CUDA; parse/ declares what the CUDA toolkit would
```

**Reading.** Apple's `libclang.dylib` understands CUDA syntax, including `<<<...>>>`. `clang.py` binds the sixty or so functions needed with `ctypes`. `parse/c2m_device_api.h` and `runtime/cuda_runtime.h` stand in for NVIDIA's headers.

**Memory spaces.** `analyze.py` starts at each kernel, whose pointer arguments are in `device` memory, and evaluates every expression to two things: where the value is stored, and what its pointers point to. Assignments, initialisers, returns and calls pass that along until nothing changes. A function called with a new combination of spaces is analysed again for that combination. Templates are analysed per instantiation and printed once. A pointer that would need two spaces at once is reported (C2M103), not guessed.

**Printing.** The output is the original text with small edits, not a re-rendered syntax tree. That is why comments and layout survive. Edits come from the analysis (spaces, hidden arguments, renamed functions) and from a word list (`float3` to `packed_float3`, `long long` to `long`). Only what the kernels reach is printed. `#if` blocks are resolved, because the analysis only saw one side.

**Macros** stay macros, unless one hides something that has to change, such as a pointer cast. Then that macro is written out in the functions that use it and the file is analysed again.

**Host code.** Kernels become ordinary functions that bind arguments and launch. Device-only functions are removed. Everything else is untouched.

**The runtime.** `cudaMalloc` returns the GPU address of an `MTLBuffer`, so pointers can be stored in structs and in GPU memory, as in CUDA. Pointer arguments are looked up and bound as buffers. A residency set keeps everything reachable. Each stream is a command queue with a shared event that counts finished work; the default stream waits for the others and they for it. Launches start at once if the GPU is idle and are batched otherwise.

**Guards.** Every struct shared by host and GPU gets a `static_assert` on its size in the Metal file. Where Apple's compiler accepts code that the GPU runs wrongly (recursion), the file contains an `#error`.

**Why not Metal 4.1?** It adds pointers without a memory space, which would make most of this unnecessary. Libraries built for it do not load on macOS 26 or earlier, so the output targets Metal 3.2 (macOS 15).
