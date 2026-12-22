"""Every message the translator can give, with what it means and what to do about it."""

NOTE, WARN, STOP = "note", "warning", "by hand"

CODES = {
    # things that were translated, with something to know
    "C2M001": (NOTE, "double constants in float code",
               "The code multiplies floats by constants like 0.5 or 0.1 that C++ treats as double. CUDA computes those steps in double and rounds back; Metal computes them in float. Results can differ in the last digit.",
               "Usually nothing. To get the same result on both, write the constants with an f suffix in the CUDA source."),
    "C2M002": (WARN, "double is emulated",
               "Apple GPUs have no double hardware. The kernel uses cuda2metal_double.h, which does IEEE double arithmetic with integers: the same results, many times slower than float.",
               "Switch to float where the precision is not needed, or use double-single arithmetic for hot loops."),
    "C2M003": (NOTE, "helper compiled for several memory spaces",
               "A function is called with pointers to different kinds of memory (device, threadgroup, thread). Metal puts the memory space in the pointer type, so the file has one overload per space.",
               "Nothing. If one overload is only there for a tiny call, inlining that call by hand lets you delete it."),
    "C2M004": (NOTE, "file-scope variable passed as an argument",
               "Metal has no writable file-scope variables. Each __constant__ or __device__ variable a kernel uses is bound as an extra buffer after the kernel's own arguments and handed down to the functions that use it.",
               "Nothing. The host stub binds it with c2m::symbol."),
    "C2M005": (NOTE, "function renamed",
               "A function has the same name as one in Metal's standard library, which would make calls ambiguous, so it got a trailing underscore.",
               "Nothing, or replace it with Metal's own version if they do the same thing."),
    "C2M006": (WARN, "warp-level code assumes 32 lanes",
               "Warp functions are mapped to SIMD-group functions. Apple GPUs run compute kernels 32 wide today, the same as CUDA's warps, but Metal does not promise it.",
               "Check threadExecutionWidth == 32 on the pipeline if you ship this."),
    "C2M007": (WARN, "pointers into registered memory",
               "The program uses cudaHostRegister, and a kernel reads structs that hold pointers. Registered memory keeps its CPU address, which the GPU cannot follow: such pointers are converted when they are kernel arguments, but not when they sit inside other memory. Memory from cudaMalloc, cudaMallocManaged and cudaMallocHost has one address for both and needs nothing.",
               "Allocate what the pointers lead to with cudaMallocManaged or cudaMallocHost instead of registering it."),
    "C2M008": (NOTE, "clock reads return 0", "Metal has no cycle counter in shaders.", "Time launches with cudaEvent, which uses the GPU timestamps of the command buffer."),
    "C2M009": (NOTE, "vector operators removed", "Operators such as float3 + float3 that work element by element are built into Metal, so the project's own versions were dropped.", "Nothing."),
    "C2M010": (WARN, "integer times a double constant",
               "An int is combined with a constant like 0.5, which C++ computes in double. Metal computes it in float, which holds whole numbers exactly only up to 16,777,216.",
               "Fine for small numbers. Otherwise translate with --strict-double, or rewrite the expression with integers."),
    "C2M011": (WARN, "return before a barrier",
               "The kernel can return while other threads of the block still have a barrier ahead of them. CUDA lets the others carry on. Metal expects every thread to reach every barrier, and the GPU may wait for ever, which can freeze the Mac.",
               "Instead of returning, keep the thread going and skip its work: wrap the work in if (...). `cuda2metal check` runs the kernel on the CPU first and does not give it to the GPU if this happens."),
    "C2M013": (WARN, "function used as a value",
               "The function is stored in a variable, handed to another function or given to a template. Metal's compiler accepts that and it gives the right results on the Macs it was tried on, but Apple's documentation describes only visible function tables for choosing a function at run time.",
               "Run `cuda2metal check`. If a kernel comes out different, use a switch, or a struct with operator() as a template parameter."),
    # things that need a person
    "C2M012": (NOTE, "struct printed for several memory spaces",
               "Values of this struct point to different kinds of memory (device, threadgroup, thread) in different places. Metal puts the memory space in the pointer's type, so the file has one struct per combination, for example Span and Span_threadgroup.",
               "Nothing. The one with the original name points to device memory and is what the host fills in."),
    "C2M101": (STOP, "goto", "Metal has no goto.", "Restructure with a flag, a loop and break, or a helper function with early returns."),
    "C2M102": (STOP, "virtual functions, or a base class that cannot be copied in", "Metal has no derived classes. Members of simple base classes are copied into the class. That does not work for virtual functions, template bases, or bases whose constructors are used.", "Make the base a member, and replace virtual calls with a switch on a type tag or with templates."),
    "C2M103": (STOP, "pointer used for two memory spaces", "One variable is given pointers to different kinds of memory, for example threadgroup in one branch and device in another. A Metal pointer has exactly one.", "Split the variable, or move the code after the branch into a function and call it from each side."),
    "C2M104": (STOP, "result of a 64-bit atomic", "Metal's 64-bit atomics are limited to min and max. Adding works (as two 32-bit adds) when the old value is not used.", "Drop the use of the returned value, or split the counter into per-block 32-bit counters."),
    "C2M105": (STOP, "memory allocation inside a kernel", "Metal cannot allocate memory in a shader.", "Allocate a pool on the host and hand out offsets with atomicAdd."),
    "C2M106": (STOP, "inline assembly", "PTX assembly has no Metal equivalent.", "Write the operation in C++; most bit tricks have a function in cuda2metal_device.h."),
    "C2M107": (STOP, "recursive kernel launch or cooperative groups", "Metal kernels cannot launch kernels, and there is no barrier across the whole grid. Blocks and tiles of cooperative groups work.", "Split the kernel at each grid.sync() and launch the pieces from the host."),
    "C2M108": (STOP, "library call in device code", "The function comes from a library that has no Metal version here.", "For std:: try cuda::std::, which brings array, pair, optional, span, complex, bit functions and more into kernels. For other libraries see the table in docs/porting-guide.md."),
    "C2M109": (STOP, "static variable inside a function", "Metal has no function-scope static variables.", "Make it const, or pass it as a __device__ variable."),
    "C2M111": (STOP, "code hidden in a macro", "A pointer type or call that needs a change comes out of a macro, so it cannot be edited in place.", "Replace the macro with an inline function and translate again."),
    "C2M112": (STOP, "unsupported device function", "There is no Metal implementation of this CUDA function in cuda2metal_device.h.", "See docs/api-coverage.md for what exists; add the missing function to your copy of the header."),
    "C2M113": (STOP, "vector component bound to a reference", "Metal cannot make a reference to one component of a vector.", "Copy it to a variable, call the function, and copy it back."),
    "C2M115": (STOP, "lambda that a kernel cannot take",
               "A lambda handed to a kernel becomes a struct in the Metal file, with the variables it captured copied into it. That is not possible if it captures by reference or captures `this`, or if its type is hidden inside another one.",
               "Capture the values it needs by copy (for members: first copy them into local variables), or turn it into a named functor struct with an operator()."),
    "C2M116": (STOP, "64-bit atomic operation", "Metal has no 64-bit compare-and-swap, exchange or bitwise atomics.", "Use 32-bit values, or pack the update so that a 64-bit min/max does the job."),
    "C2M117": (STOP, "atomic on double", "There are no atomic operations on emulated double.", "Accumulate per block and combine at the end, or use float."),
    "C2M118": (STOP, "recursion", "Metal does not support recursive functions. Its compiler accepts them and the GPU then returns wrong results, so the generated file contains an #error.", "Rewrite it as a loop with an explicit stack array."),
    "C2M119": (STOP, "function pointers", "A function that takes pointers, or that uses threadIdx, shared memory, __constant__ data or the like, gets extra parameters or memory spaces in Metal, so a pointer to it no longer fits.", "Use a switch, or a struct with operator() as a template parameter."),
    # problems on the host side
    "C2M201": (STOP, "host library", "The program calls a GPU library that does not exist on macOS.", "See the library table in docs/porting-guide.md for the closest Apple framework."),
    "C2M202": (STOP, "CUDA API not implemented", "c2m_runtime.mm does not have this function.", "Add it, or restructure the call. docs/api-coverage.md lists what exists."),
    "C2M203": (STOP, "source did not parse", "clang found errors, so the translation may be incomplete.", "Fix the include paths (-I) and macros (-D) first."),
    "C2M204": (STOP, "the translation does not compile",
               "A compiler refused what was written, Metal's for a .metal file or clang for the host side: the source uses something that cuda2metal does not know. The line named here is the one in the CUDA source; the place in the generated file is in brackets.",
               "Correct it in the generated file, or write that line of the CUDA source in a simpler way and translate again. Please report it with the line: https://github.com/ZephyrSai/cuda2metal/issues"),
}


class Diagnostics:
    def __init__(self):
        self.items = []
        self._seen = set()

    def add(self, code, where, detail, kernel=None):
        """where: (path, line)"""
        key = (code, where, detail)
        if key in self._seen:
            return
        self._seen.add(key)
        self.items.append((code, where, detail, kernel))

    def level(self, code):
        return CODES[code][0]

    @property
    def blocking(self):
        return [i for i in self.items if CODES[i[0]][0] == STOP]
