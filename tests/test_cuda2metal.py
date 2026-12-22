"""python3 -m unittest discover tests

The programs in tests/programs are translated, built, and run on this machine's GPU; each compares the GPU with the CPU.
On a Mac without an Apple GPU (most CI machines) they are only built; elsewhere only the translation is checked."""
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from cuda2metal.diagnostics import CODES, STOP  # noqa: E402
from cuda2metal.metal import variant_name  # noqa: E402
from cuda2metal.project import Project  # noqa: E402

MAC = sys.platform == "darwin"
HEAD = "#include <cuda_runtime.h>\n"


def write(path, text):
    with open(path, "w") as f:
        f.write(text)


def have_gpu():
    if not MAC:
        return False
    src = "#import <Metal/Metal.h>\nint main(){ id<MTLDevice> d = MTLCreateSystemDefaultDevice(); return d && [d supportsFamily:MTLGPUFamilyApple7] ? 0 : 1; }"
    with tempfile.TemporaryDirectory() as t:
        write(t + "/p.mm", src)
        return subprocess.call(["clang++", "-fobjc-arc", t + "/p.mm", "-framework", "Metal", "-framework", "Foundation", "-o", t + "/p"], stderr=subprocess.DEVNULL) == 0 and subprocess.call([t + "/p"]) == 0


GPU = have_gpu()
METAL = MAC and subprocess.run(["xcrun", "metal", "--version"], capture_output=True).returncode == 0


def translate(code, args=()):
    with tempfile.TemporaryDirectory() as t:
        p = os.path.join(t, "t.cu")
        write(p, HEAD + code)
        pr = Project([p], t, list(args), "t").translate()
        return pr, pr.metal.get("t", ""), pr.host.get("t.cpp", b"").decode()


class Programs(unittest.TestCase):
    """one test for each file in tests/programs"""


def program_test(name):
    def test(self):
        src = os.path.join(HERE, "programs", name)
        if not GPU:
            p = Project([src], os.path.dirname(src)).translate()
            self.assertEqual([d for d in p.diags.items if CODES[d[0]][0] == STOP], [])
            if MAC:                                     # a virtual Mac: it can build, but has no Apple GPU to run on
                with tempfile.TemporaryDirectory() as out:
                    p.write(out)
                    r = subprocess.run(["make", "-C", out], capture_output=True, text=True)
                    self.assertEqual(r.returncode, 0, r.stdout[-2000:] + r.stderr[-3000:])
            return
        with open(src) as f:
            options = re.match(r"// options: (.*)", f.readline())
        # `run` stops endless loops by itself; the time limit is a second line of defence
        r = subprocess.run([sys.executable, "-m", "cuda2metal", "run", src] + (options.group(1).split() if options else []), capture_output=True, text=True, cwd=os.path.dirname(HERE), timeout=120)
        self.assertEqual((r.stdout.strip().splitlines() or [""])[-1], "PASS", r.stdout[-3000:] + r.stderr[-3000:])
        self.assertEqual(r.returncode, 0)
    return test


for f in sorted(os.listdir(os.path.join(HERE, "programs"))):
    if f.endswith(".cu"):
        setattr(Programs, "test_" + f[:-3], program_test(f))


class MultiFile(unittest.TestCase):
    def setUp(self):
        self.out = tempfile.mkdtemp()
        root = os.path.join(HERE, "project")
        files = [os.path.join(root, "src", f) for f in ("blur.cu", "edges.cu", "main.cpp")]
        self.p = Project(files, root, ["-I" + os.path.join(root, "include")], "demo").translate()
        self.p.write(self.out)

    def tearDown(self):
        shutil.rmtree(self.out)

    def test_layout(self):
        for f in ("src/blur.cpp", "src/edges.cpp", "src/main.cpp", "src/common_kernels.cu", "include/image.cuh", "metal/src_blur.metal", "metal/src_edges.metal", "c2m/c2m_runtime.mm", "Makefile", "PORTING.md"):
            self.assertTrue(os.path.exists(os.path.join(self.out, f)), f)
        self.assertEqual(self.p.diags.blocking, [])

    @unittest.skipUnless(GPU, "needs an Apple GPU")
    def test_runs(self):
        r = subprocess.run(["make", "-C", self.out], capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        r = subprocess.run([self.out + "/demo"], capture_output=True, text=True)
        self.assertIn("PASS", r.stdout, r.stdout + r.stderr)

    @unittest.skipUnless(GPU, "needs an Apple GPU")
    def test_runs_without_metal_compiler(self):
        """a Mac with only the command line tools: shaders are compiled when the program starts"""
        r = subprocess.run(["make", "-C", self.out, "HAVE_METAL="], capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertFalse([f for f in os.listdir(self.out) if f.endswith(".metallib")])
        r = subprocess.run([self.out + "/demo"], capture_output=True, text=True, cwd="/")
        self.assertIn("PASS", r.stdout, r.stdout + r.stderr)


class SamplePrograms(unittest.TestCase):
    def test_nothing_is_left_for_a_person(self):
        for f in sorted(os.listdir(os.path.join(HERE, "programs"))):
            if f.endswith(".cu"):
                src = os.path.join(HERE, "programs", f)
                p = Project([src], os.path.dirname(src), []).translate()
                self.assertEqual(p.diags.blocking, [], f)


class SafeMode(unittest.TestCase):
    """an endless loop on the GPU can freeze the whole Mac, so what protects against it is tested without the GPU too"""

    def test_every_loop_is_counted(self):
        loops = 0
        for f in sorted(os.listdir(os.path.join(HERE, "programs"))):
            if not f.endswith(".cu"):
                continue
            src = os.path.join(HERE, "programs", f)
            with_guard = Project([src], os.path.dirname(src), ["--guard"]).translate()
            for text in with_guard.metal.values():
                text = re.sub(r"//[^\n]*|/\*.*?\*/", "", text, flags=re.S)
                text = re.sub(r"#define.*", "", text)
                n = len(re.findall(r"\bfor \(|\bfor\(|\bdo \{|\bwhile \(", text)) - len(re.findall(r"\} while \(", text))
                checks = len(re.findall(r"c2m_guard\.(?:stop|round)\(\)\) break", text))
                self.assertGreaterEqual(checks, n, f)
                loops += n
        self.assertGreater(loops, 30)

    def test_barrier_loops_stop_together(self):
        _, m, _ = translate("__global__ void k(int* a, int n) { for (int i = 0; i < n; ++i) { a[threadIdx.x]++; __syncthreads(); } while (a[0] < 0) ++a[1]; }", ["--guard"])
        self.assertIn("for (int i = 0; i < n; ++i) { if (c2m_guard.round()) break;", m)
        self.assertIn("while (a[0] < 0) { if (c2m_guard.stop()) break; ++a[1]; }", m)

    def test_off_by_default_in_ports(self):
        _, m, _ = translate("__global__ void k(int* a) { for (int i = 0; i < 4; ++i) a[i] = 1; }")
        self.assertNotIn("c2m_guard", m)


REGISTERED = """#include <cstdlib>
__global__ void add(int* a) { a[threadIdx.x] += 1; }
int main() {
    int* h = nullptr; posix_memalign((void**)&h, 16384, 16384);
    for (int i = 0; i < 64; ++i) h[i] = i;
    cudaHostRegister(h, 16384, cudaHostRegisterMapped);
    int* d = nullptr;
    cudaHostGetDevicePointer((void**)&d, h, 0);
    add<<<1, 64>>>(d);
    cudaDeviceSynchronize();
    return h[5] == 6 ? 0 : 9;
}
"""


def check(src, *options, env=None):
    r = subprocess.run([sys.executable, "-m", "cuda2metal", "check", src] + list(options), capture_output=True, text=True, cwd=os.path.dirname(HERE), timeout=300, env=dict(os.environ, **(env or {})))
    return r.returncode, r.stdout, r.stderr


@unittest.skipUnless(MAC, "needs a Mac")
class Checker(unittest.TestCase):
    """the kernels' original source on the CPU, and the comparison with the GPU"""

    def cpu(self, name):
        code, out, err = check(os.path.join(HERE, "programs", name + ".cu"), "--cpu-only")
        self.assertIn("PASS", out, out[-1500:] + err[-3000:])
        self.assertIn("nothing was sent to the GPU", err)

    def test_warp_operations_on_the_cpu(self):
        self.cpu("warp")

    def test_groups_votes_and_many_arguments_on_the_cpu(self):
        self.cpu("extended")

    def test_algorithms_on_the_cpu(self):
        self.cpu("algorithms")

    def test_the_branch_of_the_gpu_on_the_cpu(self):
        self.cpu("two_halves")

    def test_functions_and_kernels_as_values_on_the_cpu(self):
        self.cpu("function_values")
        self.cpu("kernel_pointers")

    def test_libraries_on_the_cpu(self):
        self.cpu("libraries")

    def test_registered_memory_on_the_cpu(self):
        with tempfile.TemporaryDirectory() as t:
            write(t + "/t.cu", HEAD + REGISTERED)
            code, _, err = check(t + "/t.cu", "--cpu-only")
        self.assertEqual(code, 0, err)
        self.assertRegex(err, r"add +1 launches, +0 checked: ran on the CPU")

    def test_memory_the_cpu_cannot_see(self):
        """on some machines (virtual ones, say) the pages cannot be mapped at their GPU address"""
        with tempfile.TemporaryDirectory() as t:
            write(t + "/t.cu", HEAD + REGISTERED.replace("int* d = nullptr;", "int *d = nullptr, *e = nullptr; cudaMalloc(&e, 256); cudaFree(e); cudaMalloc(&e, 256); cudaMemset(e, 0, 256); add<<<1, 64>>>(e);"))
            Project([t + "/t.cu"], t, ["--guard"], "app").translate().write(t + "/out")
            f = t + "/out/c2m/c2m_runtime.mm"
            text = open(f).read()
            self.assertEqual(text.count("return mach_vm_remap("), 1)
            write(f, text.replace("return mach_vm_remap(", "return false && mach_vm_remap("))
            r = subprocess.run(["make", "-C", t + "/out", "app_check"], capture_output=True, text=True, timeout=120)
            self.assertEqual(r.returncode, 0, r.stderr)
            r = subprocess.run([t + "/out/app_check"], capture_output=True, text=True, timeout=60, env=dict(os.environ, C2M_CPU_ONLY="1"))
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertRegex(r.stderr, r"add +2 launches, +0 checked: ran on the CPU")
            r = subprocess.run([t + "/out/app_check"], capture_output=True, text=True, timeout=60)
            self.assertEqual(r.returncode, 9, r.stderr)
            self.assertIn("not given to the GPU: the CPU cannot see", r.stderr)

    def test_return_before_a_barrier_never_reaches_the_gpu(self):
        with tempfile.TemporaryDirectory() as t:
            write(t + "/t.cu", HEAD + "__global__ void early(int* a, int n) { if ((int)threadIdx.x >= n) return; a[threadIdx.x] = 1; __syncthreads(); }\nint main() { int* a; cudaMalloc(&a, 256); early<<<1, 64>>>(a, 40); return cudaGetLastError() == cudaErrorLaunchFailure ? 0 : 9; }\n")
            code, _, err = check(t + "/t.cu", *([] if GPU else ["--cpu-only"]))
        self.assertEqual(code, 0, err)
        self.assertIn("not given to the GPU: some threads of a block had returned", err)

    @unittest.skipUnless(GPU, "needs an Apple GPU")
    def test_agreement(self):
        code, out, err = check(os.path.join(HERE, "programs", "algorithms.cu"))
        self.assertEqual(code, 0, err)
        self.assertNotIn("DIFFERENT", err)
        self.assertRegex(err, r"matmul +1 launches, +1 checked: (identical|agree)")

    @unittest.skipUnless(GPU, "needs an Apple GPU")
    def test_a_mistake_in_the_metal_file_is_found(self):
        with tempfile.TemporaryDirectory() as t:
            write(t + "/t.cu", HEAD + "struct P { float x; int id; };\n__global__ void k(P* p) { p[threadIdx.x].x *= 2; p[threadIdx.x].id++; }\nint main() { P* p; cudaMalloc(&p, 64 * sizeof(P)); for (int i = 0; i < 64; ++i) p[i] = {i + 1.0f, i}; k<<<1, 64>>>(p); cudaDeviceSynchronize(); }\n")
            pr = Project([t + "/t.cu"], t, ["--guard"], "app").translate()
            pr.write(t + "/out")
            for edit, want in ((("x *= 2", "x *= 2"), "identical"), (("x *= 2", "x *= 3"), r"p\[0\] \(byte 0\): 2 on the CPU, 3 on the GPU"), (("id++", "id += 2"), r"p\[0\] \(byte 4\): 1 on the CPU, 2 on the GPU")):
                write(t + "/out/metal/t.metal", pr.metal["t"].replace(*edit))
                if os.path.exists(t + "/out/t.metallib"):
                    os.remove(t + "/out/t.metallib")        # make only sees whole seconds
                r = subprocess.run(["make", "-C", t + "/out", "check"], capture_output=True, text=True, timeout=120)
                self.assertRegex(r.stderr, want)


class Output(unittest.TestCase):
    """the text itself: it is meant to be read"""

    def test_spaces_and_comments(self):
        _, m, h = translate("// adds up\n__device__ float sum(const float* p, int n) { float s = 0; /* here */ for (int i = 0; i < n; ++i) s += p[i]; return s; }\n"
                            "__global__ void k(const float* a, float* o, int n) { float l[2] = {1, 2}; o[0] = sum(a, n) + sum(l, 2); }\nvoid go(float* a) { k<<<1, 8>>>(a, a, 3); }\n")
        self.assertIn("// adds up\nfloat sum(", m)
        self.assertIn("float sum(device const float* p, int n)", m)
        self.assertIn("float sum(thread const float* p, int n)", m)
        self.assertIn("/* here */", m)
        self.assertIn("device const float* a [[buffer(0)]]", m)
        self.assertIn("constant int& n [[buffer(2)]]", m)
        self.assertIn("k(c2m::launch(1, 8), a, a, 3);", h)
        self.assertNotIn("sum", h)

    def test_untaken_branches_are_dropped(self):
        _, m, _ = translate("#ifdef NOPE\n__global__ void k(int* a) { broken }\n#else\n__global__ void k(int* a) {\n#if 0\n  bad();\n#endif\n  a[0] = 1;\n}\n#endif\n")
        self.assertNotIn("broken", m)
        self.assertNotIn("bad()", m)
        self.assertNotIn("#if", m)

    def test_double_constants(self):
        code = "__global__ void k(float* a, int* n) { a[0] = a[1] * 0.1; n[0] = (int)(n[1] * 0.5); }"
        p, m, _ = translate(code)
        self.assertIn("a[1] * 0.1", m)
        self.assertIn("C2M010", {d[0] for d in p.diags.items})
        _, m, _ = translate(code, ["--strict-double"])
        self.assertIn("a[1] * F64(0.1, 0x3fb999999999999aul)", m)

    def test_one_kind_of_memory_keeps_the_struct_as_it_was(self):
        p, m, _ = translate("struct Span { float* p; int n; };\n__device__ float first(Span s) { return s.p[0]; }\n__global__ void k(float* a) { __shared__ float t[4]; Span s{t, 4}; a[0] = first(s); }")
        self.assertIn("struct Span { threadgroup float* p; int n; };", m)
        self.assertIn("float first(Span s) { return s.p[0]; }", m)
        self.assertEqual([d[0] for d in p.diags.items], [])

    def test_two_kinds_of_memory_make_two_structs(self):
        p, m, h = translate("// a run of numbers\nstruct Span { float* p; int n; };\n__device__ float first(Span s) { return s.p[0]; }\n__global__ void k(float* a, Span g) { __shared__ float t[4]; Span s{t, 4}, d{a, 4}; a[0] = first(s) + first(d) + first(g); }")
        self.assertIn("struct Span { device float* p; int n; };", m)
        self.assertIn("struct Span_threadgroup { threadgroup float* p; int n; };", m)
        self.assertIn("float first(Span s)", m)
        self.assertIn("float first(Span_threadgroup s)", m)
        self.assertIn("Span_threadgroup s{t, 4}; Span d{a, 4};", m)
        self.assertIn("constant Span& g", m)
        self.assertEqual(p.diags.blocking, [])
        self.assertIn("C2M012", {d[0] for d in p.diags.items})
        self.assertNotIn("Span_threadgroup", h)

    def test_a_struct_that_changes_memory_is_reported(self):
        p, _, _ = translate("struct Span { float* p; int n; };\n__global__ void k(float* a) { __shared__ float t[4]; Span s{t, 4}; if (a[0]) s.p = a; a[1] = s.p[0]; }")
        self.assertIn("C2M103", {d[0] for d in p.diags.items})

    def test_template_struct_in_two_kinds_of_memory(self):
        p, m, h = translate("template <class T> struct View { T* p; int n; };\ntemplate <class T> __device__ T first(View<T> v) { return v.p[0]; }\n"
                            "__global__ void k(float* a, View<float> g) { __shared__ float t[4]; View<float> s{t, 4}; a[0] = first(s) + first(g); }\nvoid go(float* a) { View<float> v{a, 4}; k<<<1, 1>>>(a, v); }")
        self.assertIn("template <class T> struct View_threadgroup { threadgroup T* p; int n; };", m)
        self.assertIn("template <class T> T first(View_threadgroup<T> v)", m)
        self.assertIn("View_threadgroup<float> s{t, 4};", m)
        self.assertEqual(p.diags.blocking, [])
        self.assertIn("c2m::with_pointers(g, {0u})", h)         # the runtime has to know that there is a pointer inside

    def test_template_method_defined_outside(self):
        _, m, _ = translate("template <class T> struct Ring { T* p; __device__ Ring(T* q); __device__ T at(const int* i) const; };\ntemplate <class T> __device__ Ring<T>::Ring(T* q) : p(q) {}\n"
                            "template <class T> __device__ T Ring<T>::at(const int* i) const { return p[*i]; }\n__global__ void k(float* a) { int l = 1; Ring<float> r(a); a[0] = r.at(&l); }")
        self.assertIn("Ring<T>::Ring(device T* q) : p(q) {}", m)
        self.assertIn("T Ring<T>::at(thread const int* i) const", m)

    def test_lambda_becomes_a_named_struct(self):
        p, m, h = translate("template <class F> __global__ void k(int* a, F f) { a[0] = f(1); }\nvoid go(int* a, int by) { k<<<1, 1>>>(a, [=] __device__ (int x) { return x + by; }); }")
        self.assertIn("struct lambda_1 {\n    int by;\n    int operator()(int x) const { return x + by; }\n};", m)
        self.assertIn('[[host_name("k_lambda_1")]] kernel decltype(k<lambda_1>) k<lambda_1>;', m)
        self.assertLess(m.index("struct lambda_1"), m.index("k<lambda_1>"))
        self.assertIn("k(c2m::launch(1, 1), a, c2m::lambda<1>([=] __device__ (int x) { return x + by; }));", h)
        self.assertEqual(p.diags.items, [])

    def test_functor_that_uses_the_thread_index(self):
        p, m, h = translate("struct F { int k; __device__ int operator()(int x) const { return x * k + threadIdx.x; } };\n__global__ void k(int* a, F f) { a[0] = f(1) + F{2}(3); }")
        self.assertIn("a[0] = f(threadIdx, 1) + F{2}(threadIdx, 3);", m)
        self.assertEqual(p.diags.items, [])

    def test_functors_called_from_one_place_take_the_same_arguments(self):
        p, m, h = translate("struct A { __device__ int operator()(int x) const { return x; } };\nstruct B { __device__ int operator()(int x) const { return x + blockDim.x; } };\n"
                            "template <class F> __global__ void k(int* a, F f) { a[0] = f(1); }\nvoid go(int* a) { k<<<1, 1>>>(a, A()); k<<<1, 1>>>(a, B()); }")
        self.assertIn("a[0] = f(blockDim, 1);", m)
        self.assertIn("int operator()(uint3 blockDim, int x) const { return x; }", m)

    def test_lambda_that_only_the_gpu_can_run(self):
        """the host has no __device__ functions, but it still has to hand over what the lambda captured, in the same order"""
        p, m, h = translate("template <class F> __global__ void k(F f) { f(1); }\n__device__ float g(float x) { return x; }\nvoid go(float* a, int by) { k<<<1, 1>>>([=, n = by + 1] __device__ (int x) { a[x] = g(by) + n + threadIdx.x; }); }")
        self.assertIn("c2m::lambda<1, c2m::types<>, 8u>([n = by + 1, a, by] __device__ (int x) -> void { c2m::gpu_only(); })", h)
        self.assertIn("struct lambda_1 {\n    int n;\n    device float* a;\n    int by;\n", m)

    def test_kernel_names(self):
        self.assertEqual(variant_name("scale", ["unsigned long long", "-3", "View<float, 4>"]), "scale_unsigned_long_long__3_View_float_4")
        _, m, _ = translate("template <typename T> __global__ void k(T* a) { a[0] = 1; }\nvoid go() { k<int><<<1, 1>>>(nullptr); k<unsigned char><<<1, 1>>>(nullptr); }")
        self.assertIn('[[host_name("k_unsigned_char")]] kernel decltype(k<unsigned char>) k<unsigned char>;', m)


SAMPLES = {
    "C2M001": "__global__ void k(float* a) { a[0] = a[1] * 0.5; }",
    "C2M002": "__global__ void k(double* a) { a[0] *= 2; }",
    "C2M003": "__device__ int f(int* p) { return *p; } __global__ void k(int* a) { int l = 1; a[0] = f(a) + f(&l); }",
    "C2M004": "__constant__ int c; __global__ void k(int* a) { a[0] = c; }",
    "C2M005": "__device__ float mix(float a, float b, float t) { return a + (b - a) * t; } __global__ void k(float* a) { a[0] = mix(a[1], a[2], 0.5f); }",
    "C2M006": "__global__ void k(int* a) { a[0] = __shfl_down_sync(~0u, a[0], 1); }",
    "C2M007": "struct N { int v; N* next; }; __global__ void k(N* n) { n->v = n->next->v; } void f(N* p) { cudaHostRegister(p, sizeof(N), 0); }",
    "C2M008": "__global__ void k(int* a) { a[0] = (int)clock64(); }",
    "C2M009": "__device__ float2 operator+(float2 a, float2 b) { return make_float2(a.x + b.x, a.y + b.y); } __global__ void k(float2* a) { a[0] = a[1] + a[2]; }",
    "C2M010": "__global__ void k(int* a) { a[0] = a[1] * 0.5; }",
    "C2M012": "struct S { int* p; }; __device__ int f(S s) { return *s.p; } __global__ void k(int* a) { int l = 1; S s{a}, t{&l}; a[0] = f(s) + f(t); }",
    "C2M013": "__device__ int f(int x) { return x; } __device__ int g(int x) { return -x; } __global__ void k(int* a) { int (*p)(int) = a[0] ? f : g; a[1] = p(2); }",
    "C2M101": "__global__ void k(int* a) { if (a[0]) goto end; a[1] = 1; end: a[2] = 1; }",
    "C2M011": "__global__ void k(int* a, int n) { if ((int)threadIdx.x >= n) return; a[threadIdx.x] = 1; __syncthreads(); a[threadIdx.x] = 2; }",
    "C2M102": "struct A { __device__ virtual int f() { return 1; } }; __global__ void k(A* b, int* o) { o[0] = b->f(); }",
    "C2M103": "__global__ void k(int* a) { __shared__ int s[4]; int* p = a; if (a[0]) p = s; p[0] = 1; }",
    "C2M104": "__global__ void k(unsigned long long* a) { unsigned long long old = atomicAdd(a, 1ull); a[1] = old; }",
    "C2M105": "__global__ void k(int* a) { int* p = new int[4]; a[0] = p[0]; delete[] p; }",
    "C2M106": "__global__ void k(int* a) { int x; asm(\"mov.u32 %0, 1;\" : \"=r\"(x)); a[0] = x; }",
    "C2M107": "__global__ void inner(int* a) { a[0] = 1; } __global__ void k(int* a) { inner<<<1, 1>>>(a); }",
    "C2M108": "#include <tuple>\n__global__ void k(int* a) { std::tuple<int, int> t(a[0], 2); a[1] = std::get<0>(t); }",
    "C2M109": "__global__ void k(int* a) { static int n; a[0] = n++; }",
    "C2M111": "struct L { int i; __device__ L() { i = threadIdx.x; } }; __global__ void k(int* a) { L l; a[l.i] = 1; }",
    "C2M112": "__global__ void k(int* a) { __trap(); }",
    "C2M113": "__device__ void inc(float& x) { x += 1; } __global__ void k(float4* a) { float4 v = a[0]; inc(v.x); a[0] = v; }",
    "C2M115": "template <class F> __global__ void k(int* a, F f) { a[0] = f(1); } void go(int* a, int y) { k<<<1, 1>>>(a, [&] __device__ (int x) { return x + y; }); }",
    "C2M116": "__global__ void k(unsigned long long* a) { atomicCAS(a, 1ull, 2ull); }",
    "C2M117": "__global__ void k(double* a) { atomicAdd(a, 1.0); }",
    "C2M118": "__device__ int fib(int n) { return n < 2 ? n : fib(n - 1) + fib(n - 2); } __global__ void k(int* a) { a[0] = fib(a[0]); }",
    "C2M119": "__device__ int f(int x) { return x + threadIdx.x; } __device__ int g(int x) { return -x; } __global__ void k(int* a) { int (*p)(int) = a[0] ? f : g; a[1] = p(2); }",
    "C2M201": "#include <cusparse.h>\n__global__ void k(int* a) { a[0] = 1; }",
    "C2M202": "__global__ void k(int* a) { a[0] = 1; } void f() { cudaImportExternalMemory(0, 0); }",
    "C2M203": "__global__ void k(int* a) { a[0] = undeclared; }",
}


NOT_COMPILED = """__device__ int helper(int a) {
    return a + 1;
}
// a comment
template <class T> __global__ void wide(T* a, int n) {
    __shared__ T s[4];
    if (n > 2) { s[0] = a[0]; }
    long double product = (long double)a[1] * a[2];
    a[3] = helper((int)(product / 64));
}
void go(long long* a) { wide<<<1, 1>>>(a, 3); }
int main() { go(nullptr); }
"""


class CompileErrors(unittest.TestCase):
    """what a compiler says about a generated file comes back as a message about the CUDA source"""

    def test_metal_error_is_traced(self):
        p, m, _ = translate(NOT_COMPILED)
        line = next(i for i, t in enumerate(m.split("\n"), 1) if "product =" in t)
        self.assertEqual(p.blame("metal/t.metal:%d:5: error: 'long double' is not supported in Metal\n    long double product\n    ^\n1 error generated.\n" % line), 1)
        (code, (f, at), detail, _), = [d for d in p.diags.items if d[0] == "C2M204"]
        self.assertEqual((os.path.basename(f), at - HEAD.count("\n")), ("t.cu", 8))
        self.assertIn("'long double' is not supported in Metal (metal/t.metal:%d)" % line, detail)

    def test_error_in_a_kit_header_is_traced_to_the_program(self):
        p, m, _ = translate(NOT_COMPILED)
        line = next(i for i, t in enumerate(m.split("\n"), 1) if "helper((int)" in t)
        p.blame("c2m/cuda2metal_device.h:90:5: error: no viable conversion\nmetal/t.metal:%d:5: note: in instantiation of function template specialization 'f' requested here\n" % line)
        self.assertEqual([d[1][1] - HEAD.count("\n") for d in p.diags.items if d[0] == "C2M204"], [9])

    def test_host_and_link_errors(self):
        p, _, h = translate(NOT_COMPILED)
        line = next(i for i, t in enumerate(h.split("\n"), 1) if "go(nullptr)" in t)
        self.assertEqual(p.blame("t.cpp:%d:14: error: no matching function for call to 'go'\nUndefined symbols for architecture arm64:\n  \"other(int)\", referenced from:\n      _main in t.o\nld: symbol(s) not found\n" % line), 2)
        self.assertEqual([d[1][1] - HEAD.count("\n") for d in p.diags.items if d[0] == "C2M204"][0], 12)
        self.assertIn("other(int)", p.diags.items[-1][2])

    def test_a_line_that_is_explained_already_is_not_reported_twice(self):
        p, m, _ = translate("__global__ void k(int* a) {\n    int* p = (int*)malloc(4);\n    a[0] = p[0];\n}")
        line = next(i for i, t in enumerate(m.split("\n"), 1) if "malloc" in t)
        self.assertEqual(p.blame("metal/t.metal:%d:20: error: use of undeclared identifier 'malloc'\n" % line), 1)
        self.assertNotIn("C2M204", {d[0] for d in p.diags.items})

    @unittest.skipUnless(METAL, "needs the Metal compiler")
    def test_port_and_run_say_it(self):
        with tempfile.TemporaryDirectory() as t:
            write(os.path.join(t, "t.cu"), HEAD + NOT_COMPILED)
            at = "t.cu:%d  C2M204" % (HEAD.count("\n") + 8)
            r = subprocess.run([sys.executable, "-m", "cuda2metal", "port", os.path.join(t, "t.cu"), "-o", os.path.join(t, "out")], capture_output=True, text=True, cwd=os.path.dirname(HERE))
            self.assertIn(at, r.stdout + r.stderr)
            with open(os.path.join(t, "out", "PORTING.md")) as f:
                self.assertIn("C2M204", f.read())
            r = subprocess.run([sys.executable, "-m", "cuda2metal", "check", "--cpu-only", os.path.join(t, "t.cu")], capture_output=True, text=True, cwd=os.path.dirname(HERE))
            self.assertEqual(r.returncode, 1)
            self.assertIn(at, r.stderr)


class Messages(unittest.TestCase):
    """each message appears for the code it describes; codes that only mean trouble never appear for clean code"""

    def test_every_code_has_a_sample(self):
        self.assertEqual(sorted(CODES), sorted(list(SAMPLES) + ["C2M204"]))         # that one is about a compiler's output: see CompileErrors

    def test_recursion_does_not_compile(self):
        """Metal's compiler accepts recursion and gets it wrong, so the file must refuse"""
        _, m, _ = translate(SAMPLES["C2M118"])
        self.assertIn("#error", m)

    def test_clean(self):
        p, _, _ = translate("__global__ void k(float* a, int n) { if ((int)threadIdx.x < n) a[threadIdx.x] += 1.0f; }")
        self.assertEqual(p.diags.items, [])


    def blocking(self, code):
        p, _, _ = translate(code)
        return [(c, line - HEAD.count("\n"), detail) for c, (_f, line), detail, _k in p.diags.blocking]

    def test_wide_integers(self):
        """Metal's compiler accepts __int128, but making a pipeline that multiplies or divides one crashes the driver's compiler"""
        found = self.blocking("""__global__ void k(unsigned long long* a) {
    unsigned __int128 p = a[0];
    p += a[1];
    a[2] = (unsigned long long)(p >> 64);
    p = p * a[3];
    p %= 7;
}""")
        self.assertEqual([(c, line) for c, line, _d in found], [("C2M112", 5), ("C2M112", 6)])
        self.assertIn("__int128", found[0][2])

    def test_functions_the_kit_does_not_have(self):
        found = self.blocking("""void f(int);
__global__ void k(float* a, cudaTextureObject_t t) {
    a[0] = tex2DGather<float>(t, 1, 2);
    a[1] = __cosf_magic(a[2]);
}
void go() {
    cudaFooBar(3);
}""")
        self.assertEqual(sorted((c, line) for c, line, _d in found), [("C2M112", 3), ("C2M112", 4), ("C2M202", 7)])
        self.assertIn("tex2DGather", found[0][2] + found[1][2])

    def test_a_source_error_names_its_line(self):
        self.assertEqual([(c, line) for c, line, _d in self.blocking("\n\n__global__ void k(int* a) {\n    a[0] = missing;\n}")], [("C2M203", 4)])

    def test_an_error_inside_a_library_header_names_the_call(self):
        found = self.blocking("""#include <thrust/device_vector.h>
#include <thrust/sort.h>
struct P { int a; };
void f(thrust::device_vector<P>& v) {
    thrust::sort(v.begin(), v.end());
}""")
        self.assertEqual([(c, line) for c, line, _d in found], [("C2M203", 5)])
        self.assertRegex(found[0][2], r"invalid operands.*c2m_thrust\.h")

    def test_wide_tiles(self):
        found = self.blocking("""#include <cooperative_groups.h>
namespace cg = cooperative_groups;
__global__ void k(int* a) {
    auto block = cg::this_thread_block();
    auto tile = cg::tiled_partition<64>(block);
    a[0] = tile.thread_rank();
}""")
        self.assertEqual([(c, line) for c, line, _d in found], [("C2M112", 5)])
        self.assertIn("64", found[0][2])

    def test_kit_headers(self):
        """what goes wrong inside the kit's own headers is reported on the program's line, and remarks about them are not made"""
        p, _, _ = translate("""#include <cuda/atomic>
#include <cuda/std/array>
__global__ void k(unsigned long long* a, short* b, double* d) {
    cuda::atomic_ref<unsigned long long> x(a[0]);
    a[1] = x.fetch_add(1);
    x.fetch_max(2);
    x += 3;
    x.exchange(7);
    cuda::atomic_ref<short> y(b[0]);
    y.fetch_add(1);
    cuda::std::array<double, 2> z{{1, 2}};
    d[0] = z[0] + z.back();
}""")
        self.assertEqual({(code, line - HEAD.count("\n")) for code, (_f, line), _d, _k in p.diags.blocking}, {("C2M104", 5), ("C2M116", 8), ("C2M112", 10)})
        self.assertFalse([w for _c, w, _d, _k in p.diags.items if "/runtime/" in w[0]])


class Declared(unittest.TestCase):
    """what the translator lets a kernel call has to exist in Metal, or be reported"""

    @unittest.skipUnless(METAL, "needs the Metal compiler")
    def test_every_declared_function_exists_in_metal(self):
        from cuda2metal import analyze, clang
        runtime = os.path.join(analyze.HERE, "runtime")
        names = set()

        def walk(c):
            for k in c.kids:
                if k.kind in ("LinkageSpec", "UnexposedDecl"):
                    walk(k)
                elif k.kind in ("FunctionDecl", "FunctionTemplate") and (k.start[0] or "").startswith(runtime) and "attribute(device)" in k.attrs and not k.name.startswith("operator"):
                    names.add(k.name.split("<")[0])
        with tempfile.TemporaryDirectory() as t:
            write(t + "/t.cu", HEAD + "".join("#include <%s>\n" % h for h in ("cooperative_groups.h", "cuda_fp16.h", "cuda_bf16.h", "cuComplex.h", "curand_kernel.h")))
            walk(clang.parse(os.path.realpath(t + "/t.cu"), analyze.PARSE_ARGS + ["-std=c++17"])[0])
            self.assertGreater(len(names), 500)
            text = '#define C2M_USES_HALF\n#include "cuda2metal_device.h"\n#include "cuda2metal_double.h"\nnamespace declared {\n'
            order = sorted(names)
            write(t + "/t.metal", text + "\n".join("using ::%s;" % n for n in order) + "\n}\n")
            log = subprocess.run(["xcrun", "metal", "-std=metal3.2", "-ferror-limit=0", "-fsyntax-only", "-I", runtime, t + "/t.metal"], capture_output=True, text=True).stderr
        missing = {n for n in names if re.search(r"error: no member named '%s'" % re.escape(n), log)}
        self.assertEqual(missing - {n.split(":")[0] for n in analyze.NO_METAL}, set(), log[-3000:] if "fatal" in log else "")


def message_test(code, text):
    def test(self):
        p, _, _ = translate(text)
        self.assertIn(code, {d[0] for d in p.diags.items})
    return test


for c, t in SAMPLES.items():
    setattr(Messages, "test_" + c, message_test(c, t))


if __name__ == "__main__":
    unittest.main()
