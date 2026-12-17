"""python3 -m unittest discover tests

The programs in tests/programs are translated, built, and run on this machine's GPU; each compares the GPU with the CPU.
On a Mac without an Apple GPU (most CI machines) they are only built; elsewhere only the translation is checked."""
import os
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
        r = subprocess.run([sys.executable, "-m", "cuda2metal", "run", src], capture_output=True, text=True, cwd=os.path.dirname(HERE))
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
    "C2M007": "struct N { int v; N* next; }; __global__ void k(N* n) { n->v = n->next->v; } void f() { N* p; cudaMallocManaged(&p, sizeof(N)); }",
    "C2M008": "__global__ void k(int* a) { a[0] = (int)clock64(); }",
    "C2M009": "__device__ float2 operator+(float2 a, float2 b) { return make_float2(a.x + b.x, a.y + b.y); } __global__ void k(float2* a) { a[0] = a[1] + a[2]; }",
    "C2M010": "__global__ void k(int* a) { a[0] = a[1] * 0.5; }",
    "C2M101": "__global__ void k(int* a) { if (a[0]) goto end; a[1] = 1; end: a[2] = 1; }",
    "C2M102": "struct A { int x; }; struct B : A { int y; }; __global__ void k(B* b) { b->x = b->y; }",
    "C2M103": "__global__ void k(int* a) { __shared__ int s[4]; int* p = a; if (a[0]) p = s; p[0] = 1; }",
    "C2M104": "__global__ void k(unsigned long long* a) { unsigned long long old = atomicAdd(a, 1ull); a[1] = old; }",
    "C2M105": "__global__ void k(int* a) { int* p = new int[4]; a[0] = p[0]; delete[] p; }",
    "C2M106": "__global__ void k(int* a) { int x; asm(\"mov.u32 %0, 1;\" : \"=r\"(x)); a[0] = x; }",
    "C2M107": "__global__ void inner(int* a) { a[0] = 1; } __global__ void k(int* a) { inner<<<1, 1>>>(a); }",
    "C2M108": "#include <algorithm>\n__global__ void k(int* a) { a[0] = std::clamp(a[0], 1, 5); }",
    "C2M109": "__global__ void k(int* a) { static int n; a[0] = n++; }",
    "C2M110": "__global__ void k(" + ", ".join("int* a%d" % i for i in range(33)) + ") { a0[0] = 1; }",
    "C2M111": "struct L { int i; __device__ L() { i = threadIdx.x; } }; __global__ void k(int* a) { L l; a[l.i] = 1; }",
    "C2M112": "__global__ void k(int* a) { a[0] = __syncthreads_count(a[0]); }",
    "C2M113": "__device__ void inc(float& x) { x += 1; } __global__ void k(float4* a) { float4 v = a[0]; inc(v.x); a[0] = v; }",
    "C2M114": "__global__ void k(float** rows) { rows[0][1] = 2; }",
    "C2M115": "template <class F> __global__ void k(int* a, F f) { a[0] = f(1); } void go(int* a) { k<<<1, 1>>>(a, [=] __device__ (int x) { return x + 1; }); }",
    "C2M116": "__global__ void k(unsigned long long* a) { atomicCAS(a, 1ull, 2ull); }",
    "C2M117": "__global__ void k(double* a) { atomicAdd(a, 1.0); }",
    "C2M118": "__device__ int fib(int n) { return n < 2 ? n : fib(n - 1) + fib(n - 2); } __global__ void k(int* a) { a[0] = fib(a[0]); }",
    "C2M119": "__device__ int f(int x) { return x; } __device__ int g(int x) { return -x; } __global__ void k(int* a) { int (*p)(int) = a[0] ? f : g; a[1] = p(2); }",
    "C2M201": "#include <cublas_v2.h>\n__global__ void k(int* a) { a[0] = 1; }",
    "C2M202": "__global__ void k(int* a) { a[0] = 1; } void f() { cudaGraphLaunch(0, 0); }",
    "C2M203": "__global__ void k(int* a) { a[0] = undeclared; }",
}


class Messages(unittest.TestCase):
    """each message appears for the code it describes; codes that only mean trouble never appear for clean code"""

    def test_every_code_has_a_sample(self):
        self.assertEqual(sorted(CODES), sorted(SAMPLES))

    def test_recursion_does_not_compile(self):
        """Metal's compiler accepts recursion and gets it wrong, so the file must refuse"""
        _, m, _ = translate(SAMPLES["C2M118"])
        self.assertIn("#error", m)

    def test_clean(self):
        p, _, _ = translate("__global__ void k(float* a, int n) { if ((int)threadIdx.x < n) a[threadIdx.x] += 1.0f; }")
        self.assertEqual(p.diags.items, [])


def message_test(code, text):
    def test(self):
        p, _, _ = translate(text)
        self.assertIn(code, {d[0] for d in p.diags.items})
    return test


for c, t in SAMPLES.items():
    setattr(Messages, "test_" + c, message_test(c, t))


if __name__ == "__main__":
    unittest.main()
