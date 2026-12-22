"""Translates a set of CUDA files into a folder that builds on a Mac."""
import os
import re
import shutil
import subprocess
import sys
from collections import Counter

from . import __version__, clang
from .analyze import HERE
from .diagnostics import CODES, NOTE, STOP, WARN, Diagnostics
from .host import HostWriter, pointer_fields
from .lexer import lex
from .metal import MetalUnit

METAL_FLAGS = ["-std=metal3.2", "-fno-fast-math", "-fmetal-enable-logging", "-Wno-c++17-extensions"]
LIBRARIES = {"cublas": "cuBLAS", "cufft": "cuFFT", "curand": "cuRAND", "thrust": "Thrust", "cusparse": "cuSPARSE", "cusolver": "cuSOLVER", "cudnn": "cuDNN", "npp": "NPP",
             "cub": "CUB", "nvcomp": "nvCOMP", "cutlass": "CUTLASS", "stdexec": "stdexec", "mma": "mma.h", "curand_kernel": "cuRAND device API"}

# words that a generated line has and its source line has not, or that say nothing about which line it is
COMMON = {"device", "thread", "threadgroup", "constant", "const", "int", "float", "void", "return", "if", "for", "uint3", "threadIdx", "blockIdx", "blockDim", "gridDim", "c2m", "c2m_guard", "launch", "i", "0", "1"}


def api_names():
    names = set()
    for h in ("cuda_runtime.h", "c2m_graph.h"):
        with open(os.path.join(HERE, "runtime", h)) as f:
            names |= set(re.findall(r"\bcuda[A-Z]\w*", f.read()))
    with open(os.path.join(HERE, "runtime", "cuda.h")) as f:
        names |= set(re.findall(r"\b(?:cu[A-Z]|CU[a-z]|CU_)\w*", f.read()))
    for h in ("cublas_v2.h", "cufft.h", "curand.h", "curand_kernel.h"):
        with open(os.path.join(HERE, "runtime", h)) as f:
            text = f.read()
        names |= set(re.findall(r"\b(?:cublas|cufft|curand|CUBLAS_|CUFFT_|CURAND_)\w*", text))
        for body in re.findall(r"cublas##P##(\w+)", text):
            names |= {"cublas" + p + body for p in "SDCZ"}
        names |= {"cublasI" + p + b for p in "sdcz" for b in ("amax", "amin")}
    return names


class Project:
    def __init__(self, files, root=None, args=(), name=None, standard="c++17"):
        self.files = [os.path.realpath(f) for f in files]
        self.root = os.path.realpath(root or (os.path.dirname(self.files[0]) if len(self.files) == 1 else os.path.commonpath([os.path.dirname(f) for f in self.files])))
        self.args = ["-std=" + standard] + list(args)
        self.standard = standard
        self.name = name or os.path.basename(self.root) or "app"
        self.diags = Diagnostics()
        self.host, self.metal, self.units, self.sources = {}, {}, [], []
        self.checked = {}
        self.origin = {}                    # a generated host file -> the file it came from
        self.texts = {}
        self.parse_errors = []
        self.uses_double = False

    def rel(self, path):
        r = os.path.relpath(path, self.root)
        return r if not r.startswith("..") else os.path.join("external", os.path.basename(path))

    def translate(self):
        known = api_names()
        modules = by_name = False
        for f in self.files:
            with open(f, "rb") as src:
                text = src.read()
            modules |= b"cuModuleGet" in text
            by_name |= b"cuModuleGetGlobal" in text
        for f in self.files:
            r = self.rel(f)
            base, ext = os.path.splitext(r)
            if ext not in (".cu", ".cpp", ".cc", ".cxx", ".c"):
                continue
            stem = re.sub(r"\W", "_", base)
            if ext == ".c":
                with open(f, "rb") as src:
                    self.host[r] = src.read()
                self.sources.append(r)
                continue
            u = MetalUnit(f, self.args, self.diags, stem, by_name)
            self.units.append(u)
            library = False
            for e in u.errors:
                m = re.search(r"'([^']+)' file not found", e)
                key = re.split(r"[/_.]", m.group(1))[0] if m else ""
                library |= key in LIBRARIES or any(key.startswith(k) for k in LIBRARIES if len(k) > 3)
            said = set()
            for e in u.errors[:20]:
                self.parse_errors.append(e)
                if library:
                    break           # everything after the missing library header would be noise; _host_scan reports it
                m = re.match(r"(.*?):(\d+):\d+: (?:fatal )?error: (.*)", e)
                where, inside = (os.path.realpath(m.group(1)), int(m.group(2))) if m else (f, 1), ""
                if m and where[0] not in u.files:           # in a library's header: the notes say which line of the program called it
                    calls = [re.match(r"(.*?):(\d+):\d+: note: .*(?:requested here|in instantiation|expanded from)", n) for n in u.notes.get(e, ())]
                    calls = [(os.path.realpath(c.group(1)), int(c.group(2))) for c in calls if c]
                    inside = " (%s:%d)" % (os.path.basename(where[0]), where[1])
                    where = next((c for c in calls if c[0] in u.files), where)
                    if where[0] not in u.files and said:
                        continue                            # clang names the caller only once: this follows from the error before
                name = re.search(r"undeclared identifier '(\w+)'", e)
                name = name.group(1) if name else ""
                if re.match(r"(tex|surf)[A-Z1-3]|__[a-z]|atomic[A-Z]", name):
                    self.diags.add("C2M112", where, name)
                    said.add(where)
                if where in said:
                    continue        # one error on a line tends to bring others with it
                said.add(where)
                if not re.match(r"cuda[A-Z]|cu[A-Z]|cublas|cufft|curand", name):      # _host_scan has these
                    self.diags.add("C2M203", where, m.group(3) + inside if m else e.split("\n")[0])
            text = u.metal_source()
            if any(re.search(r"\bcudaHostRegister\b", u.src(p).text) for p in u.files):
                self._managed_pointers(u)
            if u.kernels:
                self.metal[stem] = text
                self.uses_double |= u.uses_double
            for lam in u.lambdas.values():
                lam.pointers = pointer_fields(lam.expr.type)
            h = HostWriter(u, modules=modules)
            cpu = HostWriter(u, check=True, modules=modules)
            out = base + ".cpp" if ext == ".cu" else r
            if ext == ".cu" and any(self.rel(g) == out for g in self.files):
                out = base + ".cu.cpp"
            u.host_file = out
            for p in u.files:
                self._host_scan(u, p, known)
                self.checked[out if p == f else self.rel(p)] = cpu.text(p)
                if p == f:
                    self.host[out] = h.text(p)
                    self.sources.append(out)
                    if any(inc and inc[0] for q, inc in u.includes.items() if q == p):
                        self.host[self.rel(p)] = h.text(p)
                elif p not in self.files or self.rel(p) not in self.host:
                    self.host[self.rel(p)] = h.text(p)
            # a .cu file that another file includes keeps its own name as well
        included = {self.rel(q) for u in self.units for q in u.files if q != u.path}
        for u in self.units:
            if self.rel(u.path) in included and self.rel(u.path) not in self.host:
                self.host[self.rel(u.path)] = HostWriter(u).text(u.path)
                self.checked[self.rel(u.path)] = HostWriter(u, check=True).text(u.path)
        for r in self.sources:
            self.checked.setdefault(r, self.host[r])
        for u in self.units:
            for p in u.files:
                self.origin.setdefault(self.rel(p), p)
            self.origin[u.host_file] = u.path
        for p in self.origin.values():
            with open(p, encoding="latin-1") as f:
                self.texts[p] = f.read()
        return self

    def _managed_pointers(self, u):
        """structs with pointers that kernels reach through a pointer, in a program that uses CPU-visible memory"""
        for k in u.kernels:
            for p in k.args:
                t = p.type.canonical
                if t.is_pointer and t.pointee.canonical.is_record and pointer_fields(t.pointee):
                    self.diags.add("C2M007", u.where(p.start[0], p.start[1]), "%s, argument %s of %s" % (t.pointee.canonical.spelling, p.name, k.name.split("<")[0]))

    def _host_scan(self, u, path, known):
        src = u.src(path)
        defined = None
        driver = any(re.search(r"#\s*include\s*[<\"]cuda\.h", u.src(p).text) for p in u.files)
        for t in src.tokens:
            library = t.kind == "ident" and re.match(r"(cublas|cufft|curand)[A-Z_]|(CUBLAS|CUFFT|CURAND)_", t.text)
            if t.kind == "ident" and (library or re.match(r"cuda[A-Z]", t.text) or (driver and re.match(r"cu[A-Z]|CU[a-z]|CU_", t.text))) and t.text not in known:
                if defined is None:
                    defined = " ".join(u.src(p).text for p in u.files)
                if re.search(r"(?:#\s*define\s+|\b(?:void|int|bool|auto|double|float|struct|class|enum|cudaError_t|using|typename|size_t)[\s*&]+)%s\b" % t.text, defined) or re.search(r"\b%s\s*(?:=[^=]|;|,)" % t.text, defined):
                    continue
                self.diags.add("C2M201" if library else "C2M202", u.where(path, t.start), t.text)
        for m in re.finditer(r"#\s*include\s*[<\"]([^>\"]+)", src.text):
            key = re.split(r"[/_.]", m.group(1))[0]
            if os.path.exists(os.path.join(HERE, "runtime", m.group(1))):
                continue
            key = "curand_kernel" if m.group(1).startswith("curand_kernel") else key
            key = next((k for k in sorted(LIBRARIES, key=len, reverse=True) if key.startswith(k) and len(k) > 3), key)
            if key in LIBRARIES and not os.path.exists(os.path.join(os.path.dirname(path), m.group(1))):
                self.diags.add("C2M201" if key not in ("curand_kernel", "mma") else "C2M108", u.where(path, m.start()), "%s (%s)" % (LIBRARIES[key], m.group(1)))

    # ---------------------------------------------------------------- compilers
    def blame(self, log):
        """turns a compiler's errors about the generated files into messages about the CUDA source; returns how many it could place"""
        if any(d[0] == "C2M203" for d in self.diags.items):
            return 0                                        # the source itself was not understood: these errors only follow from that
        known = {where for _code, where, _, _ in self.diags.blocking}
        placed, waiting = 0, None
        for text in log.split("\n"):
            m = re.match(r"(\S.*?):(\d+):(\d+): (?:fatal )?(error|note): (.*)", text)
            link = re.match(r"\s+\"(.+)\", referenced from:", text)
            if link:
                self.diags.add("C2M204", (self.files[0], 1), "nothing defines %s" % link.group(1))
                placed += 1
                waiting = None
            if not m:
                continue
            if m.group(4) == "error":
                waiting = m.group(5)
            elif waiting is None or not re.search(r"requested here|expanded from|in instantiation", m.group(5)):
                continue
            at = self._source_line(m.group(1), int(m.group(2)))
            if at is None:
                continue                                    # inside the kit's own headers: one of the notes that follow says who used it
            if at not in known:
                known.add(at)                               # what else is said about this line mostly follows from the first error
                self.diags.add("C2M204", at, "%s (%s:%s)" % (waiting, m.group(1), m.group(2)))
            placed += 1
            waiting = None
        return placed

    def _source_line(self, name, line):
        """(source file, line) for a line of a generated file"""
        name = os.path.normpath(name)
        stem = re.match(r"metal/(\w+)\.metal$", name)
        host = name[len("check/"):] if name.startswith("check/") else name
        if stem and stem.group(1) in self.metal:
            unit = next(u for u in self.units if u.stem == stem.group(1))
            text, files = self.metal[stem.group(1)], unit.files
        elif host in self.origin:
            text = (self.checked if name != host else self.host)[host].decode("latin-1")
            files = [self.origin[host]]
        else:
            return None
        made = text.split("\n")

        def words(t):
            return Counter(w for w in re.findall(r"\w+", t) if w not in COMMON)
        sources = [(f, n, words(t)) for f in files for n, t in enumerate(self.texts[f].split("\n"), 1)]
        for up in range(line - 1, max(-1, line - 40), -1):  # a line that says too little is placed by the one above it
            want = words(made[up]) if up < len(made) else Counter()
            if sum(want.values()) < 2:
                continue
            best = max(((sum((want & have).values()) / max(sum(want.values()), sum(have.values()), 1), -abs(n - up), f, n) for f, n, have in sources), default=None)
            if best and best[0] >= 0.3:
                return best[2], best[3]
        return files[0], 1

    def try_metal(self, out):
        """asks Metal's compiler about each .metal file, if there is one on this machine"""
        if sys.platform != "darwin" or subprocess.run(["xcrun", "-f", "metal"], capture_output=True).returncode:
            return True
        runs = [subprocess.Popen(["xcrun", "metal"] + METAL_FLAGS + ["-fsyntax-only", "-Ic2m", "metal/%s.metal" % s], cwd=out, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True) for s in sorted(self.metal)]
        logs = [r.communicate()[0] for r in runs]
        bad = [log for r, log in zip(runs, logs) if r.returncode]
        for log in bad:
            self.blame(log)
        return not bad

    # ---------------------------------------------------------------- output
    def write_report(self, out):
        with open(os.path.join(out, "PORTING.md"), "w") as f:
            f.write(self.report())

    def write(self, out):
        os.makedirs(os.path.join(out, "c2m"), exist_ok=True)
        os.makedirs(os.path.join(out, "metal"), exist_ok=True)
        rt = os.path.join(HERE, "runtime")
        shutil.copytree(rt, os.path.join(out, "c2m"), dirs_exist_ok=True, ignore=lambda d, fs: [f for f in fs if f == "cuda2metal_double.h" and not self.uses_double or f == "c2m_parallel.metal"])
        if self.uses_parallel:
            shutil.copy(os.path.join(rt, "c2m_parallel.metal"), os.path.join(out, "metal"))
        shutil.copytree(os.path.join(HERE, "check"), os.path.join(out, "c2m", "check"), dirs_exist_ok=True)
        for r, data in list(self.host.items()) + [(os.path.join("check", r), d) for r, d in self.checked.items()]:
            p = os.path.join(out, r)
            os.makedirs(os.path.dirname(p), exist_ok=True)
            with open(p, "wb") as f:
                f.write(data)
        for stem, text in self.metal.items():
            with open(os.path.join(out, "metal", stem + ".metal"), "wb") as f:
                f.write(text.encode("latin-1", "replace"))
        with open(os.path.join(out, "Makefile"), "w") as f:
            f.write(self.makefile())
        self.write_report(out)
        return out

    @property
    def uses_parallel(self):
        """does it call something that c2m_parallel.metal can do on the GPU?"""
        thrust = os.path.join(HERE, "runtime", "thrust")
        return any(p.startswith(thrust) for u in self.units for p in u.includes) or any(re.search(r"\bDevice(Reduce|Scan|RadixSort)\b", t) for t in self.texts.values())

    def extra_flags(self):
        out = []
        it = iter(self.args)
        for a in it:
            if a.startswith("-D"):
                out.append(a if a != "-D" else "-D" + next(it))
            elif a.startswith("-I"):
                p = a[2:] or next(it)
                out.append("-I" + os.path.relpath(os.path.realpath(p), self.root) if os.path.realpath(p).startswith(self.root) else "-I" + os.path.realpath(p))
        return out

    def makefile(self):
        src = sorted(set(self.sources))
        return """# Builds the translated program. `make` needs Xcode for the Metal compiler; without it the .metal sources are
# copied next to the program and compiled the first time they are used.
APP      := {app}
SOURCES  := {src}
METAL    := {metal}
CXXFLAGS := -std={std} -O2 -Ic2m -I. {flags}
MFLAGS   := {mflags} -Ic2m
HAVE_METAL := $(shell xcrun -f metal >/dev/null 2>&1 && echo yes)

ifeq ($(HAVE_METAL),yes)
SHADERS := $(METAL:%=%.metallib)
else
SHADERS := $(METAL:%=%.metal) cuda2metal_device.h{dbl}
endif

all: $(APP) $(SHADERS)
shaders: $(SHADERS)

$(APP): $(SOURCES) c2m_runtime.o
\tclang++ $(CXXFLAGS) $(SOURCES) c2m_runtime.o -framework Metal -framework Foundation -framework IOKit -framework Accelerate -o $@
c2m_runtime.o: c2m/c2m_runtime.mm c2m/cuda_runtime.h
\tclang++ -std=c++17 -O2 -fobjc-arc -Ic2m -c $< -o $@
%.metallib: metal/%.metal c2m/cuda2metal_device.h
\txcrun metal $(MFLAGS) $< -o $@
%.metal: metal/%.metal
\tcp $< $@
cuda2metal_%.h: c2m/cuda2metal_%.h
\tcp $< $@
# runs every kernel on the CPU as well, from the original source, and compares: make check ARGS="..."
check: $(APP)_check $(SHADERS)
\t./$(APP)_check $(ARGS)
$(APP)_check: $(SOURCES:%=check/%) c2m/check/c2m_check.cpp c2m/check/c2m_cpu.h c2m_runtime.o
\tclang++ -std={std} -O2 -w -DC2M_CHECK -Ic2m -Ic2m/check -Icheck {cflags} $(SOURCES:%=check/%) c2m/check/c2m_check.cpp c2m_runtime.o -framework Metal -framework Foundation -framework IOKit -framework Accelerate -o $@
clean:
\trm -f $(APP) $(APP)_check *.metallib *.air c2m_runtime.o
.PHONY: all shaders check clean
""".format(cflags=" ".join("-Icheck/" + f[2:] if f.startswith("-I") and not f.startswith("-I/") else f for f in self.extra_flags()), app=self.name, src=" ".join(src), metal=" ".join(sorted(self.metal) + ["c2m_parallel"] * self.uses_parallel), std=self.standard, flags=" ".join(self.extra_flags()), mflags=" ".join(METAL_FLAGS),
           dbl=" cuda2metal_double.h" if self.uses_double else "")

    def counts(self):
        c = {NOTE: 0, WARN: 0, STOP: 0}
        for code, *_ in self.diags.items:
            c[CODES[code][0]] += 1
        return c

    def kernels(self):
        for u in self.units:
            for k in u.kernels:
                fn = u.functions.get(k.location[:2])
                if fn and fn.variants:
                    yield u, fn, list(fn.variants.values())[0]

    def report(self):
        c = self.counts()
        seen, rows = set(), []
        blocked = {}
        for code, where, detail, kernel in self.diags.items:
            if CODES[code][0] == STOP and kernel:
                blocked.setdefault(kernel, set()).add(code)
        for u, fn, v in self.kernels():
            if (u.stem, fn.name) in seen:
                continue
            seen.add((u.stem, fn.name))
            slots = ", ".join("%d %s" % (i, n) for i, n, _, _ in getattr(v, "info", []))
            state = "needs work (%s)" % ", ".join(sorted(blocked[fn.name])) if fn.name in blocked else "translated"
            rows.append("| `%s` | `metal/%s.metal` | %s | %s |" % (fn.name, u.stem, slots, state))
        out = ["# Porting notes for %s" % self.name, "", "Written by cuda2metal %s." % __version__, "",
               "%d kernels translated. %d things need a person, %d warnings, %d notes." % (len(rows), c[STOP], c[WARN], c[NOTE]), "", "## Kernels", "",
               "Before the first real run, use `make check ARGS=\"...\"`. It runs each kernel on the CPU from the original source, then compares the GPU's results. A kernel that never ends can freeze the whole Mac; this finds it first.", "",
               "| Kernel | File | Buffer slots | State |", "|---|---|---|---|"] + rows
        for level, title in ((STOP, "Needs a person"), (WARN, "Check these"), (NOTE, "Good to know")):
            items = [d for d in self.diags.items if CODES[d[0]][0] == level]
            if not items:
                continue
            out += ["", "## " + title]
            by = {}
            for code, where, detail, _ in items:
                by.setdefault(code, []).append((where, detail))
            for code in sorted(by):
                _, name, why, fix = CODES[code]
                out += ["", "### %s: %s" % (code, name), "", why, "", "What to do: " + fix, ""]
                for (f, line), detail in by[code][:40]:
                    out.append("- `%s:%d` %s" % (self.rel(f), line, detail))
                if len(by[code]) > 40:
                    out.append("- and %d more" % (len(by[code]) - 40))
        return "\n".join(out) + "\n"


def gather(paths):
    """a folder means every source file in it"""
    out = []
    for p in paths:
        if os.path.isdir(p):
            for d, ds, fs in os.walk(p):
                ds[:] = [x for x in ds if not x.startswith(".")]
                out += [os.path.join(d, f) for f in sorted(fs) if f.endswith((".cu", ".cpp", ".cc", ".cxx", ".c"))]
        else:
            out.append(p)
    return out


def build(out, target=None):
    r = subprocess.run(["make", "-j8", "-C", out] + ([target, "shaders"] if target else []), capture_output=True, text=True)
    return r.returncode == 0, r.stdout + r.stderr
