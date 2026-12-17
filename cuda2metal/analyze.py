"""Reads one CUDA source file and works out what Metal needs to know about it.

The main job is memory spaces. `float* p` is enough in CUDA; Metal wants `device float* p`, `threadgroup float* p`
or `thread float* p`. Starting from each kernel (whose pointer arguments are device memory) the analysis follows
pointers through variables, struct fields, calls and returns. A function called with different kinds of memory is
analysed once for each combination, and later printed once for each."""
import os
import re

from . import clang
from .lexer import Edits, Macro, Source, expand_macros

HERE = os.path.dirname(os.path.realpath(__file__))
PARSE_ARGS = ["-x", "cuda", "--cuda-host-only", "-nocudainc", "-nocudalib", "-DC2M_PARSE", "-D__CUDACC__=1", "-D__NVCC__=1", "-D__CUDA_ARCH__=900",
              "-isystem", os.path.join(HERE, "runtime"), "-isystem", os.path.join(HERE, "parse"), "-include", "cuda_runtime.h", "-Xclang", "-fcuda-allow-variadic-functions", "-Wno-everything", "-ferror-limit=0"]

BUILTIN_VARS = ("threadIdx", "blockIdx", "blockDim", "gridDim")
LANE_FUNCS = {"__shfl_sync", "__shfl_down_sync", "__shfl_up_sync", "__shfl_xor_sync", "__shfl", "__shfl_down", "__shfl_up", "__shfl_xor"}
WARP_FUNCS = LANE_FUNCS | {"__ballot_sync", "__any_sync", "__all_sync", "__ballot", "__any", "__all", "__activemask", "__syncwarp", "__match_any_sync", "__match_all_sync"}
VOTES = {"__syncthreads_count", "__syncthreads_and", "__syncthreads_or"}
# functions of the kit's own headers that need the kernel's indices: what the translator adds in front of their arguments
NEEDS = {"this_thread_block": ("threadIdx", "blockDim", "simdLane"), "this_grid": ("threadIdx", "blockIdx", "blockDim", "gridDim"), "coalesced_threads": ("simdLane",)}
NO_METAL = {"__trap", "atomicCAS:unsigned short", "__nanosleep"}
VECTOR = re.compile(r"^(?:const |volatile )*(u?(?:char|short|int|long|longlong)|float|double)([1234])$")
FUNCS = ("FunctionDecl", "FunctionTemplate", "CXXMethod", "CXXConstructor", "CXXConversion", "CXXDestructor")
RECORDS = ("StructDecl", "ClassDecl", "UnionDecl", "ClassTemplate", "ClassTemplatePartialSpecialization")
OPERATORS = ("operator+", "operator-", "operator*", "operator/", "operator+=", "operator-=", "operator*=", "operator/=", "operator%", "operator&", "operator|", "operator^", "operator<<", "operator>>")


def levels_of(t):
    """how many pointers (and references) deep a type is"""
    t, n = t.canonical, 0
    if t.is_reference:
        n, t = 1, t.pointee.canonical
    while True:
        if t.is_array:
            t = t.element.canonical
        elif t.is_pointer:
            t = t.pointee.canonical
            if t.is_function:
                return n
            n += 1
        else:
            return n


def src_text(unit, macro):
    m = unit.macros[macro][-1]
    return unit.src(m.file).text[m.start:m.end]


def param_levels(p):
    """an array parameter is a pointer"""
    return 1 + levels_of(p.type.canonical.element) if p.type.is_array else levels_of(p.type)


def strip(t):
    t = t.canonical
    if t.is_reference:
        t = t.pointee.canonical
    while t.is_array:
        t = t.element.canonical
    return t


def is_vector(t):
    return bool(VECTOR.match(strip(t).spelling))


def is_scalar(t):
    return 2 <= strip(t).kind <= 32 or strip(t).kind == 106


class Item:
    """a top-level piece of source: function, type, variable, macro..."""

    def __init__(self, kind, name, file, start, end, key, ns, cursor):
        self.kind, self.name, self.file, self.start, self.end = kind, name, file, start, end
        self.key, self.ns, self.cursors = key, ns, [cursor]
        self.needed = False


class Function:
    """a function as written in the source, with every variant the kernels need"""

    def __init__(self, cursor):
        self.cursor = cursor
        self.loc = cursor.location[:2]
        self.file = cursor.start[0]
        self.name = cursor.name.split("<")[0]
        self.attrs = cursor.attrs
        self.kernel = "attribute(global)" in self.attrs
        self.is_method = cursor.kind in ("CXXMethod", "CXXConstructor", "CXXConversion", "CXXDestructor") and not cursor.is_static_method
        self.is_ctor = cursor.kind == "CXXConstructor"
        self.variants = {}
        self.instances = []
        self.by_value = {}


class Variant:
    """one printed version of a function: a choice of memory spaces"""

    def __init__(self, fn, spaces, this):
        self.fn, self.spaces, self.this = fn, spaces, this
        self.edits = Edits()
        self.hidden = []            # ("builtin", name) | ("global", loc) | ("shared", loc)
        self.calls = []             # (function holding the call, offset of "(", callee variant, has arguments)
        self.literals = []
        self.double = False
        self.ret = []
        self.flags = set()
        self.diags = []
        self.in_macro = []
        self.samples = []           # cursors of the instantiations merged here

    def need(self, h):
        if h not in self.hidden:
            self.hidden.append(h)


class Unit:
    def __init__(self, path, args, diags):
        self.path = os.path.realpath(path)
        self.diags = diags
        self.strict = "--strict-double" in args
        self.guard = "--guard" in args      # count loop steps, so that no kernel can run forever
        self._barriers = {}
        args = [a for a in args if a not in ("--strict-double", "--guard")]
        self.args = args
        self.expanded = {}                  # files with some macro uses written out
        wanted = {}
        for _ in range(4):
            self._analyze(args)
            if not self._expand(wanted):
                break

    def _analyze(self, args):
        self.sources = {p: Source(p, t) for p, t in self.expanded.items()}
        self.functions, self.fields, self.conflicts = {}, {}, []
        self.contexts, self.globals, self.unique, self.in_macro = {}, {}, {}, {}
        self.kernels = []
        if hasattr(self, "_project"):
            del self._project
        tu, errors, self.includes, self.skipped = clang.parse(self.path, PARSE_ARGS + args, self.expanded)
        self.tu = tu
        # Thrust's algorithms run on the host here and may call functions written for the device only
        self.errors = [t for s, t in errors if s >= 3 and not ("reference to __device__ function" in t and any(x in f for f in self.includes for x in ("/thrust/", "/cub/")))]
        self.items, self.by_file = [], {}
        raw = []
        self._collect(tu, (), raw)
        self._build_items(raw)
        self._host_written()
        self._find_kernels()
        self._solve()

    def _expand(self, wanted):
        """Some macros hide code that has to change: a pointer cast, a call that needs an extra argument, a double
        constant. libclang cannot say where in a #define that code is, so those macros are written out where they are
        used, and the file is analysed again."""
        grew = False
        for f in self.functions.values():
            for v in f.variants.values():
                for where, name in v.in_macro:
                    if callable(where) and not where():
                        continue
                    if name in self.macros and name not in wanted.setdefault(id(f.item), (f.item, set()))[1]:
                        wanted[id(f.item)][1].add(name)
                        grew = True
        if not grew:
            return False
        by_file = {}
        for it, names in wanted.values():
            if names:
                by_file.setdefault(it.file, []).append((it, names))
        for file, uses in by_file.items():
            text = self.src(file).text
            for it, names in sorted(uses, key=lambda u: -u[0].start):
                macros = {n: Macro(self.src(m[-1].file).text[m[-1].start:m[-1].end]) for n, m in self.macros.items()}
                # a macro that uses one of these has to go as well
                names = set(names)
                while True:
                    more = {n for n, m in macros.items() if n not in names and any(t in names for t in re.findall(r"\w+", m.body)) and re.search(r"\b%s\b" % n, text[it.start:it.end])}
                    if not more:
                        break
                    names |= more
                text = text[:it.start] + expand_macros(text[it.start:it.end], macros, names) + text[it.end:]
            self.expanded[file] = text
        wanted.clear()
        return True

    # ---------------------------------------------------------------- files and items
    def src(self, path):
        if path not in self.sources:
            self.sources[path] = Source(path)
        return self.sources[path]

    def is_project(self, path):
        return bool(path) and path in self._project

    def order(self, file, off):
        k = (off,)
        while file != self.path:
            inc = self.includes.get(file)
            if not inc or not inc[0]:
                return (-1,) + k
            file, o = inc
            k = (o,) + k
        return k

    def _collect(self, cursor, ns, raw):
        if not hasattr(self, "_project"):
            self._project = {self.path}
            self._checked = {}
        for c in cursor.kids:
            f = c.start[0]
            if not f:
                continue
            if f not in self._checked:
                self._checked[f] = not c.in_system_header and not f.startswith(HERE)
                if self._checked[f]:
                    self._project.add(f)
            if not self._checked[f]:
                continue
            k = c.kind
            if k == "Namespace":
                self._collect(c, ns + (c.name if not c.name.startswith("(") else "",), raw)
            elif k in ("LinkageSpec", "UnexposedDecl"):
                self._collect(c, ns, raw)
            elif k == "macro definition":
                raw.append(("macro", c, ns))
            elif k in FUNCS:
                raw.append(("func", c, ns))
            elif k in RECORDS or k == "EnumDecl":
                raw.append(("type", c, ns))
            elif k in ("TypedefDecl", "TypeAliasDecl", "TypeAliasTemplateDecl"):
                raw.append(("type", c, ns))
            elif k == "VarDecl":
                raw.append(("var", c, ns))
            elif k in ("UsingDirective", "UsingDeclaration", "NamespaceAlias"):
                raw.append(("using", c, ns))

    def _build_items(self, raw):
        spans = []
        for kind, c, ns in raw:
            f, s, _ = c.start
            e = c.end[1]
            src = self.src(f)
            if kind == "macro":
                s = src.text.rfind("\n", 0, s) + 1
            elif kind == "func":
                if not c.is_definition or src.text[e - 1:e] != "}":
                    t = src.next(e, ";")
                    e = t.end if t else e
            else:
                t = src.next(e, ";")
                e = t.end if t else e
            spans.append((f, s, e, kind, c, ns))
        spans.sort(key=lambda x: (x[0], x[1], -x[2]))
        for f, s, e, kind, c, ns in spans:
            lst = self.by_file.setdefault(f, [])
            if lst and s < lst[-1].end and kind != "macro" and lst[-1].kind != "macro":
                lst[-1].cursors.append(c)
                if kind == "var":
                    lst[-1].kind = "var"
                continue
            it = Item(kind, c.name, f, s, e, self.order(f, s), ns, c)
            lst.append(it)
            self.items.append(it)
        self.items.sort(key=lambda i: i.key)
        self.macros = {}
        for i in self.items:
            if i.kind == "macro":
                self.macros.setdefault(i.name, []).append(i)

    def item_at(self, loc):
        for i in self.by_file.get(loc[0], ()):
            if i.start <= loc[1] < i.end and i.kind != "macro":
                return i
        return None

    def where(self, file, off):
        return (file, self.src(file).line(off)) if file else (self.path, 1)

    def explicit(self, c):
        """template <> void f<int>(...) {...}: written out, not generated from the template"""
        f, s, _ = c.start
        return not c.template.null and bool(re.match(r"template\s*<\s*>", self.src(f).text[s:s + 40]))

    def pattern(self, c):
        """the source a function was generated from"""
        if c.template.null or self.explicit(c):
            return c
        t = c.template
        return t if t.definition.null else t.definition

    def _host_written(self):
        """__constant__ variables the host fills in, as opposed to fixed tables"""
        self.written = set()
        for f in self._project:
            for m in re.finditer(r"\b(?:cudaMemcpyToSymbol|cudaGetSymbolAddress|cudaMemcpyFromSymbol)(?:Async)?\s*\(([^;]*)", self.src(f).text):
                self.written.update(re.findall(r"\b[A-Za-z_]\w*", m.group(1)))

    # ---------------------------------------------------------------- kernels
    def _find_kernels(self):
        """plain kernels, plus each instantiation of a kernel template that some launch asks for"""
        found, seen, queue = {}, set(), []
        for i in self.items:
            if i.kind != "func":
                continue
            for c in i.cursors:
                if c.kind == "FunctionTemplate" or not c.is_definition:
                    continue
                if "attribute(global)" in c.attrs:
                    found[c.usr] = c
                queue.append(c)
            # explicit instantiations and class templates are reached from their uses
        for i in self.items:
            if i.kind in ("type", "var"):
                queue.extend(i.cursors)
        while queue:
            c = queue.pop()
            for x in c.walk():
                if x.kind not in ("DeclRefExpr", "MemberRefExpr", "CallExpr", "OverloadedDeclRef"):
                    continue
                r = x.referenced
                if r.null or r.kind not in FUNCS:
                    continue
                d = r.definition
                if d.null or not self.is_project(d.location[0]):
                    continue
                u = d.usr
                if u in seen:
                    continue
                seen.add(u)
                if "attribute(global)" in d.attrs:
                    if d.kind != "FunctionTemplate":
                        found[u] = d
                elif not d.template.null or d.parent.kind != "TranslationUnit":
                    queue.append(d)
        for u, c in found.items():
            self.kernels.append(c)
        self.kernels.sort(key=lambda c: (self.order(*c.start[:2]), c.usr))

    def function(self, cursor):
        loc = cursor.location[:2]
        fn = self.functions.get(loc)
        if fn is None:
            fn = self.functions[loc] = Function(cursor)
            fn.item = self.item_at(loc)
        if all(i.usr != cursor.usr for i in fn.instances):
            fn.instances.append(cursor)
        return fn

    # ---------------------------------------------------------------- the analysis
    def _solve(self):
        for _ in range(8):
            self.contexts, self.conflicts, self.changed = {}, [], False
            for f in self.functions.values():
                f.variants = {}
            self.roots = []
            for k in self.kernels:
                spaces = tuple(("device",) * param_levels(p) for p in k.args)
                self.roots.append(self.analyze(k, spaces, None))
            if not self.changed:
                blank = [lv for lv in self.fields.values() if None in lv]
                if not blank:
                    break
                for lv in blank:                # never assigned on the GPU, so the host filled it in
                    lv[:] = [x or "device" for x in lv]
        # what each variant needs from its kernel, through calls
        for _ in range(50):
            grew = False
            for f in self.functions.values():
                for v in f.variants.values():
                    for _o, _p, callee, _a in v.calls:
                        for h in callee.variant.hidden:
                            if h not in v.hidden:
                                v.hidden.append(h)
                                grew = True
                        for x in ("warp", "texture"):
                            if x in callee.variant.flags and x not in v.flags:
                                v.flags.add(x)
                                grew = True
            if not grew:
                break
        self.reached = []
        seen = set()
        stack = [r.variant for r in self.roots]
        while stack:
            v = stack.pop()
            if id(v) in seen:
                continue
            seen.add(id(v))
            self.reached.append(v)
            stack.extend(c.variant for _o, _p, c, _a in v.calls)
        for f in self.functions.values():
            f.variants = {k: v for k, v in f.variants.items() if id(v) in seen}

    def analyze(self, cursor, spaces, this):
        key = (cursor.usr, spaces, this)
        cx = self.contexts.get(key)
        if cx is None:
            fn = self.function(cursor)
            vkey = (spaces, this)
            if vkey not in fn.variants:
                fn.variants[vkey] = Variant(fn, spaces, this)
            cx = self.contexts[key] = Flow(self, fn, fn.variants[vkey], cursor, spaces, this)
            cx.run()
        return cx

    def has_barrier(self, cursor):
        """does this code, or anything it calls, wait for the rest of the block?"""
        for x in cursor.walk():
            if x.kind != "CallExpr":
                continue
            r = x.referenced
            if r.null:
                continue
            name = r.name.split("<")[0]
            if name in VOTES or name == "__syncthreads" or (not self.is_project(r.location[0]) and (name == "sync" or r.parent.name.split("<")[0] in ("BlockReduce", "BlockScan"))):
                return True
            d = r.definition
            if not d.null and self.is_project(d.location[0]):
                u = d.usr
                if u not in self._barriers:
                    self._barriers[u] = False           # also ends the search in recursive code
                    self._barriers[u] = self.has_barrier(d)
                if self._barriers[u]:
                    return True
        return False

    def field(self, cursor):
        loc = cursor.location[:2]
        if loc not in self.fields:
            self.fields[loc] = [None] * levels_of(cursor.type)
        return self.fields[loc]

    def by_value(self, fn, i, p):
        """small const references become plain values: simpler code and no memory space to choose"""
        if i in fn.by_value:
            return fn.by_value[i]
        t = p.type.canonical
        ok = t.kind == 103 and t.pointee.const and not t.pointee.is_array and 0 < t.pointee.size <= 256
        fn.by_value[i] = ok
        return ok


ASSIGN_KINDS = ("BinaryOperator", "CompoundAssignOperator")


class Flow:
    """one function, one instantiation, one combination of memory spaces"""

    def __init__(self, unit, fn, variant, cursor, spaces, this):
        self.unit, self.fn, self.variant, self.cursor, self.this = unit, fn, variant, cursor, this
        self.vars, self.shared, self.params = {}, {}, {}
        self.ret = [None] * levels_of(cursor.result) if cursor.kind != "CXXConstructor" else []
        self.ret_ref = cursor.kind != "CXXConstructor" and cursor.result.is_reference
        self.ret_locs, self.int_double, self.callee = [], [], None
        self.running = False
        for i, p in enumerate(cursor.args):
            lv = list(spaces[i])
            byval = not fn.kernel and unit.by_value(fn, i, p)
            self.params[p.location[:2]] = (i, p, byval)
            self.vars[p.location[:2]] = lv
        variant.samples.append(cursor)

    # -------------------------------------------------- plumbing
    def run(self):
        self.running = True
        for settled in (False, True):
            self.settled = settled
            for _ in range(8):
                self.changed = False
                self.edits, self.calls, self.literals, self.diags = Edits(), [], [], []
                self.hidden, self.flags, self.double, self.in_macro, self.unused = [], set(), False, [], set()
                self.ret_locs, self.int_double = [], []
                self.local_guard, self.in_lambda, self.guarded_lambda = False, False, False
                for p in self.cursor.args:
                    self._note_type(p.type)
                if self.cursor.kind != "CXXConstructor":
                    self._note_type(self.cursor.result)
                for k in self.cursor.kids:
                    if k.kind in ("CompoundStmt", "CXXTryStmt") or (self.fn.is_ctor and k.kind not in ("ParmDecl",) and not k.kind.startswith("attribute")):
                        self.ev(k)
                self._ctor_fields()
                self._guard_declarations()
                if not self.changed:
                    break
        self.running = False
        v = self.variant
        v.edits = v.edits.merged(self.edits)
        have = {(p, id(c.variant)) for _f, p, c, _a in v.calls}
        v.calls += [x for x in self.calls if x[1] is None or (x[1], id(x[2].variant)) not in have]
        v.literals += self.literals
        v.diags += self.diags
        v.double |= self.double or (self.unit.strict and bool(self.literals))
        if self.int_double and self.literals and not v.double:
            f, _o, line = self.int_double[0].start
            v.diags.append(("C2M010", (f or self.fn.file, line), self.fn.name))
        v.flags |= self.flags
        v.ret = self.ret
        v.ret_by_value = self.ret_ref and self.cursor.result.canonical.pointee.const and (self.ret[0] in (None, "thread"))
        for h in self.hidden:
            v.need(h)
        v.in_macro += self.in_macro

    def diag(self, code, cursor, detail):
        f, off, line = cursor.start
        self.diags.append((code, (f or self.fn.file, line), detail))

    def edit(self, file, start, end, text):
        self.edits.replace(start, end, text)

    def macro_at(self, f, o):
        """the macro whose use starts here, if any"""
        if not self.unit.is_project(f):
            return None
        t = self.unit.src(f).next(o)
        return t.text if t and t.start == o and t.kind == "ident" and t.text in self.unit.macros else None

    def spot(self, cursor):
        f, o, _ = cursor.start
        return f, o

    def flow(self, target, source, cursor):
        for i in range(min(len(target), len(source))):
            if source[i] is None or target[i] == source[i]:
                continue
            if target[i] is None:
                target[i] = source[i]
                self.changed = True
                if any(target is x for x in self.unit.fields.values()):
                    self.unit.changed = True
            elif self.settled:
                self.diag("C2M103", cursor, "%s memory and %s memory" % (target[i], source[i]))

    def _note_type(self, t):
        t = strip(t)
        while t.is_pointer:
            t = strip(t.pointee)
        if re.match(r"(?:const |volatile )*double[234]?$", t.spelling):
            self.double = True

    # -------------------------------------------------- writing memory spaces into declarations
    def place(self, file, start, stop, levels, array=False):
        """put address spaces around the stars written between start and stop"""
        src = self.unit.src(file)
        depth, stars = 0, []
        for t in src.between(start, stop):
            if t.text == "<":
                depth += 1
            elif t.text == ">":
                depth -= 1
            elif t.text in ("*", "&", "&&") and depth <= 0:
                stars.append(t)
        m = len(stars) + (1 if array else 0)
        if not m or not levels or any(t.text in ("__shared__", "__constant__") for t in src.between(start, stop)):
            return False
        lv = [(levels[i] if i < len(levels) else None) or "device" for i in range(m)]
        hidden = self.macro_at(file, start)
        if hidden and not self._is_attribute_macro(hidden) and Macro(src_text(self.unit, hidden)).params is not None:
            self.in_macro.append((True, hidden))
            return False
        first = start
        for t in src.between(start, stop):
            if t.text in ("static", "inline", "register", "constexpr", "extern", "typename"):
                first = t.end
                while src.text[first:first + 1] in " \t\n":
                    first += 1
                continue
            break
        # Metal refuses `device T* device*` in buffers, so a pointer kept in memory the host can see is wrapped
        wrap = [m - 2 - i >= 0 and lv[m - 2 - i] in ("device", "constant") for i in range(len(stars))]
        self.edit(file, first, first, "".join("%s c2m::ptr<" % lv[m - 2 - i] for i in reversed(range(len(stars))) if wrap[i]) + lv[m - 1] + " ")
        for i, t in enumerate(stars):
            if m - 2 - i >= 0:
                self.edit(file, t.end, t.end, ">" if wrap[i] else " %s " % lv[m - 2 - i])
        return True

    def header(self, cursor):
        """edits for a signature; used for the definition and again for each separate declaration"""
        f = cursor.start[0]
        src = self.unit.src(f)
        for i, p in enumerate(cursor.params):
            loc = p.location[1] if p.name else p.end[1]
            s, e = p.start[1], p.end[1]
            if self.fn.by_value.get(i) and not self.fn.kernel:
                amp = [t for t in src.between(s, loc) if t.text == "&"]
                if amp:
                    self.edit(f, amp[-1].start, amp[-1].end, "")
                lv = self.variant.spaces[i][1:]
            else:
                lv = self.variant.spaces[i]
            if lv:
                arr = src.next(loc + len(p.name))
                self.place(f, s, loc, list(lv), bool(arr and arr.text == "[" and arr.start < e))
        name = cursor.location[1]
        s = self.type_start(cursor)
        if cursor.kind not in ("CXXConstructor", "CXXConversion") and self.variant.ret:
            if getattr(self.variant, "ret_by_value", False):
                amp = [t for t in src.between(s, name) if t.text == "&"]
                if amp:
                    self.edit(f, amp[-1].start, amp[-1].end, "")
                if self.variant.ret[1:]:
                    self.place(f, s, name, self.variant.ret[1:])
            else:
                self.place(f, s, name, self.variant.ret)

    def type_start(self, cursor):
        """first token of the return type"""
        f, s, _ = cursor.start
        src = self.unit.src(f)
        name = cursor.location[1]
        i = src.index_at(s)
        toks = src.tokens
        while toks[i].start < name:
            t = toks[i].text
            if toks[i].kind == "comment" or t in ("static", "inline", "constexpr", "extern", "friend", "virtual", "explicit", "__inline__", "__forceinline__", "__noinline__") or t.startswith("__device") or t.startswith("__host") or t.startswith("__global"):
                i += 1
            elif t == "template":
                depth = 0
                i += 1
                while True:
                    if toks[i].text == "<":
                        depth += 1
                    elif toks[i].text in (">", ">>>"):
                        depth -= 1 if toks[i].text == ">" else 3
                    i += 1
                    if depth <= 0:
                        break
            elif t in self.unit.macros and self._is_attribute_macro(t):
                i += 1
            else:
                return toks[i].start
        return name

    def _is_attribute_macro(self, name):
        m = self.unit.macros[name][-1]
        text = self.unit.src(m.file).text[m.start:m.end]
        return bool(re.search(r"__(device|host|forceinline|global|inline)__|\binline\b|\bstatic\b", text)) or len(text.split()) == 2

    # -------------------------------------------------- expressions: returns (space it is stored in, spaces of its pointers)
    def ev(self, e):
        fn = getattr(self, "_" + e.kind, None)
        if fn:
            return fn(e)
        return self._children(e)

    def _children(self, e):
        out = (None, [])
        kids = e.kids
        if e.kind.endswith("Stmt") and e.kind != "ReturnStmt":
            # calls that stand alone as a statement: their result is not used
            skip = {"IfStmt": 1, "WhileStmt": 1, "SwitchStmt": 1, "ForStmt": len(kids) - 1}.get(e.kind, 0)
            for k in kids[skip:] if e.kind != "DoStmt" else kids[:1]:
                c = self._peel(k)
                if c.kind == "CallExpr":
                    self.unused.add(c.start[:2])
        for k in kids:
            out = self.ev(k)
        return out

    def _loop(self, e):
        out = self._children(e)
        if not self.unit.guard:
            return out
        body = e.kids[0] if e.kind == "DoStmt" else e.kids[-1]
        (f, s, _), end = body.start, body.end[1]
        macro = self.macro_at(f, e.start[1]) or self.macro_at(f, s)
        if macro:
            self.in_macro.append((True, macro))
            return out
        src = self.unit.src(f)
        local = self.fn.is_ctor or self.fn.name.startswith("operator") or self.in_lambda
        if not local:
            self._hidden(("extra", "guard"))
        elif self.in_lambda:
            self.guarded_lambda = True
        else:
            self.local_guard = True
        # every thread goes round a loop with a barrier equally often, so counting rounds stops them all together
        check = "if (c2m_guard.%s()) break;" % ("round" if self.unit.has_barrier(body) else "stop")
        if src.text[s] == "{":
            self.edits.insert(s + 1, " " + check, first=True)
        else:
            if src.text[end - 1] not in ";}":
                end = src.next(end, ";").end
            self.edits.insert(s, "{ %s " % check, first=True)
            self.edits.insert(end, " }")
        return out

    _ForStmt = _WhileStmt = _DoStmt = _CXXForRangeStmt = _loop

    def _guard_declarations(self):
        """constructors and operators cannot take an extra argument, so they count for themselves"""
        body = next((k for k in self.cursor.kids if k.kind == "CompoundStmt"), None)
        if self.local_guard and body is not None:
            self.edits.insert(body.start[1] + 1, " c2m::guard c2m_guard = {nullptr, 0, 0};", first=True)

    def rvalue(self, e):
        """evaluate, turning an array into a pointer to its first element"""
        loc, lv = self.ev(e)
        if e.type.is_array:
            k = e
            while k.kind == "UnexposedExpr" and k.kids:
                k = k.kids[-1]
                if k.type.is_pointer:       # libclang shows an argument for `float x[]` with the type as written
                    return list(lv)
            return [loc] + list(lv)
        return list(lv)

    def _through(self, e):
        if not e.kids:
            return (None, [])
        if e.kind == "UnexposedExpr" and e.type.canonical.spelling == "double":
            k = self._peel(e.kids[-1])
            if 4 <= k.type.canonical.kind <= 20 and k.type.canonical.size >= 4 and k.kind not in ("IntegerLiteral", "UnaryOperator", "CStyleCastExpr"):
                self.int_double.append(e)
        for k in e.kids[:-1]:
            self.ev(k)
        k = e.kids[-1]
        loc, lv = self.ev(k)
        if k.type.is_array and e.type.is_pointer:
            return (None, [loc] + list(lv))
        return (loc, lv)

    _UnexposedExpr = _ParenExpr = _ExprWithCleanups = _through

    def _literal(self, e):
        return (None, [])

    _IntegerLiteral = _CharacterLiteral = _CXXBoolLiteralExpr = _literal

    def _CXXNullPtrLiteralExpr(self, e):
        return (None, [])

    def _StringLiteral(self, e):
        return ("constant", [])

    def _FloatingLiteral(self, e):
        if e.type.canonical.spelling == "double":
            f, o = self.spot(e)
            self.literals.append((e, f, o))
            if self.macro_at(f, o):
                v = self.variant
                self.in_macro.append((lambda: v.double, self.macro_at(f, o)))
        return (None, [])

    def _CXXThisExpr(self, e):
        return (None, [self.this])

    def _DeclStmt(self, e):
        vs = [k for k in e.kids if k.kind == "VarDecl"]
        for k in e.kids:
            if k.kind != "VarDecl":
                if k.kind in RECORDS:
                    continue
                self.ev(k)
        infos = []
        for v in vs:
            infos.append(self._var(v))
        if not vs:
            return (None, [])
        f, start = vs[0].start[:2]
        src = self.unit.src(f) if self.unit.is_project(f) else None
        if not src:
            return (None, [])
        lines = [(v, lv) for v, lv in zip(vs, infos)]

        def stars(v, lo):
            return [t for t in src.between(lo, v.location[1]) if t.text in ("*", "&", "&&")]
        if len(vs) == 1:
            v, lv = lines[0]
            if lv:
                self.place(f, start, v.location[1], lv)
            return (None, [])
        # several variables in one statement: pointers in different memory, or mixed with plain values, need splitting
        commas = []
        for a, b in zip(vs, vs[1:]):
            t = src.next(a.end[1], ",")
            commas.append(t)
        first_name = vs[0].location[1]
        head = [t for t in src.between(start, first_name)]
        base_end, depth = first_name, 0
        for t in head:
            depth += (t.text == "<") - (t.text == ">")
            if t.text in ("*", "&", "&&", "(") and depth <= 0:
                base_end = t.start
                break
        base = src.text[start:base_end].strip()
        want = []
        for i, (v, lv) in enumerate(lines):
            n = len(stars(v, base_end if i == 0 else commas[i - 1].end))
            want.append((lv[n - 1] or "device") if n and len(lv) >= n else None)
        if len(set(want)) == 1:
            if want[0]:
                self.edit(f, start, start, want[0] + " ")
            return (None, [])
        if want[0]:
            self.edit(f, start, start, want[0] + " ")
        for i, t in enumerate(commas):
            self.edit(f, t.start, t.end, "; " + ((want[i + 1] + " ") if want[i + 1] else "") + self.unit.retoken(base))
        return (None, [])

    def _var(self, v):
        loc = v.location[:2]
        t = v.type
        attrs = v.attrs
        lv = self.vars.setdefault(loc, [None] * levels_of(t))
        self._note_type(t)
        if "attribute(shared)" in attrs:
            self.shared[loc] = v
            if not self.fn.kernel or self._nested(v) or t.canonical.kind == 114:
                self._hidden(("shared", loc), v)
                # the declaration moves to the top of the kernel
                f, s, _ = v.start
                end = self.unit.src(f).next(v.end[1], ";")
                self.edit(f, s, end.end if end else v.end[1], "")
            elif v.is_static:
                f, s, _ = v.start
                tok = self.unit.src(f).next(s, "static")
                if tok and tok.start < v.location[1]:
                    self.edit(f, tok.start, tok.end, "")
            for k in v.kids:
                if not k.kind.startswith("attribute"):
                    self.ev(k)
            return []
        if v.is_static:
            f, s, _ = v.start
            tok = self.unit.src(f).next(s, "static")
            if t.const or (t.is_array and t.element.canonical.const):
                if tok and tok.start < v.location[1]:
                    end = tok.end
                    while self.unit.src(f).text[end:end + 1] in " \t":
                        end += 1
                    self.edit(f, tok.start, end, "")
            else:
                self.diag("C2M109", v, "static %s" % v.name)
        kids = [k for k in v.kids if not k.kind.startswith("attribute") and k.kind not in ("TypeRef", "TemplateRef", "NamespaceRef")]
        init = None
        for k in kids:
            if k is kids[-1] and (not t.is_array or k.kind in ("InitListExpr", "StringLiteral", "CallExpr")):
                init = k
            else:
                self.ev(k)
        if init is not None:
            if t.is_reference:
                sp, il = self.ev(init)
                self.flow(lv, [sp or ("thread" if self.settled else None)] + list(il), v)
            elif t.is_array and init.kind == "InitListExpr":
                for x in init.kids:
                    self.flow(lv, self.rvalue(x), v)
            else:
                self.flow(lv, self.rvalue(init), v)
        return lv

    def _nested(self, v):
        """is this declaration inside an inner block of the kernel?"""
        body = [k for k in self.cursor.kids if k.kind == "CompoundStmt"]
        for s in (body[0].kids if body else []):
            if s.kind == "DeclStmt" and s.start[1] <= v.start[1] < s.end[1]:
                return False
        return True

    def _hidden(self, h, cursor=None):
        if h not in self.hidden:
            self.hidden.append(h)
        if h[0] not in ("builtin", "extra"):
            self.unit.globals[h[1]] = cursor
            if h[1] not in self.unit.unique:
                taken, n, k = set(self.unit.unique.values()), cursor.name, 2
                while n in taken:
                    n = "%s_%d" % (cursor.name, k)
                    k += 1
                self.unit.unique[h[1]] = n

    def _DeclRefExpr(self, e):
        r = e.referenced
        loc = r.location[:2]
        if loc in self.vars:
            lv = self.vars[loc]
            if loc in self.shared:
                self._unique(e, loc, r.name)
                return ("threadgroup", lv)
            if loc in self.params and e.type.is_array:
                return (lv[0], lv[1:])
            if r.type.is_reference:
                if loc in self.params and self.params[loc][2]:
                    return ("thread", lv[1:])
                return (lv[0], lv[1:])
            return ("thread", lv)
        if r.kind in FUNCS:
            if e.start[:2] != self.callee and self.unit.is_project(loc[0]) and r.kind != "CXXMethod":
                self.diag("C2M119", e, r.name)
            self._rename(e, r)
            return (None, [])
        if r.kind != "VarDecl":
            return (None, [])
        name = r.name
        if name in BUILTIN_VARS and not self.unit.is_project(loc[0]):
            self._hidden(("builtin", name))
            return ("thread", [])
        if not self.unit.is_project(loc[0]):
            return (None, [])
        return self._global(r, e)

    def _unique(self, e, loc, name):
        """two functions may each have a __shared__ variable called tmp; as kernel-level names they must differ"""
        new = self.unit.unique.get(loc)
        if new and new != name and not self.unit.is_project(None):
            f, o = e.location[:2]
            if self.unit.is_project(f) and self.unit.src(f).text[o:o + len(name)] == name:
                self.edit(f, o, o + len(name), new)
            elif self.macro_at(f, o):
                self.in_macro.append((True, self.macro_at(f, o)))

    def _global(self, r, e):
        out = self._global_space(r, e)
        self._unique(e, r.location[:2], r.name)
        return out

    def _global_space(self, r, e):
        loc, attrs = r.location[:2], r.attrs
        n = levels_of(r.type)
        self._note_type(r.type)
        if "attribute(shared)" in attrs:
            self._hidden(("shared", loc), r)
            return ("threadgroup", ["device"] * n)
        if "attribute(constant)" in attrs:
            d = r.definition if not r.definition.null else r
            fixed = d.name not in self.unit.written and self.unit_has_init(d)
            if not fixed:
                self._hidden(("global", loc), r)
            return ("constant", ["device"] * n)
        if "attribute(device)" in attrs or "attribute(managed)" in attrs:
            if r.type.const or (r.type.is_array and r.type.element.canonical.const):
                return ("constant", ["device"] * n)
            self._hidden(("global", loc), r)
            return ("device", ["device"] * n)
        return ("constant", ["constant"] * n)

    def unit_has_init(self, v):
        f = v.start[0]
        return any(t.text in ("=", "{") for t in self.unit.src(f).between(v.location[1], v.end[1]))

    def _MemberRefExpr(self, e):
        r = e.referenced
        kids = [k for k in e.kids if k.kind not in ("TypeRef", "TemplateRef", "NamespaceRef")]
        if kids:
            k = kids[0]
            loc, lv = self.ev(k)
            if k.type.is_pointer:
                base = lv[0] if lv else None
            else:
                base = loc
        else:
            base = self.this
        if r.kind == "VarDecl":
            return self._global(r, e) if self.unit.is_project(r.location[0]) else (None, [])
        if r.kind != "FieldDecl":
            return (base, [])
        if not self.unit.is_project(r.location[0]):
            return (base, [])
        self._note_type(r.type)
        fl = self.unit.field(r)
        if r.type.is_reference:
            return (fl[0], fl[1:])
        return (base, fl)

    def _ArraySubscriptExpr(self, e):
        a, b = e.kids[0], e.kids[-1]
        if not (a.type.is_pointer or a.type.is_array):
            a, b = b, a
        lv = self.rvalue(a)
        self.ev(b)
        return (lv[0], lv[1:]) if lv else (None, [])

    def _UnaryOperator(self, e):
        op, k = e.unary_op, e.kids[0]
        if op == "*":
            lv = self.rvalue(k)
            return (lv[0], lv[1:]) if lv else (None, [])
        loc, lv = self.ev(k)
        if op == "&":
            if k.type.is_function:
                return (None, [])
            m = self._peel(k)
            if m.kind == "MemberRefExpr" and m.kids and is_vector(self._base_type(m)):
                self._vector_address(e, m, loc)
            if op == "&" and (k.type.is_array):
                return (None, [loc] + list(lv))
            return (None, [loc] + list(lv))
        if op in ("++", "--", "post++", "post--"):
            return (loc, lv)
        return (None, [])

    def _peel(self, e):
        while e.kind in ("ParenExpr", "UnexposedExpr") and len(e.kids) == 1:
            e = e.kids[0]
        return e

    def _base_type(self, m):
        t = m.kids[0].type.canonical
        return t.pointee if t.is_pointer else t

    def _vector_address(self, e, m, loc):
        """&v.x -> ((device float*)&v + 0): Metal has no address of a vector component"""
        base = m.kids[0]
        t = strip(self._base_type(m))
        elem = VECTOR.match(t.spelling).group(1)
        elem = {"uchar": "uchar", "ushort": "ushort", "uint": "uint", "longlong": "long", "ulonglong": "ulong"}.get(elem, elem)
        i = "xyzw".index(m.name) if m.name in "xyzw" else 0
        f, s = self.spot(e)
        if not self.unit.is_project(f):
            return
        src = self.unit.src(f)
        amp = src.next(s)
        dot = src.next(base.end[1])
        end = m.end[1]
        if self.macro_at(f, s):
            self.in_macro.append((True, self.macro_at(f, s)))
            return
        if not dot or dot.text not in (".", "->") or not amp or amp.text != "&":
            self.diag("C2M111", e, "address of a vector component")
            return
        arrow = dot.text == "->"
        self.edit(f, amp.start, amp.end, "((%s %s*)%s" % (loc or "thread", elem, "" if arrow else "&"))
        self.edit(f, dot.start, end, (" + %d)" % i) if i else ")")

    def _BinaryOperator(self, e):
        op = e.binary_op
        a, b = e.kids[0], e.kids[-1]
        if op == "=":
            loc, lv = self.ev(a)
            r = self.rvalue(b)
            if a.type.is_pointer:
                self.flow(lv, r, e)
            return (loc, lv)
        if op == ",":
            self.ev(a)
            return self.ev(b)
        la, lb = self.rvalue(a), self.rvalue(b)
        if e.type.is_pointer:
            return (None, la if a.type.is_pointer or a.type.is_array else lb)
        return (None, [])

    def _CompoundAssignOperator(self, e):
        r = self.ev(e.kids[0])
        self.ev(e.kids[-1])
        return r

    def _ConditionalOperator(self, e):
        self.ev(e.kids[0])
        a, b = e.kids[1], e.kids[2]
        (la, va), (lb, vb) = self.ev(a), self.ev(b)
        if a.type.is_array and e.type.is_pointer:
            va, la = [la] + list(va), None
        if b.type.is_array and e.type.is_pointer:
            vb, lb = [lb] + list(vb), None
        out = []
        for i in range(max(len(va), len(vb))):
            x, y = va[i] if i < len(va) else None, vb[i] if i < len(vb) else None
            if x and y and x != y and self.settled:
                self.diag("C2M103", e, "%s memory or %s memory, depending on a condition" % (x, y))
            out.append(x or y)
        return (la or lb, out)

    def _InitListExpr(self, e):
        t = e.type.canonical
        if t.is_record and self.unit.is_project(t.decl.location[0]):
            d = t.decl.definition if not t.decl.definition.null else t.decl
            fields = [k for k in d.kids if k.kind == "FieldDecl"]
            for fc, k in zip(fields, e.kids):
                self.flow(self.unit.field(fc), self.rvalue(k), e)
            for k in e.kids[len(fields):]:
                self.ev(k)
            return (None, [])
        out = []
        for k in e.kids:
            out = self.rvalue(k) or out
        return (None, out)

    def _cast(self, e):
        t = e.type
        n = levels_of(t)
        kids = [k for k in e.kids if k.kind not in ("TypeRef", "TemplateRef", "NamespaceRef")]
        self._note_type(t)
        if not kids:
            return (None, [None] * n)
        k = kids[-1]
        loc, lv = self.ev(k)
        if k.type.is_array:
            lv = [loc] + list(lv)
        if t.is_reference:
            lv = [loc] + list(lv)
        if not n:
            return (None, [])
        out = [(lv[i] if i < len(lv) else None) for i in range(n)]
        if not lv and self._peel(k).kind not in ("IntegerLiteral", "CXXNullPtrLiteralExpr"):
            out[0] = out[0] or "device"            # an integer turned into a pointer can only have come from device memory
        f, s = self.spot(e)
        if self.unit.is_project(f):
            src = self.unit.src(f)
            if e.kind == "CStyleCastExpr":
                o = src.next(s)
                if o and o.text == "(" and o.start == s and not (n and self.macro_at(f, s)):
                    self.place(f, o.end, src.match(o.start) - 1, out)
                elif n:
                    self.in_macro.append((True, o.text if o else ""))
            elif n and not src.text.startswith(("reinterpret_cast", "static_cast", "const_cast"), s):
                self.in_macro.append((True, src.next(s).text))
            elif e.kind != "CXXFunctionalCastExpr":
                o = src.next(s, "<")
                close = src.next(k.start[1], "(") if o else None
                end = None
                if o:
                    depth = 0
                    for tok in src.between(o.start, len(src.text)):
                        depth += (tok.text == "<") - (tok.text == ">")
                        if depth == 0:
                            end = tok.start
                            break
                if end:
                    self.place(f, o.end, end, out)
        if t.is_reference:
            return (out[0], out[1:])
        return (None, out)

    _CStyleCastExpr = _CXXReinterpretCastExpr = _CXXStaticCastExpr = _CXXConstCastExpr = _cast

    def _CXXFunctionalCastExpr(self, e):
        self._note_type(e.type)
        return self._through(e)

    def _ReturnStmt(self, e):
        if not e.kids:
            return (None, [])
        k = e.kids[-1]
        if self.ret_ref:
            loc, lv = self.ev(k)
            self.flow(self.ret, [loc or ("thread" if self.settled else None)] + list(lv), e)
        else:
            self.flow(self.ret, self.rvalue(k), e)
        return (None, [])

    def _LambdaExpr(self, e):
        before, self.in_lambda, self.guarded_lambda = (self.in_lambda, self.guarded_lambda), True, False
        out = self._lambda(e)
        if self.guarded_lambda:
            body = next(k for k in e.kids if k.kind == "CompoundStmt")
            self.edits.insert(body.start[1] + 1, " c2m::guard c2m_guard = {nullptr, 0, 0};", first=True)
        self.in_lambda, self.guarded_lambda = before
        return out

    def _lambda(self, e):
        for k in e.kids:
            if k.kind == "ParmDecl":
                lv = self.vars.setdefault(k.location[:2], [None] * levels_of(k.type))
                if lv and k.start[0]:
                    self.place(k.start[0], k.start[1], k.location[1], lv)
            else:
                self.ev(k)
        return (None, [])

    def _GotoStmt(self, e):
        self.diag("C2M101", e, "goto")
        return (None, [])

    def _AsmStmt(self, e):
        self.diag("C2M106", e, "asm")
        return (None, [])

    _MSAsmStmt = _GCCAsmStmt = _AsmStmt

    def _CXXNewExpr(self, e):
        self.diag("C2M105", e, "new")
        return (None, ["device"] * levels_of(e.type))

    def _CXXDeleteExpr(self, e):
        self.diag("C2M105", e, "delete")
        return (None, [])

    def _UnexposedAttr(self, e):
        return (None, [])

    def _ctor_fields(self):
        """View(float* p) : data(p) {}"""
        if not self.fn.is_ctor:
            return
        ks = self.cursor.kids
        for a, b in zip(ks, ks[1:]):
            if a.kind == "MemberRef" and a.referenced.kind == "FieldDecl" and self.unit.is_project(a.referenced.location[0]):
                r = a.referenced
                if levels_of(r.type):
                    self.flow(self.unit.field(r), self.rvalue(b), b)

    # -------------------------------------------------- calls
    def _rename(self, e, r):
        d = r.definition if not r.definition.null else r
        if not self.unit.is_project(d.location[0]) or d.kind in ("CXXMethod", "CXXConstructor", "CXXConversion"):
            return
        new = self.unit.renamed(d)
        if new:
            f, o = e.location[:2]
            src = self.unit.src(f) if self.unit.is_project(f) else None
            old = d.name.split("<")[0]
            if src and src.text[o:o + len(old)] == old:
                self.edit(f, o, o + len(old), new)
            elif self.macro_at(f, o):
                self.in_macro.append((True, self.macro_at(f, o)))

    def _CallExpr(self, e):
        r = e.referenced
        args = e.args
        if r.null or r.kind not in FUNCS:
            for k in e.kids:
                self.ev(k)
            return (None, [None] * levels_of(e.type))
        d = r.definition
        name = r.name.split("<")[0]
        project = self.unit.is_project((d if not d.null else r).location[0])
        if not project:
            return self._library_call(e, r, name, args)
        if d.null or (not any(k.kind == "CompoundStmt" for k in d.kids)):
            for a in args:
                self.ev(a)
            if d.null and r.kind != "CXXConstructor":
                self.diag("C2M112", e, "%s is declared here but defined in another file" % name)
            return (None, [None] * levels_of(e.type))
        if "attribute(global)" in d.attrs:
            self.diag("C2M107", e, "launch of %s" % name)
            return (None, [])
        if name.startswith("operator") and r.kind == "FunctionDecl":
            ps = d.args
            if ps and all(is_vector(p.type) or is_scalar(p.type) for p in ps):
                return self._vector_operator(e, d, name, args)
        if d.is_virtual:
            self.diag("C2M102", e, name)
        # the object a method is called on
        this, head = None, (e.kids[0] if e.kids else None)
        method = d.kind in ("CXXMethod", "CXXConversion") and not d.is_static_method
        if method:
            if name.startswith("operator") and (len(args) == len(d.args) + 1):
                obj, args = args[0], args[1:]
                loc, lv = self.ev(obj)
                this = loc
            else:
                m = self._peel(head) if head is not None else None
                if m is not None and m.kind == "MemberRefExpr":
                    this = self._MemberRefExpr(m)[0]
                elif head is not None:
                    this = self.ev(head)[0]
            this = this or "thread"
        elif d.kind == "CXXConstructor":
            this = "thread"
        elif head is not None and head not in args:
            self.callee = self._peel(head).start[:2]
            self.ev(head)
        fn = self.unit.function(d)
        params = d.args
        for p in params:
            self._note_type(p.type)             # helper(0.1) must hand over all the digits if helper takes a double
        spaces, ready = [], True
        for i, p in enumerate(params):
            n = param_levels(p)
            if i >= len(args):
                spaces.append(("thread",) * n)
                continue
            a = args[i]
            if p.type.is_reference:
                loc, lv = self.ev(a)
                got = [loc or ("thread" if self.settled else None)] + list(lv)
                if self.unit.by_value(fn, i, p):
                    got[0] = "thread"
                elif self.settled and not p.type.canonical.pointee.const:
                    m = self._peel(a)
                    if m.kind == "MemberRefExpr" and m.kids and is_vector(self._base_type(m)):
                        self.diag("C2M113", a, "%s(...)" % name)
            else:
                got = self.rvalue(a)
            got = [(got[j] if j < len(got) else None) for j in range(n)]
            if None in got:
                if not self.settled:
                    ready = False
                got = [g or "device" for g in got]
            spaces.append(tuple(got))
        for a in args[len(params):]:
            self.ev(a)
        self._note_type(e.type)
        nret = levels_of(e.type) + (1 if d.kind != "CXXConstructor" and d.result.is_reference else 0)
        if not ready:
            return (None, [None] * nret)
        cx = self.unit.analyze(d, tuple(spaces), this)
        if cx.running:
            self.diag("C2M118", e, name)
        paren = None
        f, s = self.spot(e)
        if self.unit.is_project(f):
            src = self.unit.src(f)
            at = head.start[1] if head is not None and d.kind != "CXXConstructor" else s
            h = self._peel(head) if head is not None else None
            if h is not None and h.kind in ("DeclRefExpr", "MemberRefExpr"):
                at = h.location[1] + len(name)
                if src.text[h.location[1]:at] != name:
                    if self.macro_at(f, h.location[1]):
                        self.in_macro.append((lambda: bool(cx.variant.hidden), self.macro_at(f, h.location[1])))
                    at = len(src.text)
            t = src.next(at)
            if t and t.text == "<":
                depth = 0
                for tok in src.between(t.start, len(src.text)):
                    depth += {"<": 1, ">": -1, ">>>": -3}.get(tok.text, 0)
                    if depth <= 0:
                        t = src.next(tok.end)
                        break
            if t and t.text == "(":
                paren = (f, t.end)
        self.calls.append((self.fn, paren, cx, bool(params) and src.next(paren[1]).text != ")" if paren else False))
        cx_ret = cx.ret
        if d.kind != "CXXConstructor" and d.result.is_reference:
            return (cx_ret[0] or "thread", list(cx_ret[1:]))
        if d.kind == "CXXConstructor":
            return ("thread", [])
        return (None, list(cx_ret))

    def _vector_operator(self, e, d, name, args):
        self.callee = None
        for a in args:
            self.ev(a)
        fn = self.unit.function(d)
        if self.unit.elementwise(fn, d):
            self.flags.add("vecop")
            return (None, [])
        # something other than element by element (complex multiplication, say): call it by name
        new = self.unit.operator_name(d)
        spaces = []
        for i, p in enumerate(d.args):
            if p.type.is_reference and not self.unit.by_value(fn, i, p):
                spaces.append((self.ev(args[i])[0] or "thread",))
            else:
                spaces.append(("thread",) * param_levels(p))
        cx = self.unit.analyze(d, tuple(spaces), None)
        self.calls.append((self.fn, None, cx, True))
        f, s = self.spot(e)
        if self.unit.is_project(f) and len(args) == 2:
            src = self.unit.src(f)
            op = src.next(args[0].start[1] + (args[0].end[1] - args[0].start[1]))
            while op and op.text == ")":
                op = src.next(op.end)
            sym = name[len("operator"):]
            if op and src.text[op.start:op.start + len(sym)] == sym:
                self.edit(f, s, s, new + "(")
                self.edit(f, op.start, op.start + len(sym), ",")
                end = s + (e.end[1] - e.start[1])
                self.edit(f, end, end, ")")
            elif self.macro_at(f, s):
                self.in_macro.append((True, self.macro_at(f, s)))
            else:
                self.diag("C2M111", e, "use of %s" % name)
        elif len(args) == 1:
            src = self.unit.src(f)
            self.edit(f, s, s + len(name) - len("operator"), new + "(")
            end = s + (e.end[1] - e.start[1])
            self.edit(f, end, end, ")")
        return (None, [])

    def _insert_arguments(self, e, head, name, names):
        """put extra arguments in front of the ones written"""
        h = self._peel(head) if head is not None else None
        f, o = h.location[:2] if h is not None else e.start[:2]
        if not self.unit.is_project(f):
            return
        src = self.unit.src(f)
        if src.text[o:o + len(name)] != name:
            if self.macro_at(f, o):
                self.in_macro.append((True, self.macro_at(f, o)))
            else:
                self.diag("C2M111", e, name)
            return
        t = src.next(o + len(name), "(")
        self.edits.insert(t.end, names + ("" if src.next(t.end).text == ")" else ", "), first=True)

    def _library_call(self, e, r, name, args):
        lvs = []
        head = e.kids[0] if e.kids else None
        if head is not None and head not in args:
            self.callee = self._peel(head).start[:2]
            self.ev(head)
        for a in args:
            lvs.append(self.rvalue(a) if (a.type.is_pointer or a.type.is_array) else self.ev(a)[1])
        for a in args:                          # functors handed to the kit's own templates, such as cub's Reduce
            t = strip(a.type)
            if t.is_record and self.unit.is_project(t.decl.location[0]):
                d = t.decl if t.decl.definition.null else t.decl.definition
                for k in d.kids:
                    if k.kind == "CXXMethod" and k.name.startswith("operator()"):
                        m = k if k.definition.null else k.definition
                        self.calls.append((self.fn, None, self.unit.analyze(m, tuple(("thread",) * param_levels(p) for p in m.args), "thread"), False))
        if name in WARP_FUNCS:
            self.flags.add("warp")
            if name in LANE_FUNCS:
                self._hidden(("builtin", "simdLane"))
        if name.startswith("atomic") and args:
            t = args[0].type.canonical
            t = strip(t.pointee if t.is_pointer else t).spelling
            if t.replace("volatile ", "") == "double":
                self.diag("C2M117", e, "%s on double" % name)
            elif "long" in t:
                op, unused = name.split("_")[0], e.start[:2] in self.unused
                if op in ("atomicAdd", "atomicSub") and not unused:
                    self.diag("C2M104", e, "%s returns a value that is used" % name)
                elif op in ("atomicMin", "atomicMax") and "unsigned" in t and unused and lvs[0][:1] == ["device"]:
                    self.flags.add("atomic64minmax")
                elif op not in ("atomicAdd", "atomicSub"):
                    self.diag("C2M116", e, name)
            elif "short" in t:
                self.diag("C2M112", e, "%s on 16-bit values" % name)
        if name.startswith("tex"):
            self.flags.add("texture")
        if name in VOTES:
            self._hidden(("extra", "votes"))
            self._insert_arguments(e, head, name, "votes")
        if r.kind != "CXXConstructor" and r.parent.name.split("<")[0] in ("BlockReduce", "WarpReduce", "BlockScan"):
            for x in ("threadIdx", "blockDim", "simdLane"):
                self._hidden(("builtin", x))
            self._insert_arguments(e, head, name, "threadIdx, blockDim, simdLane")
            self.flags.add("warp")
        if name in NEEDS:
            for x in NEEDS[name]:
                self._hidden(("builtin", x))
            self._insert_arguments(e, head, name, ", ".join(NEEDS[name]))
            if name != "this_grid":
                self.flags.add("warp")
        if name == "sync" and "grid_group" in (r.parent.name or ""):
            self.diag("C2M107", e, "a barrier across the whole grid")
        if name in NO_METAL:
            self.diag("C2M112", e, name)
        if name in ("malloc", "free", "operator new", "operator delete"):
            self.diag("C2M105", e, name)
        if name in ("clock", "clock64"):
            self.flags.add("clock")
        if r.type.canonical.spelling.startswith("double") or any(strip(a.type).spelling == "double" and self._peel(a).kind != "FloatingLiteral" for a in args):
            if any(self._peel(a).kind in ("DeclRefExpr", "MemberRefExpr", "ArraySubscriptExpr") and strip(self._peel(a).type).spelling == "double" for a in args):
                self.double = True
        if r.kind == "FunctionDecl" and re.search(r"\bdouble[234]\b", r.type.canonical.spelling):
            self.double = True                  # make_double2, cuCmul...
        f = r.location[0] or ""
        if "/c++/" in f and name not in STD_OK and not name.startswith("__builtin") and r.kind in FUNCS and r.kind != "CXXConstructor":
            self.diag("C2M108", e, "std::%s" % name)
        n = levels_of(e.type)
        if n and lvs:
            first = next((l for l in lvs if l), [])
            return (None, [(first[i] if i < len(first) else None) for i in range(n)])
        return ("thread" if r.kind != "CXXConstructor" and not r.null and r.result.is_reference else None, [None] * n)


STD_OK = {"abs", "fabs", "sqrt", "exp", "log", "sin", "cos", "tan", "tanh", "pow", "floor", "ceil", "round", "fmod", "min", "max", "swap", "isnan", "isinf", "isfinite", "atan2",
          "numeric_limits", "infinity", "epsilon", "lowest", "quiet_NaN", "fma", "fmin", "fmax", "fabsf", "sqrtf", "acos", "asin", "atan", "sinh", "cosh", "log2", "log10", "exp2", "trunc",
          "cbrt", "hypot", "erf", "erfc", "copysign", "operator bool", "operator()", "expm1", "log1p", "rint", "nearbyint", "ldexp", "frexp", "signbit"}
