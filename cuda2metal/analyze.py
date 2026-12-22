"""Reads one CUDA source file and works out what Metal needs to know about it.

The main job is memory spaces. `float* p` is enough in CUDA; Metal wants `device float* p`, `threadgroup float* p`
or `thread float* p`. Starting from each kernel (whose pointer arguments are device memory) the analysis follows
pointers through variables, struct fields, calls and returns. A function called with different kinds of memory is
analysed once for each combination, and later printed once for each."""
import os
import re

from . import clang
from .diagnostics import CODES, STOP
from .lexer import Edits, Macro, Source, expand_macros, lex
from .shapes import Key, Shape, key_in, shape_in, spaces_in, suffix

HERE = os.path.dirname(os.path.realpath(__file__))
KIT = os.path.join(HERE, "runtime", "cuda") + os.sep           # headers of the kit that are translated like the program itself
PARSE_ARGS = ["-x", "cuda", "--cuda-host-only", "-nocudainc", "-nocudalib", "-DC2M_PARSE", "-D__CUDACC__=1", "-D__NVCC__=1", "-D__CUDA_ARCH__=900",
              "-isystem", os.path.join(HERE, "runtime"), "-isystem", os.path.join(HERE, "parse"), "-include", "cuda_runtime.h", "-Xclang", "-fcuda-allow-variadic-functions", "-Wno-everything", "-ferror-limit=0"]

BUILTIN_VARS = ("threadIdx", "blockIdx", "blockDim", "gridDim")
LANE_FUNCS = {"__shfl_sync", "__shfl_down_sync", "__shfl_up_sync", "__shfl_xor_sync", "__shfl", "__shfl_down", "__shfl_up", "__shfl_xor"}
WARP_FUNCS = LANE_FUNCS | {"__ballot_sync", "__any_sync", "__all_sync", "__ballot", "__any", "__all", "__activemask", "__syncwarp", "__match_any_sync", "__match_all_sync"}
VOTES = {"__syncthreads_count", "__syncthreads_and", "__syncthreads_or"}
# functions of the kit's own headers that need the kernel's indices: what the translator adds in front of their arguments
NEEDS = {"this_thread_block": ("threadIdx", "blockDim", "blockIdx", "gridDim", "simdLane"), "this_grid": ("threadIdx", "blockDim", "blockIdx", "gridDim"), "coalesced_threads": ("simdLane",)}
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


def record_of(t):
    """the struct a type leads to: View for `const View* const&`"""
    t = strip(t)
    while t.is_pointer:
        t = strip(t.pointee)
    if not t.is_record:
        return None
    return t.decl if t.decl.definition.null else t.decl.definition


def own_fields(d):
    """the fields of a struct, without those of its bases"""
    return d.type.fields or [k for k in d.kids if k.kind == "FieldDecl"]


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

    def __init__(self, fn, spaces, this, shape=None):
        self.fn, self.spaces, self.this = fn, spaces, this
        self.shape = shape          # for methods of a struct that exists in several versions: which one
        self.edits = Edits()
        self.hidden = []            # ("builtin", name) | ("global", loc) | ("shared", loc)
        self.calls = []             # (function holding the call, offset of "(", callee variant, has arguments)
        self.literals = []
        self.double = False
        self.ret = []
        self.flags = set()
        self.diags = []
        self.in_macro = []
        self.constants = {}         # for lambdas: constants of the host function around it
        self.samples = []           # cursors of the instantiations merged here
        self.values = []            # functions it stores or hands over: (where, name, what is called)

    def need(self, h):
        if h not in self.hidden:
            self.hidden.append(h)


class Lambda:
    """a lambda written on the host and handed to a kernel. `owner`: the function it is in, as instantiated"""

    def __init__(self, expr, owner):
        self.expr, self.owner, self.number, self.name, self.pointers = expr, owner, 0, "", []
        self.closure = expr.type.canonical.decl
        self.captured = {}          # where the variable is declared -> (name, field)
        self.params = []            # what the templates around it are given: (name, value or None, type or None)
        self.problem = ""
        # a captured variable's field is where the lambda names it: in the brackets, or at its first use
        named = {x.location[:2]: x for x in expr.walk() if x.kind in ("VariableRef", "DeclRefExpr")}
        for f in expr.type.canonical.fields:
            source = named.get(f.location[:2])
            if source is None:
                self.problem = "it captures `this`"
            elif f.type.is_reference:
                self.problem = "it captures %s by reference" % source.name
            else:
                self.captured[source.referenced.location[:2]] = (source.name, f)
        for c in (owner.parent, owner):
            t = c.template
            if t.null:
                continue
            names = [k for k in (t if t.definition.null else t.definition).kids if k.kind in ("TemplateTypeParameter", "NonTypeTemplateParameter", "TemplateTemplateParameter")]
            for k, a, ty in zip(names, c.template_args, c.template_types):
                if a is None or not k.name:
                    self.problem = "it is in a template with parameters that cannot be named"
                else:
                    self.params.append((k.name, None if ty is not None else a, ty))


class Unit:
    def __init__(self, path, args, diags, by_name=False):
        self.path = os.path.realpath(path)
        self.diags = diags
        self.by_name = by_name              # does the program look up variables with cuModuleGetGlobal?
        self.strict = "--strict-double" in args
        self.guard = "--guard" in args      # count loop steps, so that no kernel can run forever
        self._barriers = {}
        args = [a for a in args if a not in ("--strict-double", "--guard")]
        self.args = args
        self.expanded = {}                  # files with some macro uses written out
        self.asides = []                    # `times<2>` in a brace list: which kernel that is can only be seen when it stands alone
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
        self.stored = set()                 # functions that are used as values: these can only have the parameters they were written with
        if hasattr(self, "_project"):
            del self._project
        text = self.src(self.path).text
        self._end = len(text)
        replaced = dict(self.expanded, **{self.path: "%s\n%s" % (text, "\n".join(self.asides))}) if self.asides else self.expanded
        tu, errors, self.includes, self.skipped = clang.parse(self.path, PARSE_ARGS + args, replaced)
        self.tu = tu
        if self.asides:
            last = text.count("\n") + 1
            errors = [(s, t, n) for s, t, n in errors if not (re.match(re.escape(self.path) + r":(\d+):", t) and int(re.match(re.escape(self.path) + r":(\d+):", t).group(1)) > last)]
        # Thrust's algorithms run on the host here and may call functions written for the device only
        self.notes = {t: n for _s, t, n in errors}          # what clang adds to an error: who used the template it is in
        self.errors = [t for s, t, _n in errors if s >= 3 and "reference to __device__ " not in t]      # only this parse sees device code in functions the host uses too
        self.items, self.by_file = [], {}
        raw = []
        self._collect(tu, (), raw)
        self._build_items(raw)
        self._host_written()
        if self._find_kernels():
            return self._analyze(args)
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

    @property
    def files(self):
        """the program's own files: without the parts of the kit that are translated like them"""
        return [f for f in self._project if not f.startswith(KIT)]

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
            self.aside_cursors = []
        for c in cursor.kids:
            f = c.start[0]
            if not f:
                continue
            if f == self.path and c.start[1] >= self._end:
                self.aside_cursors.append(c)
                continue
            if f not in self._checked:
                self._checked[f] = (not c.in_system_header and not f.startswith(HERE)) or f.startswith(KIT)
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

        self.kernel_decls = [c for i in self.items if i.kind == "func" for c in i.cursors if "attribute(global)" in c.attrs]
        self.pointer_names = {c.name: c.type for i in self.items for d in i.cursors for c in ([d] if i.kind == "type" else d.walk() if i.kind == "func" else ())
                              if c.kind in ("TypedefDecl", "TypeAliasDecl") and levels_of(c.type) and c.type.canonical.is_pointer}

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
        exprs, self.lambdas = {}, {}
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
        queue += self.aside_cursors
        hidden = []
        while queue:
            c = queue.pop()
            for x in c.walk():
                if x.kind == "DeclRefExpr" and self.is_project(x.start[0]) and (x.start[0] != self.path or x.start[1] < self._end) and (x.referenced.null or x.referenced.kind == "OverloadedDeclRef"):
                    hidden.append(x)
                if x.kind == "LambdaExpr":
                    exprs[x.type.canonical.decl.usr] = (x, c)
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
        asides, at = [], {}
        for x in hidden:
            if any(o.kind == "FunctionTemplate" and self.is_project(o.location[0]) for k in x.kids if k.kind == "OverloadedDeclRef" for o in k.candidates):
                it, text = self.item_at(x.start[:2]), self.src(x.start[0]).text[x.start[1]:x.end[1]]
                if it is not None and "<" in text:
                    ns = [n for n in it.ns if n]
                    asides.append("%sstatic auto* c2m_aside_%%d = &%s;%s" % ("".join("namespace %s { " % n for n in ns), text.replace("%", "%%"), " }" * len(ns)))
                    at[x.start[:2]] = asides[-1]
        number = {a: n for n, a in enumerate(dict.fromkeys(asides))}
        asides = [a % n for a, n in number.items()]
        seen_aside = {c.name: next((x.referenced for x in c.walk() if x.kind == "DeclRefExpr" and x.referenced.kind in FUNCS), None) for a in self.aside_cursors for c in a.walk() if c.kind == "VarDecl"}
        self.resolved = {where: seen_aside.get("c2m_aside_%d" % number[a]) for where, a in at.items()}
        if asides != self.asides:
            self.asides = asides
            return True
        for u, c in found.items():
            self.kernels.append(c)
        self.kernels.sort(key=lambda c: (self.order(*c.start[:2]), c.usr))
        for k in self.kernels:
            for t in [p.type for p in k.args] + [t for t in k.template_types if t is not None]:
                u = t.canonical.decl.usr
                if u in exprs and u not in self.lambdas:
                    self.lambdas[u] = Lambda(*exprs[u])
        for lam in self.lambdas.values():
            for x in lam.expr.kids[-1].walk():
                if x.kind == "LambdaExpr" and x.type.canonical.decl.usr in self.lambdas:
                    self.lambdas[x.type.canonical.decl.usr].problem = "it is inside another one"
        places = sorted({lam.expr.start[:2] for lam in self.lambdas.values()}, key=lambda p: self.order(*p))
        for lam in self.lambdas.values():
            lam.number = places.index(lam.expr.start[:2]) + 1

    def lambda_of(self, t):
        d = t.canonical.decl
        return self.lambdas.get(d.usr) if not d.null else None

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
        self._record_fields = {}
        self.clashes = set()                    # fields that point to different memory in different values
        while True:
            known = len(self.clashes)
            self.fields, self.field_at, self.wide, self._split, self.shape_names = {}, {}, {}, {}, {}
            self._settle()
            if len(self.clashes) == known:
                break
        self._reach()

    def _settle(self):
        for k in self.kernels:                  # what the host hands over points to device memory
            for p in k.args:
                self._from_host(p.type)
        for _ in range(8):
            self.contexts, self.conflicts, self.changed = {}, [], False
            for f in self.functions.values():
                f.variants = {}
            self.roots = []
            for k in self.kernels:
                spaces = []
                for p in k.args:
                    shape = self.shape(p.type)
                    spaces.append(("device",) * param_levels(p) + ((shape.everywhere("device").key(True),) if shape else ()))
                self.roots.append(self.analyze(k, tuple(spaces), None))
            if not self.changed:
                blank = [lv for lv in self.fields.values() if None in lv]
                if not blank:
                    break
                for lv in blank:                # never assigned on the GPU, so the host filled it in
                    lv[:] = [x or "device" for x in lv]

    def _reach(self):
        # what each variant needs from its kernel, through calls
        for _ in range(50):
            grew = False
            for f in self.functions.values():
                for v in f.variants.values():
                    at = {}
                    for _o, paren, callee, _a in v.calls:
                        if paren:
                            at.setdefault(paren, []).append(callee.variant)
                    for several in at.values():     # f(i) in a template, with one functor and then another: one text for both
                        if len(several) > 1:
                            for h in [h for c in several for h in c.hidden]:
                                for c in several:
                                    if h not in c.hidden:
                                        c.hidden.append(h)
                                        grew = True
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
        for v in self.reached:                  # a pointer to a function has no room for what Metal hands over as extra arguments
            for e, name, cx in v.values:
                needs = [h[1] if h[0] != "global" else self.globals[h[1]].name for h in cx.variant.hidden]
                if needs:
                    v.diags.append(("C2M119", e.start[:2], "%s uses %s" % (name, ", ".join(sorted(needs)))))

    def analyze(self, cursor, spaces, this, shape=None, ret=None):
        """`ret`: what it returns, for the body of a template, which has no types of its own yet"""
        key = (cursor.usr, spaces, this, shape)
        cx = self.contexts.get(key)
        if cx is None:
            fn = self.function(cursor)
            vkey = (spaces, this, shape)
            if vkey not in fn.variants:
                fn.variants[vkey] = Variant(fn, spaces, this, shape)
            cx = self.contexts[key] = Flow(self, fn, fn.variants[vkey], cursor, spaces, this, shape)
            if ret:
                cx.ret = list(ret)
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
            self.field_at[id(self.fields[loc])] = loc
        return self.fields[loc]

    # ---------------------------------------------------------------- structs used with several kinds of memory
    def record_fields(self, d):
        """its fields, those of its bases first"""
        u = d.usr
        if u not in self._record_fields:
            out = self._record_fields[u] = []
            t = d.template
            for k in (d if t.null or d.kids else t if t.definition.null else t.definition).kids:
                b = record_of(k.type) if k.kind == "C++ base class specifier" else None
                if b is not None:
                    out += self.record_fields(b)
            out += own_fields(d)
        return self._record_fields[u]

    def is_split(self, d, path=()):
        """does this struct, or one inside it, need several versions?"""
        if not self.clashes or d is None or not self.is_project(d.location[0]):
            return False
        u = d.usr
        if u in self._split or u in path:
            return self._split.get(u, False)
        out = any(f.location[:2] in self.clashes or self.is_split(record_of(f.type), path + (u,)) for f in self.record_fields(d))
        if out or not path:
            self._split[u] = out
        return out

    def blank(self, t, path=None):
        """the spaces of a type's pointers, all unknown, and the Shape of the struct behind them if it needs one"""
        shape = self.shape(t, path)
        return [None] * levels_of(t) + ([shape] if shape else [])

    def shape(self, t, path=None):
        d = record_of(t)
        return self.shape_of(d, path) if self.is_split(d) else None

    def shape_of(self, d, path=None):
        path = path or {}
        u = d.usr
        if u in path:
            return path[u]
        s = Shape(d)
        for f in self.record_fields(d):
            lv = self.blank(f.type, dict(path, **{u: s}))
            if lv:
                s.fields[f.location[:2]] = lv
        return s

    def opened(self, levels, t):
        """spaces with a Key at the end, as something that can change again"""
        k = key_in(levels)
        return list(levels) if k is None else list(levels[:-1]) + [self.shape_of(k.decl).fill(k)]

    def part(self, shape, d):
        """the same value seen as one of its base classes"""
        if shape is None or shape.decl.usr == d.usr:
            return shape
        want = [f.location[:2] for f in self.record_fields(d)]
        return Shape(d, {f: shape.fields[f] for f in want if f in shape.fields}, shape.wide)

    def wide_shape(self, v):
        """the struct in a file-scope or shared variable"""
        loc = v.location[:2]
        if loc not in self.wide:
            s = self.wide[loc] = self.shape(v.type)
            if s and "attribute(shared)" not in v.attrs:
                s.everywhere("device")
            for x in s.nested() if s else ():
                x.wide = True
        return self.wide[loc]

    def _from_host(self, t, path=()):
        d = record_of(t)
        if d is None or not self.is_project(d.location[0]) or d.usr in path or self.is_split(d):
            return
        for f in self.record_fields(d):
            lv = self.field(f)
            lv[:] = ["device"] * len(lv)
            self._from_host(f.type, path + (d.usr,))

    def record_names(self, d):
        """`typedef struct Span_ {...} Span;` has two"""
        it = self.item_at(d.location[:2])
        names = [d.name.split("<")[0]] + [c.name for c in (it.cursors if it else ()) if c.kind == "TypedefDecl" and not levels_of(c.type)]
        return [n for n in names if re.match(r"\w+$", n)]

    def new_names(self, key):
        """the names of the version of a struct that fits, if they differ from the original ones"""
        x = suffix(key)
        names = {n: n + x for n in self.record_names(key.decl)} if x else {}
        for n in names.values():
            self.shape_names[n] = key
        return names

    def with_names(self, text, key):
        names = self.new_names(key) if key else {}
        return re.sub(r"\w+", lambda m: names.get(m.group(), m.group()), text) if names else text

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

    def __init__(self, unit, fn, variant, cursor, spaces, this, shape=None):
        self.unit, self.fn, self.variant, self.cursor, self.this = unit, fn, variant, cursor, this
        self.vars, self.shared, self.params, self.temps = {}, {}, {}, {}
        self.shape = unit.shape_of(shape.decl).fill(shape) if shape is not None else None      # of *this
        self.passed = []
        self.ret = unit.blank(cursor.result) if cursor.kind != "CXXConstructor" else []
        self.ret_ref = cursor.kind != "CXXConstructor" and cursor.result.is_reference
        self.ret_locs, self.int_double, self.callee = [], [], None
        self.running = False
        self.closure = unit.lambdas.get(cursor.parent.usr) if self.fn.name == "operator()" else None
        for i, p in enumerate(cursor.args):
            lv = unit.opened(spaces[i], p.type)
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
                self.edits, self.calls, self.literals, self.diags, self.values = Edits(), [], [], [], []
                self.hidden, self.flags, self.double, self.in_macro, self.unused = [], set(), False, [], set()
                self.ret_locs, self.int_double = [], []
                self.local_guard, self.in_lambda, self.guarded_lambda = False, False, False
                if self.closure:
                    f, s, _ = self.closure.expr.start
                    if self.macro_at(f, s):
                        self.in_macro.append((True, self.macro_at(f, s)))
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
        v.values = self.values
        v.calls += [x for x in self.calls if x[1] is None or (x[1], id(x[2].variant)) not in have]
        v.literals += self.literals
        if self.fn.file.startswith(KIT):        # a problem inside the kit's own headers belongs to the line that led there: _call
            self.passed, self.diags = [d for d in self.diags if CODES[d[0]][0] == STOP], []
        v.diags += self.diags
        v.double |= self.double or (self.unit.strict and bool(self.literals))
        if self.int_double and self.literals and not v.double:
            f, _o, line = self.int_double[0].start
            v.diags.append(("C2M010", (f or self.fn.file, line), self.fn.name))
        v.flags |= self.flags
        v.ret = [x.key(True) if isinstance(x, Shape) else x for x in self.ret]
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
        a, b = shape_in(target), shape_in(source)
        if a and b:
            self.agree(a, b, cursor)
        for i in range(min(len(target), len(source))):
            if source[i] is None or target[i] == source[i] or isinstance(target[i], Shape) or isinstance(source[i], Shape):
                continue
            if target[i] is None:
                target[i] = source[i]
                self.changed = True
                if id(target) in self.unit.field_at:
                    self.unit.changed = True
            else:
                if id(target) in self.unit.field_at:
                    self.unit.clashes.add(self.unit.field_at[id(target)])
                if self.settled:
                    self.diag("C2M103", cursor, "%s memory and %s memory" % (target[i], source[i]))

    def agree(self, a, b, cursor, back=True, path=()):
        """two struct values that are the same type in Metal: what is known about one holds for the other"""
        if a is b or any(a is x and b is y for x, y in path):
            return
        path += ((a, b),)
        for f, la in a.fields.items():
            lb = b.fields.get(f)
            for i in range(min(len(la), len(lb or ()))):
                x, y = la[i], lb[i]
                if isinstance(x, Shape) and isinstance(y, Shape):
                    self.agree(x, y, cursor, back, path)
                elif x == y:
                    continue
                elif x is None or y is None:
                    if y is None and not back:
                        continue
                    into, s = (la, a) if x is None else (lb, b)
                    into[i] = x or y
                    self.changed |= not s.loose
                    self.unit.changed |= s.wide
                elif self.settled:
                    self.diag("C2M103", cursor, "a pointer inside %s: %s memory and %s memory" % (a.decl.name.split("<")[0], x, y))

    def temp(self, e, d=None):
        """the struct an expression makes, remembered from one round to the next"""
        d = d or record_of(e.type)
        if not self.unit.is_split(d):
            return None
        k = (e.start[:2], e.end[1], e.kind)
        if k not in self.temps:
            self.temps[k] = self.unit.shape_of(d)
        return self.temps[k]

    def value(self, e):
        """unknown spaces for the type of an expression"""
        s = self.temp(e)
        return [None] * levels_of(e.type) + ([s] if s else [])

    def retype(self, file, start, stop, key):
        """a struct that exists in several versions: write the name of the right one"""
        if isinstance(key, Shape):
            key = key.key(True)
        names = self.unit.new_names(key) if key is not None else {}
        if not names or not self.unit.is_project(file):
            return
        toks = [t for t in self.unit.src(file).between(start, stop) if t.kind == "ident"]
        found = False
        for t in toks:
            if t.text in names:
                self.edit(file, t.start, t.end, names[t.text])
                found = True
        for t in toks if not found else ():     # using Floats = View<float>; Floats v;
            full = self.unit.alias_text(t.text, key)
            if full:
                self.edit(file, t.start, t.end, full)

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
        if not m and levels:
            return self.spell_out(file, start, stop, spaces_in(levels))
        if not m or not levels or any(t.text in ("__shared__", "__constant__") for t in src.between(start, stop)):
            return False
        levels = spaces_in(levels)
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

    def spell_out(self, file, start, stop, spaces):
        """`typedef float* row;  row p = shared;`: the name stands for a pointer to device memory, so for other memory the type itself is written"""
        if not spaces or all(s in (None, "device") for s in spaces):
            return False
        toks = self.unit.src(file).between(start, stop)
        for i, t in enumerate(toks):
            alias = self.unit.pointer_names.get(t.text) if t.kind == "ident" else None
            if alias is None or len(spaces) != levels_of(alias):
                continue
            fixed = False
            for c in toks[:i] + toks[i + 1:]:
                if c.text == "const":                       # it is the pointer that is const, not what it points to
                    after = self.unit.src(file).next(c.end)
                    self.edit(file, c.start, after.start if after else c.end, "")
                    fixed = True
            self.edit(file, t.start, t.end, self.unit.type_text(alias, [s or "device" for s in spaces]) + (" const" if fixed else ""))
            return True
        return False

    def header_params(self, cursor):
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
            if spaces_in(lv):
                arr = src.next(loc + len(p.name))
                self.place(f, s, loc, list(lv), bool(arr and arr.text == "[" and arr.start < e))
            self.retype(f, s, loc, key_in(lv))

    def header(self, cursor):
        """edits for a signature; used for the definition and again for each separate declaration"""
        self.header_params(cursor)
        f = cursor.start[0]
        src = self.unit.src(f)
        name = cursor.location[1]
        s = self.type_start(cursor)
        owner = self.owner_start(cursor)
        self.retype(f, owner, name, self.variant.shape)
        if cursor.kind not in ("CXXConstructor", "CXXConversion"):
            self.retype(f, s, owner, key_in(self.variant.ret))
        if cursor.kind not in ("CXXConstructor", "CXXConversion") and self.variant.ret:
            if getattr(self.variant, "ret_by_value", False):
                amp = [t for t in src.between(s, name) if t.text == "&"]
                if amp:
                    self.edit(f, amp[-1].start, amp[-1].end, "")
                if self.variant.ret[1:]:
                    self.place(f, s, name, self.variant.ret[1:])
            else:
                self.place(f, s, name, self.variant.ret)

    def owner_start(self, cursor):
        """where `Span::` or `View<T>::` begins, in a method defined outside its struct"""
        src = self.unit.src(cursor.start[0])
        at = cursor.location[1]
        toks = [t for t in src.between(cursor.start[1], at) if t.kind != "comment"]
        i = len(toks)
        while i >= 2 and toks[i - 1].text == "::":
            i -= 1
            if toks[i - 1].text == ">":
                depth = 0
                while i > 0:
                    i -= 1
                    depth += (toks[i].text == ">") - (toks[i].text == "<")
                    if not depth:
                        break
            i -= 1
            at = toks[i].start
        return at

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

    def _TypedefDecl(self, e):
        """a name for a pointer type, inside a function: it stands for device memory, see spell_out"""
        f, s = e.start[:2]
        if levels_of(e.type) and e.type.canonical.is_pointer and self.unit.is_project(f):
            src = self.unit.src(f)
            if e.kind == "TypedefDecl":
                self.place(f, src.next(src.next(s).end).start, e.location[1], [None] * 4)
            else:
                self.place(f, src.next(src.next(s, "=").end).start, e.end[1], [None] * 4)
        return (None, [])

    _TypeAliasDecl = _TypedefDecl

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

    def _loop(self, e, out=None):
        out = out or self._children(e)
        if not self.unit.guard:
            return out
        body = e.kids[0] if e.kind == "DoStmt" else e.kids[-1]
        (f, s, _), end = body.start, body.end[1]
        macro = self.macro_at(f, e.start[1]) or self.macro_at(f, s)
        if macro:
            self.in_macro.append((True, macro))
            return out
        src = self.unit.src(f)
        local = self.fn.is_ctor or self.fn.name.startswith("operator") or self.in_lambda or self.fn.loc in self.unit.stored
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

    _ForStmt = _WhileStmt = _DoStmt = _loop

    def _CXXForRangeStmt(self, e):
        """for (T& x : object) calls begin() and end() without anyone having written so"""
        var, body = next(k for k in e.kids if k.kind == "VarDecl"), e.kids[-1]
        over = e.kids[-2]
        loc, lv = self.ev(over)
        first = next((x.referenced for x in var.walk() if x.kind == "DeclRefExpr" and x.name.startswith("__begin")), None)
        points = [loc or "thread"] + list(lv)
        if first is not None and strip(over.type).is_record:
            begin = next((x.referenced for x in first.walk() if x.kind == "CallExpr" and x.name == "begin"), None)
            begin = begin.definition if begin is not None and not begin.definition.null else begin
            if begin is None or not self.unit.is_project(begin.location[0]):
                self.diag("C2M108", over, "a loop over %s" % strip(over.type).spelling)
            else:
                shape = self.unit.part(shape_in(lv) or self.temp(over, begin.parent), begin.parent) if self.unit.is_split(begin.parent) else None
                record = begin.parent
                if not record.kids and not record.template.null:     # libclang lists the members of the template only
                    record = record.template
                for m in [begin] + [k for k in record.kids if k.name == "end"]:
                    if m.kind == "CXXMethod" and not m.args and m.is_const_method == begin.is_const_method:
                        m = m if m is begin or m.definition.null else m.definition
                        cx = self.unit.analyze(m, (), loc or "thread", shape.key(self.settled) if shape else None, None if m is begin else like)
                        self.calls.append((self.fn, None, cx, False))
                        if m is begin:
                            points, like = spaces_in(cx.ret), cx.ret
        if first is not None:
            self.vars[first.location[:2]] = points
        self.ev(var)
        c = self._peel(body)
        if c.kind == "CallExpr":
            self.unused.add(c.start[:2])
        return self._loop(e, self.ev(body) or (None, []))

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
        return (None, [self.this] + ([self.shape] if self.shape else []))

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
        if vs:
            self._declarators(vs, infos)
        return (None, [])

    def _declarators(self, vs, infos):
        """variables or fields declared together, and the spaces of each"""
        f, start = vs[0].start[:2]
        src = self.unit.src(f) if self.unit.is_project(f) else None
        if not src:
            return
        lines = [(v, lv) for v, lv in zip(vs, infos)]

        def stars(v, lo):
            return [t for t in src.between(lo, v.location[1]) if t.text in ("*", "&", "&&")]
        if len(vs) == 1:
            v, lv = lines[0]
            if lv:
                self.place(f, start, v.location[1], lv)
                self.retype(f, start, v.location[1], shape_in(lv))
            return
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
        alias = next((self.unit.pointer_names[t.text] for t in src.between(start, base_end) if t.text in self.unit.pointer_names), None)
        if alias is not None and any(s not in (None, "device") for _v, lv in lines for s in spaces_in(lv)) and not any(stars(v, base_end if i == 0 else commas[i - 1].end) for i, (v, _lv) in enumerate(lines)):
            fixed = " const" if any(t.text == "const" for t in src.between(start, base_end)) else ""        # `row p = mine, q = shared;`
            for (v, lv), (a, b, lead) in zip(lines, [(start, first_name, "")] + [(t.start, w.location[1], "; ") for t, w in zip(commas, vs[1:])]):
                self.edit(f, a, b, lead + self.unit.type_text(alias, [s or "device" for s in spaces_in(lv)]) + fixed + " ")
            return
        want = []
        for i, (v, lv) in enumerate(lines):
            n = len(stars(v, base_end if i == 0 else commas[i - 1].end))
            want.append(((lv[n - 1] or "device") if n and len(spaces_in(lv)) >= n else None, shape_in(lv) and shape_in(lv).key(True)))
        if want[0][0]:
            self.edit(f, start, start, want[0][0] + " ")
        self.retype(f, start, base_end, want[0][1])
        if len(set(want)) == 1:
            return
        for i, t in enumerate(commas):
            space, key = want[i + 1]
            words = "".join(x if j % 2 == 0 else self.unit.new_names(key).get(x) or self.unit.alias_text(x, key) or x for j, x in enumerate(re.split(r"(\w+)", base))) if key else base
            self.edit(f, t.start, t.end, "; " + (space + " " if space else "") + self.unit.retoken(words))
        return

    def _var(self, v):
        loc = v.location[:2]
        t = v.type
        attrs = v.attrs
        if loc not in self.vars:
            wide = self.unit.wide_shape(v) if "attribute(shared)" in attrs else None
            self.vars[loc] = [None] * levels_of(t) + [wide] if wide else self.unit.blank(t)
        lv = self.vars[loc]
        self._note_type(t)
        if "attribute(shared)" in attrs:
            self.shared[loc] = v
            if not self.fn.kernel or self._nested(v) or t.canonical.kind == 114:
                self._hidden(("shared", loc), v)
                # the declaration moves to the top of the kernel
                f, s, _ = v.start
                end = self.unit.src(f).next(v.end[1], ";")
                self.edit(f, s, end.end if end else v.end[1], "")
            else:
                self.retype(v.start[0], v.start[1], v.location[1], shape_in(lv))
            if v.is_static and self.fn.kernel and not self._nested(v) and t.canonical.kind != 114:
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

    def _capture(self, r, e):
        """a variable of the host function around a lambda"""
        name, field = self.closure.captured.get(r.location[:2], (None, None))
        if name:
            shape = self.unit.shape(field.type)
            self._note_type(field.type)
            return (self.this, ["device"] * levels_of(field.type) + ([shape.everywhere("device")] if shape else []))
        value = r.value                         # a constant is not captured
        if value is None:
            self.diag("C2M115", e, "it uses %s" % r.name)
        else:
            self.variant.constants[r.name] = (r.type, value)
        return ("thread", [])

    def _DeclRefExpr(self, e):
        r = e.referenced
        if r.null or r.kind == "OverloadedDeclRef":
            r = self.unit.resolved.get(e.start[:2]) or r
        loc = r.location[:2]
        if self.closure and loc not in self.vars and r.kind in ("VarDecl", "ParmDecl") and r.parent.kind in FUNCS and not r.is_static:
            return self._capture(r, e)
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
            if e.start[:2] != self.callee and self.unit.is_project(loc[0]) and (r.kind != "CXXMethod" or r.is_static_method):
                self._function_value(e, r)
            for k in e.kids:                        # apply<twice>(x)
                if k.kind == "DeclRefExpr" and k.referenced.kind in FUNCS:
                    self.ev(k)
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
        shape = [self.unit.wide_shape(r)] if self.unit.shape(r.type) else []
        self._note_type(r.type)
        if "attribute(shared)" in attrs:
            self._hidden(("shared", loc), r)
            return ("threadgroup", ["device"] * n + shape)
        if "attribute(constant)" in attrs:
            d = r.definition if not r.definition.null else r
            fixed = d.name not in self.unit.written and not self.unit.by_name and self.unit_has_init(d)
            if not fixed:
                self._hidden(("global", loc), r)
            return ("constant", ["device"] * n + shape)
        if "attribute(device)" in attrs or "attribute(managed)" in attrs:
            if r.type.const or (r.type.is_array and r.type.element.canonical.const):
                return ("constant", ["device"] * n + shape)
            self._hidden(("global", loc), r)
            return ("device", ["device"] * n + shape)
        return ("constant", ["constant"] * n + shape)

    def unit_has_init(self, v):
        f = v.start[0]
        return any(t.text in ("=", "{") for t in self.unit.src(f).between(v.location[1], v.end[1]))

    def _object(self, e):
        """what a member is taken from: where it is, and its Shape if it has one"""
        kids = [k for k in e.kids if k.kind not in ("TypeRef", "TemplateRef", "NamespaceRef")]
        if not kids:
            return self.this, self.shape
        k = kids[0]
        loc, lv = self.ev(k)
        if k.type.is_pointer:
            loc = (spaces_in(lv) or [None])[0]
        return loc, shape_in(lv)

    def _MemberRefExpr(self, e):
        r = e.referenced
        base, shape = self._object(e)
        if r.kind == "VarDecl":
            return self._global(r, e) if self.unit.is_project(r.location[0]) else (None, [])
        if r.kind != "FieldDecl":
            return (base, [])
        if not self.unit.is_project(r.location[0]):
            return (base, [])
        self._note_type(r.type)
        fl = self._field(shape or self.temp(e, r.parent), r)
        if r.type.is_reference:
            return (fl[0], fl[1:])
        return (base, fl)

    def _field(self, shape, r):
        """the spaces of a field: of this value, or of every value if the struct needs only one version"""
        if shape is None:
            return self.unit.field(r)
        return shape.fields.get(r.location[:2]) or self.unit.blank(r.type)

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
        self._wide(e, op)
        if e.type.is_pointer:
            return (None, la if a.type.is_pointer or a.type.is_array else lb)
        return (None, [])

    def _CompoundAssignOperator(self, e):
        r = self.ev(e.kids[0])
        self.ev(e.kids[-1])
        if self.unit.is_project(e.start[0]):
            op = self.unit.src(e.start[0]).next(e.kids[0].end[1])
            self._wide(e, op.text if op else "")
        return r

    def _wide(self, e, op):
        """adding, shifting and comparing 128-bit integers works; Metal's compiler accepts the rest too, but then the driver's compiler crashes"""
        if op[:1] in ("*", "/", "%") and "__int128" in e.type.canonical.spelling:
            self.diag("C2M112", e, "%s on __int128; for the high half of a product there are __umul64hi and __mul64hi" % op)

    def _ConditionalOperator(self, e):
        self.ev(e.kids[0])
        a, b = e.kids[1], e.kids[2]
        (la, va), (lb, vb) = self.ev(a), self.ev(b)
        if a.type.is_array and e.type.is_pointer:
            va, la = [la] + list(va), None
        if b.type.is_array and e.type.is_pointer:
            vb, lb = [lb] + list(vb), None
        out, sa, sb = [], shape_in(va), shape_in(vb)
        if sa and sb:
            self.agree(sa, sb, e)
        va, vb = spaces_in(va), spaces_in(vb)
        for i in range(max(len(va), len(vb))):
            x, y = va[i] if i < len(va) else None, vb[i] if i < len(vb) else None
            if x and y and x != y and self.settled:
                self.diag("C2M103", e, "%s memory or %s memory, depending on a condition" % (x, y))
            out.append(x or y)
        return (la or lb, out + ([sa or sb] if sa or sb else []))

    def _InitListExpr(self, e):
        t = e.type.canonical
        if t.is_record and self.unit.is_project(t.decl.location[0]):
            d = t.decl.definition if not t.decl.definition.null else t.decl
            fields = own_fields(d)
            shape = self.temp(e, d)
            for fc, k in zip(fields, e.kids):
                self.flow(self._field(shape, fc), self.rvalue(k), e)
            for k in e.kids[len(fields):]:
                self.ev(k)
            return (None, [shape] if shape else [])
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
            return (None, self.value(e))
        k = kids[-1]
        loc, lv = self.ev(k)
        shape = shape_in(lv)
        to = self._reference_cast(e)
        if to:                                  # the same object under another name, not a copy
            if shape and (record_of(t) is None or shape.decl.usr != record_of(t).usr):
                shape = self.temp(e) if self.unit.is_split(record_of(t)) else None
            lv = spaces_in(lv)[:n] + [None] * (n - len(spaces_in(lv)))
            self.place(*to, [loc or ("thread" if self.settled else None)] + lv)
            self.retype(*to, shape)
            return (loc, lv + ([shape] if shape else []))
        if self.unit.is_split(record_of(t)):
            if not shape or shape.decl.usr != record_of(t).usr:
                shape = self.temp(e)
        else:
            shape = None
        lv = spaces_in(lv)
        if k.type.is_array:
            lv = [loc] + list(lv)
        if t.is_reference:
            lv = [loc] + list(lv)
        if not n:
            return (None, [shape] if shape else [])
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
                    self.retype(f, o.end, src.match(o.start) - 1, shape)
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
                    self.retype(f, o.end, end, shape)
        out += [shape] if shape else []
        if t.is_reference:
            return (out[0], out[1:])
        return (None, out)

    def _reference_cast(self, e):
        """(T&)x and static_cast<T&>(x) have the type T, so only the text shows it: (file, start, end) of the type"""
        f, s = self.spot(e)
        if not self.unit.is_project(f) or e.kind == "CXXFunctionalCastExpr":
            return None
        src = self.unit.src(f)
        if e.kind == "CStyleCastExpr":
            if src.text[s] != "(":
                return None
            a, b = s + 1, src.match(s) - 1
        else:
            if not src.text.startswith(("reinterpret_cast", "static_cast", "const_cast"), s):
                return None
            a, depth, b = src.next(s, "<").end, 1, None
            for tok in src.between(a, len(src.text)):
                depth += {"<": 1, ">": -1, ">>": -2}.get(tok.text, 0)
                if depth <= 0:
                    b = tok.start
                    break
        return (f, a, b) if b and src.text[a:b].rstrip().endswith("&") else None

    _CStyleCastExpr = _CXXReinterpretCastExpr = _CXXStaticCastExpr = _CXXConstCastExpr = _cast

    def _CXXFunctionalCastExpr(self, e):
        self._note_type(e.type)
        out = self._through(e)
        self._named_here(e, shape_in(out[1]))
        return out

    def _named_here(self, e, shape):
        """Span{p, n} or Span(p, n): the type's name begins the expression"""
        f, s = self.spot(e)
        if shape and self.unit.is_project(f):
            stop = next((t.start for t in self.unit.src(f).between(s, e.end[1]) if t.text in ("(", "{")), s)
            self.retype(f, s, stop, shape)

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
                lv = self.vars.setdefault(k.location[:2], self.unit.blank(k.type))
                if lv and k.start[0]:
                    self.place(k.start[0], k.start[1], k.location[1], lv)
                    self.retype(k.start[0], k.start[1], k.location[1], shape_in(lv))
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
                if self.unit.blank(r.type):
                    self.flow(self._field(self.shape, r), self.rvalue(b), b)

    def _function_value(self, e, r):
        """a function that is stored, handed over or given to a template"""
        d = r.definition
        name = r.name.split("<")[0]
        if d.null or any(levels_of(p.type) for p in d.args) or levels_of(d.result) or any(self.unit.is_split(record_of(p.type)) for p in d.args):
            self.diag("C2M119", e, "%s takes a pointer or a reference" % name if not d.null else name)
            return
        if d.location[:2] not in self.unit.stored:
            self.unit.stored.add(d.location[:2])
            self.unit.changed = True
        cx = self.unit.analyze(d, tuple(() for _p in d.args), None)
        self.calls.append((self.fn, None, cx, False))
        self.values.append((e, name, cx))
        self.diag("C2M013", e, name)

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
            return (None, self.value(e))
        d = r.definition
        name = r.name.split("<")[0]
        project = self.unit.is_project((d if not d.null else r).location[0])
        if not project:
            return self._library_call(e, r, name, args)
        w = r if d.null else d
        implicit = name != "operator()" and w.parent.kind in RECORDS and w.location[:2] == w.parent.location[:2]     # the compiler's own copy, assignment...
        if implicit or d.null or (not any(k.kind == "CompoundStmt" for k in d.kids)):
            seen = [self.ev(a) for a in args]
            shapes = [x for x in (shape_in(lv) for _loc, lv in seen) if x]
            if d.null and r.kind != "CXXConstructor" and not implicit and not name.startswith("__builtin_"):       # Metal's compiler is a clang too
                self.diag("C2M112", e, "%s is declared here but defined in another file" % name)
            if name == "operator=" and len(shapes) == 2:
                self.agree(shapes[0], shapes[1], e)
            if shapes and (name == "operator=" or (r.kind == "CXXConstructor" and len(args) == 1)):
                return (seen[0][0], [self.unit.part(shapes[0], record_of(e.type))])
            made = self.value(e)
            self._named_here(e, shape_in(made))
            return (None, made)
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
        this, shape, head, obj = None, None, (e.kids[0] if e.kids else None), None
        method = d.kind in ("CXXMethod", "CXXConversion") and not d.is_static_method
        if method:
            if name.startswith("operator") and (len(args) == len(d.args) + 1):
                obj, args = args[0], args[1:]
                loc, lv = self.ev(obj)
                this, shape = loc, shape_in(lv)
            else:
                m = self._peel(head) if head is not None else None
                if m is not None and m.kind == "MemberRefExpr":
                    this, shape = self._object(m)
                elif head is not None:
                    this, lv = self.ev(head)
                    shape = shape_in(lv)
            this = this or "thread"
            if self.unit.is_split(d.parent):
                shape = self.unit.part(shape or self.temp(e, d.parent), d.parent)
            else:
                shape = None
        elif d.kind == "CXXConstructor":
            this, shape = "thread", self.temp(e, d.parent)
            self._named_here(e, shape)
        elif head is not None and head not in args:
            self.callee = self._peel(head).start[:2]
            self.ev(head)
        fn = self.unit.function(d)
        if d.location[0].startswith(KIT) and not self.fn.file.startswith(KIT):
            self._atomic_object(e, d, name, this == "threadgroup" or (shape is not None and "threadgroup" in str(shape.key(True))))
        params = d.args
        for p in params:
            self._note_type(p.type)             # helper(0.1) must hand over all the digits if helper takes a double
        spaces, ready, handed = [], True, []
        for i, p in enumerate(params):
            n = param_levels(p)
            if i >= len(args):
                s = self.unit.shape(p.type)
                spaces.append(("thread",) * n + ((s.key(True),) if s else ()))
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
            given = shape_in(got)
            got = spaces_in(got)
            got = [(got[j] if j < len(got) else None) for j in range(n)]
            if None in got:
                if not self.settled:
                    ready = False
                got = [g or "device" for g in got]
            if self.unit.is_split(record_of(p.type)):
                given = self.unit.part(given or self.temp(a, record_of(p.type)), record_of(p.type))
                handed.append((p.location[:2], given))
                got.append(given.key(self.settled))
            spaces.append(tuple(got))
        for a in args[len(params):]:
            self.ev(a)
        self._note_type(e.type)
        nret = levels_of(e.type) + (1 if d.kind != "CXXConstructor" and d.result.is_reference else 0)
        if not ready:
            made = shape or self.temp(e) if d.kind == "CXXConstructor" else self.temp(e)
            return (None, [None] * nret + ([made] if made else []))
        cx = self.unit.analyze(d, tuple(spaces), this, shape.key(self.settled) if shape else None)
        for code, _where, detail in cx.passed:
            self.diag(code, e, detail)
        for loc, given in handed:               # what it stored through its arguments and through `this`
            self.agree(given, shape_in(cx.vars[loc]), e, back=False)
        if shape:
            self.agree(shape, cx.shape, e, back=False)
        if cx.running:
            self.diag("C2M118", e, name)
        paren = None
        f, s = self.spot(e)
        if self.unit.is_project(f):
            src = self.unit.src(f)
            at = head.start[1] if head is not None and d.kind != "CXXConstructor" else s
            h = self._peel(head) if head is not None else None
            if name == "operator()" and obj is not None:
                at = obj.end[1] if obj.start[0] == f else len(src.text)
                if self.macro_at(f, s):
                    self.in_macro.append((lambda: bool(cx.variant.hidden), self.macro_at(f, s)))
                    at = len(src.text)
            elif h is not None and h.kind in ("DeclRefExpr", "MemberRefExpr"):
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
        cx_ret = spaces_in(cx.ret)
        if shape_in(cx.ret):
            made = self.unit.shape_of(shape_in(cx.ret).decl).fill(shape_in(cx.ret).key(self.settled))
            for x in made.nested():
                x.loose = True
            cx_ret.append(made)
        if d.kind != "CXXConstructor" and d.result.is_reference:
            return (cx_ret[0] or "thread", list(cx_ret[1:]))
        if d.kind == "CXXConstructor":
            return ("thread", [shape] if shape else [])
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

    def _atomic_object(self, e, d, name, shared):
        """cuda::atomic<T> and atomic_ref<T>: what Metal cannot do with 64 bits"""
        kinds = d.parent.template_types if d.parent.name.split("<")[0] in ("atomic", "atomic_ref") else []
        t = kinds[0].canonical if kinds else None
        if t is None or t.size != 8 or name in ("load", "store", "operator=", "is_lock_free") or d.kind in ("CXXConstructor", "CXXConversion"):
            return
        what = "%s on cuda::%s" % (name, d.parent.name.split("<")[0])
        if t.spelling == "double":
            self.diag("C2M117", e, what)
        elif name in ("fetch_add", "fetch_sub", "operator+=", "operator-=", "operator++", "operator--"):
            if e.start[:2] not in self.unused:
                self.diag("C2M104", e, what + ": the value it returns is used")
        elif name not in ("fetch_min", "fetch_max") or "unsigned" not in t.spelling or e.start[:2] not in self.unused or shared:
            self.diag("C2M116", e, what)

    def _library_call(self, e, r, name, args):
        lvs = []
        head = e.kids[0] if e.kids else None
        if head is not None and head not in args:
            self.callee = self._peel(head).start[:2]
            self.ev(head)
        for a in args:
            lvs.append(self.rvalue(a) if (a.type.is_pointer or a.type.is_array) else self.ev(a)[1])
        for a, got in zip(args, lvs):           # functors handed to the kit's own templates, such as cub's Reduce
            t = strip(a.type)
            if t.is_record and self.unit.is_project(t.decl.location[0]):
                d = t.decl if t.decl.definition.null else t.decl.definition
                for k in d.kids:
                    if k.kind == "CXXMethod" and k.name.startswith("operator()"):
                        m = k if k.definition.null else k.definition
                        self.calls.append((self.fn, None, self.unit.analyze(m, tuple(("thread",) * param_levels(p) for p in m.args), "thread", shape_in(got).key(self.settled) if shape_in(got) else None), False))
        if name in WARP_FUNCS:
            self.flags.add("warp")
            if name in LANE_FUNCS:
                self._hidden(("builtin", "simdLane"))
        if name.startswith("atomic") and args:
            t = args[0].type.canonical
            t = strip(t.pointee if t.is_pointer else t).spelling
            if self.fn.file.startswith(KIT) and (t == "double" or "long" in t):    # reported where the program calls it: _atomic_object
                if name in ("atomicMin", "atomicMax"):
                    self.flags.add("atomic64minmax")
            elif t.replace("volatile ", "") == "double":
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
        if name == "tiled_partition" and r.template_args and (r.template_args[0] or "").isdigit() and int(r.template_args[0]) > 32:
            self.diag("C2M112", e, "a tile of %s threads: Metal's SIMD-groups have 32" % r.template_args[0])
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
        made = []
        if self.unit.is_split(record_of(e.type)):
            made = [next((shape_in(l) for l in lvs if shape_in(l) and shape_in(l).decl.usr == record_of(e.type).usr), None) or self.temp(e)]
        if n and lvs:
            first = spaces_in(next((l for l in lvs if l), []))
            return (None, [(first[i] if i < len(first) else None) for i in range(n)] + made)
        return ("thread" if r.kind != "CXXConstructor" and not r.null and r.result.is_reference else None, [None] * n + made)


STD_OK = {"abs", "fabs", "sqrt", "exp", "log", "sin", "cos", "tan", "tanh", "pow", "floor", "ceil", "round", "fmod", "min", "max", "swap", "isnan", "isinf", "isfinite", "atan2",
          "numeric_limits", "infinity", "epsilon", "lowest", "quiet_NaN", "fma", "fmin", "fmax", "fabsf", "sqrtf", "acos", "asin", "atan", "sinh", "cosh", "log2", "log10", "exp2", "trunc",
          "cbrt", "hypot", "erf", "erfc", "copysign", "operator bool", "operator()", "expm1", "log1p", "rint", "nearbyint", "ldexp", "frexp", "signbit",
          "clamp", "move", "fdim", "remainder", "asinh", "acosh", "atanh", "lround", "lrint", "llround", "llrint", "tgamma", "lgamma", "nextafter", "isnormal", "max_digits10", "denorm_min", "declval"}
