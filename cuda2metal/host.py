"""Prints the host side: the original source with kernels replaced by functions that launch the Metal version."""
import re

from .analyze import BUILTIN_VARS, FUNCS, RECORDS, levels_of, own_fields, strip
from .lexer import Edits, Source, lex
from .metal import KEYWORDS


def pointer_fields(t, base=0):
    """byte offsets of every pointer inside a struct"""
    t = t.canonical
    out = []
    if t.is_pointer:
        return [base]
    if t.is_array and t.array_size > 0:
        el = t.element
        for i in range(min(t.array_size, 64)):
            out += pointer_fields(el, base + i * el.size)
        return out
    if not t.is_record:
        return []
    d = t.decl
    d = d if d.definition.null else d.definition
    for f in own_fields(d):
        off = f.field_offset
        if off >= 0:
            out += pointer_fields(f.type, base + off // 8)
    return out


def value_layout(t, base=0, out=None):
    """where the floating-point numbers are inside a type, as c2m::check wants to read it"""
    top = out is None
    out = [] if top else out
    t = t.canonical
    if t.is_array and t.array_size > 0:
        for i in range(min(t.array_size, 64)):
            value_layout(t.element, base + i * t.element.size, out)
    elif t.is_record:
        d = t.decl if t.decl.definition.null else t.decl.definition
        if t.spelling in ("__half", "__nv_bfloat16"):
            out.append("%s%d" % ("h" if t.spelling == "__half" else "b", base))
        elif d.kind == "UnionDecl":
            return None
        else:
            for f in own_fields(d):
                off = f.field_offset
                if off >= 0:
                    value_layout(f.type, base + off // 8, out)
    elif t.spelling.replace("const ", "").replace("volatile ", "") in ("float", "double"):
        out.append("%s%d" % ("f" if "float" in t.spelling else "d", base))
    return ("%d:%s" % (t.size, "".join(out) or "i") if len(out) <= 64 else None) if top else None


class HostWriter:
    def __init__(self, unit, check=False, modules=False):
        self.unit = unit
        self.modules = modules              # does the program look up kernels by name?
        self.check = check                  # also keep the kernels as CPU code and compare the two
        self.edits = {}
        for it in unit.items:
            if it.kind == "func":
                self._function(it)
            elif it.kind == "type":
                for c in it.cursors:
                    if c.kind in RECORDS and not check:
                        self._record(it, c)
            elif it.kind == "using" and it.cursors[0].kind == "UsingDeclaration" and not check:
                named = [c for k in it.cursors[0].kids if k.kind == "OverloadedDeclRef" for c in k.candidates]
                if named and all(c.kind in FUNCS and unit.is_project(c.location[0]) and self.device_only(c) for c in named):
                    self._drop(it.file, it.start, it.end)
            elif it.kind == "var":
                if not check and any("attribute(shared)" in c.attrs for c in it.cursors):
                    self._drop(it.file, it.start, it.end)
        for f in unit.files:
            self._launches(f)
            self._handles(f)
            if check:
                self._shared_for_cpu(f)
        self._lambdas()                     # after the launches: a lambda can be the first argument of one

    def _lambdas(self):
        """[=] __device__ (int i) {...} -> c2m::lambda<1>(...): Metal has to call its type by a name that both sides know"""
        done = set()
        for lam in self.unit.lambdas.values():
            f, s, _ = lam.expr.start
            if lam.problem or (f, s) in done:
                continue
            done.add((f, s))
            about = ["%d" % lam.number]
            if lam.params or lam.pointers:
                about.append("c2m::types<%s>" % ", ".join(n if value is None else "std::integral_constant<decltype(%s), %s>" % (n, n) for n, value, _type in lam.params))
            self._e(f).insert(s, "c2m::lambda<%s>(" % ", ".join(about + ["%du" % p for p in lam.pointers]))
            self._e(f).insert(lam.expr.end[1], ")", first=True)
            if not self.check and self._gpu_only(lam.expr.kids[-1]):
                self._stub(f, s, lam)

    def _gpu_only(self, body):
        """does it use something the host does not have?"""
        for x in body.walk():
            r = x.referenced if x.kind in ("DeclRefExpr", "MemberRefExpr") else None
            if r is not None and not r.null and (r.kind in FUNCS or r.kind == "VarDecl"):
                d = r if r.definition.null else r.definition
                if self.device_only(d) or (r.kind == "VarDecl" and r.name in BUILTIN_VARS):
                    return True
        return False

    def _stub(self, f, s, lam):
        """what the lambda captures stays, named one by one so that the order is the same; its code runs on the GPU only"""
        src = self.unit.src(f)
        close = src.match(src.next(s, "[").start) - 1
        text, start, depth = {}, src.next(s, "[").end, 0
        for t in src.between(start, close + 1):
            depth += (t.text in "([{") - (t.text in ")]}" and t.start != close)
            if (t.text == "," and not depth) or t.start == close:
                first = src.next(start)
                if first.kind == "ident":
                    text[first.text] = src.text[start:t.start].strip()
                start = t.end
        body = lam.expr.kids[-1]
        self._e(f).replace(src.next(s, "[").end, close, ", ".join(text.get(n, n) for n, _field in lam.captured.values()))
        fn = next((c for c in lam.closure.kids if c.name.startswith("operator()")), None)
        said = any(t.text == "->" for t in src.between(close, body.start[1]))
        result = "" if said or fn is None or fn.kind != "CXXMethod" else "-> %s " % fn.result.spelling
        self._e(f).replace(body.start[1], body.end[1], result + "{ c2m::gpu_only(); }")

    def _shared_for_cpu(self, file):
        """extern __shared__ T x[]: memory the launch asked for"""
        src = self.unit.src(file)
        toks = [t for t in src.tokens if t.kind != "comment"]
        for i, t in enumerate(toks):
            if t.text != "__shared__":
                continue
            near = {toks[j].text: toks[j] for j in (i - 1, i + 1) if 0 <= j < len(toks)}
            if "static" in near:
                self._e(file).replace(near["static"].start, near["static"].end, "")
            if "extern" not in near:
                continue
            j = i
            while toks[j].text != ";":
                j += 1
            bracket = next((k for k in range(i, j) if toks[k].text == "["), None)
            if bracket is None:
                continue
            name = toks[bracket - 1]
            lo, hi = min(t.start, near["extern"].start), max(t.end, near["extern"].end)
            kind = src.text[hi:name.start].strip()
            dims = src.text[src.match(toks[bracket].start):toks[j].start].strip()
            text = "%s (*%s)%s = (%s (*)%s)c2m::cpu::shared_memory;" % (kind, name.text, dims, kind, dims) if dims else "%s* %s = (%s*)c2m::cpu::shared_memory;" % (kind, name.text, kind)
            self._e(file).replace(lo, toks[j].end, text)

    def _e(self, file):
        return self.edits.setdefault(file, Edits())

    def _drop(self, file, s, e):
        text = self.unit.src(file).text
        while text[e:e + 1] in (" ", "\t"):
            e += 1
        if text[e:e + 1] == "\n" and text[:s].rstrip(" \t").endswith("\n"):
            e += 1
            while text[e:e + 1] == "\n":
                e += 1
        self._e(file).replace(s, e, "")

    @staticmethod
    def device_only(c):
        a = c.attrs
        return "attribute(device)" in a and "attribute(host)" not in a

    def _record(self, it, c):
        src = self.unit.src(it.file)
        thrust = any("/thrust/" in f or "/cub/" in f for f in self.unit.includes)
        for k in c.kids:
            if thrust and k.name.startswith("operator()"):
                continue                        # a functor: Thrust calls it from the host here
            if k.kind in RECORDS:
                self._record(it, k)
            elif k.kind in FUNCS and k.start[0] == it.file:
                probe = k
                if k.kind == "FunctionTemplate":
                    probe = k
                if self.device_only(probe):
                    t = src.next(k.end[1])
                    self._drop(it.file, k.start[1], t.end if t and t.text == ";" else k.end[1])

    def _function(self, it):
        c = it.cursors[0]
        kernel = "attribute(global)" in c.attrs
        if not kernel:
            if self.device_only(c) and not self.check:
                self._drop(it.file, it.start, it.end)
            return
        src = self.unit.src(it.file)
        fn = self.unit.functions.get((c if c.definition.null else c.definition).location[:2])
        ps = c.args if c.kind != "FunctionTemplate" else [k for k in c.kids if k.kind == "ParmDecl"]
        name = c.name.split("<")[0]
        texts, names = [], []
        for i, p in enumerate(ps):
            t = src.text[p.start[1]:p.end[1]]
            if not p.name:
                t += " arg%d" % i
            texts.append(re.sub(r"\s+", " ", t))
            names.append(p.name or "arg%d" % i)
        head, tparams = "", []
        if c.kind == "FunctionTemplate":
            m = src.next(c.start[1], "<")
            depth, end = 0, m.end
            for t in src.between(m.start, len(src.text)):
                depth += {"<": 1, ">": -1, ">>>": -3}.get(t.text, 0)
                if depth <= 0:
                    end = t.end
                    break
            head = src.text[c.start[1]:end] + "\n"
            for k in c.kids:
                if k.kind == "TemplateTypeParameter":
                    tparams.append("c2m::type_name<%s>()" % k.name)
                elif k.kind == "NonTypeTemplateParameter":
                    tparams.append("c2m::value_name(%s)" % k.name)
        static = "static " if c.is_static else ""
        sig = "%s%svoid %s(const c2m::launch& launch%s)" % (head, static, name, "".join(", " + t for t in texts))
        if not c.is_definition:
            self._e(it.file).replace(it.start, it.end, sig + ";")
            return
        args = []
        sample = list(fn.variants.values())[0].samples[0] if fn and fn.variants else None
        for i, n in enumerate(names):
            off = []
            if sample is not None and not sample.args[i].type.is_pointer and not self.unit.lambda_of(sample.args[i].type):
                off = pointer_fields(sample.args[i].type)
            args.append("c2m::with_pointers(%s, {%s})" % (n, ", ".join("%du" % o for o in off)) if off else n)
        v = list(fn.variants.values())[0] if fn and fn.variants else None
        if v and getattr(v, "packed", False):
            args = ["c2m::pack(%s)" % ", ".join(names)]
        for g in getattr(v, "symbols", []) if v else []:
            args.append("c2m::symbol(%s)" % g.name)
        if v and ("extra", "guard") in v.hidden:
            args.append("c2m::runaway()")
        metal = self.unit.kernel_name(fn) if fn else name
        what = "c2m::variant(\"%s\", {%s})" % (metal, ", ".join(tparams)) if tparams else "\"%s\"" % "::".join([n for n in it.ns if n] + [metal])
        run = "shader.dispatch(launch%s);" % "".join(", " + a for a in args)
        if self.check:
            again = "%s%s(%s);" % (name, self._own_arguments(c), ", ".join(["launch"] + names))
            run = "if (c2m::captured(launch, [=](const c2m::launch& launch) { %s })) return;\n    " % again + self._checked(c, v, sample, names, tparams, what, run)
        body = "%s {\n    static c2m::kernel shader(\"%s\", %s);\n    %s\n}" % (sig, self.unit.stem, what, run)
        if self.check:
            at = c.location[1]
            self._e(it.file).insert(at + len(name), "_on_cpu")
            self._e(it.file).insert(it.end, "\n" + body)
            return
        self._e(it.file).replace(it.start, it.end, body)

    @staticmethod
    def _own_arguments(c):
        own = [k.name for k in c.kids if k.kind in ("TemplateTypeParameter", "NonTypeTemplateParameter")]
        return "<%s>" % ", ".join(own) if own else ""

    def _checked(self, c, v, sample, names, tparams, what, run):
        if v is None or "texture" in v.flags:
            return "if (!c2m::check::skipped(%s, \"not checked: it reads textures\")) return;\n    %s" % (what, run)
        targs = self._own_arguments(c)
        watch = []
        for p, n in zip(sample.args, names):
            if p.type.is_pointer or p.type.is_array:
                t = (p.type.canonical.element if p.type.is_array else p.type.canonical.pointee).canonical
                spec = value_layout(t) if not tparams and t.is_record and t.size > 0 else None
                watch.append("c2m::check::watch(%s, \"%s\"%s)" % (n, n, ", \"%s\"" % spec if spec else ""))
        symbols = ", ".join("c2m::symbol(%s)" % g.name for g in getattr(v, "symbols", []))
        return ("if (!c2m::check::before(%s, launch, [=]() mutable { %s_on_cpu%s(%s); }, {%s})) return;\n    %s\n    c2m::check::after(%s, {%s});"
                % (what, c.name.split("<")[0], targs, ", ".join(names), symbols, run, what, ", ".join(watch)))

    def _reference_at(self, file, at):
        """the syntax tree from the top down to the name that is written at this place"""
        path, here = [], self.unit.tu
        while here is not None:
            path.append(here)
            if here.kind == "DeclRefExpr" and here.start[:2] == (file, at):
                return path
            here = next((k for k in here.kids if k.start[0] == file and k.start[1] <= at < k.end[1] and k.kind not in ("macro definition", "macro expansion")), None)

        def below(c, up):                       # inside a macro's arguments the pieces around it do not say where they are
            if c.kind == "DeclRefExpr" and c.start[:2] == (file, at):
                return up + [c]
            return next((r for r in (below(k, up + [c]) for k in c.kids) if r), None)
        n = max((i for i, c in enumerate(path) if c.kind in FUNCS), default=len(path) - 1)
        return below(path[n], path[:n]) if n else None

    def _handles(self, file):
        """a kernel used as a value: (void*)k -> (void*)c2m::entry(k), so that cudaLaunchKernel and graphs can find out what it takes"""
        names = {k.name.split("<")[0] for k in self.unit.kernels}
        src = self.unit.src(file)
        toks = [t for t in src.tokens if t.kind != "comment"]
        for i, t in enumerate(toks):
            if t.kind != "ident" or t.text not in names or toks[i + 1].text in ("<<<", "("):
                continue
            path = self._reference_at(file, t.start)
            if path is None:
                continue
            ref = path[-1]
            named = [ref.referenced] + [c for k in ref.kids if k.kind == "OverloadedDeclRef" for c in k.candidates]
            if not any("attribute(global)" in c.attrs for c in named if not c.null):
                continue
            after = src.next(ref.end[1])
            while after and after.text == ")":
                after = src.next(after.end)
            asks = next((c for c in reversed(path) if c.kind == "CallExpr"), None)
            if (after and after.text == "<<<") or (asks is not None and re.match(r"cuda(Func|Occupancy)", asks.name)):
                continue
            self._e(file).insert(ref.start[1], "c2m::entry(")
            self._e(file).insert(ref.end[1], ")", first=True)

    def _launches(self, file):
        src = self.unit.src(file)
        toks = [t for t in src.tokens if t.kind != "comment"]
        i = 0
        while i < len(toks):
            if toks[i].text == "<<<":
                j = i + 1
                while j < len(toks) and toks[j].text != ">>>":
                    j += 1
                if j + 1 < len(toks) and toks[j + 1].text == "(":
                    cfg = src.text[toks[i].end:toks[j].start].strip()
                    self._e(file).replace(toks[i].start, toks[j].end, "")
                    empty = toks[j + 2].text == ")"
                    self._e(file).insert(toks[j + 1].end, "c2m::launch(%s)%s" % (cfg, "" if empty else ", "))
                i = j
            i += 1

    def text(self, file):
        src = self.unit.src(file)
        e = self.edits.get(file)
        out = e.apply(src.text, 0, len(src.text)) if e else src.text
        if file == self.unit.path and file.endswith(".cu") and not any(re.search(r"#\s*include\s*[<\"]cuda(_runtime(_api)?)?\.h", self.unit.src(f).text) for f in self.unit._project):
            out = "#include <cuda_runtime.h>\n" + out      # nvcc includes it by itself
        if self.modules and file == self.unit.path:
            items = [(k, k.mangled) for k in self.unit.kernels if k.kind == "FunctionDecl"] + sorted({(g, g.name) for fn in self.unit.functions.values() for v in fn.variants.values() for g in getattr(v, "symbols", [])}, key=lambda x: x[1])
            if items:
                out = out.rstrip("\n") + "\n\n/* for cuModuleGetFunction and cuModuleGetGlobal */\nstatic const c2m::module_item c2m_items[] = {\n%s};\n" % "".join(
                    "    {\"%s\", \"%s\", %s},\n" % (self.unit.stem, name, self._qualified(c)) for c, name in items)
        return out.encode("latin-1", "replace")

    @staticmethod
    def _qualified(c):
        names = [c.name.split("<")[0]]
        up = c.parent
        while not up.null and up.kind == "Namespace":
            names.insert(0, up.name) if up.name else None
            up = up.parent
        return "::".join(names)
