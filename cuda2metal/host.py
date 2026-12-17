"""Prints the host side: the original source with kernels replaced by functions that launch the Metal version."""
import re

from .analyze import FUNCS, RECORDS, levels_of, strip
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
    for f in d.kids:
        if f.kind == "FieldDecl":
            off = t.offset_of(f.name)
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
            for f in d.kids:
                if f.kind == "FieldDecl":
                    off = t.offset_of(f.name)
                    if off >= 0:
                        value_layout(f.type, base + off // 8, out)
    elif t.spelling.replace("const ", "").replace("volatile ", "") in ("float", "double"):
        out.append("%s%d" % ("f" if "float" in t.spelling else "d", base))
    return ("%d:%s" % (t.size, "".join(out) or "i") if len(out) <= 64 else None) if top else None


class HostWriter:
    def __init__(self, unit, check=False):
        self.unit = unit
        self.check = check                  # also keep the kernels as CPU code and compare the two
        self.edits = {}
        for it in unit.items:
            if it.kind == "func":
                self._function(it)
            elif it.kind == "type":
                for c in it.cursors:
                    if c.kind in RECORDS and not check:
                        self._record(it, c)
            elif it.kind == "var":
                if not check and any("attribute(shared)" in c.attrs for c in it.cursors):
                    self._drop(it.file, it.start, it.end)
        for f in unit._project:
            self._launches(f)
            if check:
                self._shared_for_cpu(f)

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
            if sample is not None and not sample.args[i].type.is_pointer:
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
            run = self._checked(c, v, sample, names, tparams, what, run)
        body = "%s {\n    static c2m::kernel shader(\"%s\", %s);\n    %s\n}" % (sig, self.unit.stem, what, run)
        if self.check:
            at = c.location[1]
            self._e(it.file).insert(at + len(name), "_on_cpu")
            self._e(it.file).insert(it.end, "\n" + body)
            return
        self._e(it.file).replace(it.start, it.end, body)

    def _checked(self, c, v, sample, names, tparams, what, run):
        if v is None or "texture" in v.flags:
            return "if (!c2m::check::skipped(%s, \"not checked: it reads textures\")) return;\n    %s" % (what, run)
        targs = "<%s>" % ", ".join(k.name for k in c.kids if k.kind in ("TemplateTypeParameter", "NonTypeTemplateParameter")) if tparams else ""
        watch = []
        for p, n in zip(sample.args, names):
            if p.type.is_pointer or p.type.is_array:
                t = (p.type.canonical.element if p.type.is_array else p.type.canonical.pointee).canonical
                spec = value_layout(t) if not tparams and t.is_record and t.size > 0 else None
                watch.append("c2m::check::watch(%s, \"%s\"%s)" % (n, n, ", \"%s\"" % spec if spec else ""))
        symbols = ", ".join("c2m::symbol(%s)" % g.name for g in getattr(v, "symbols", []))
        return ("if (!c2m::check::before(%s, launch, [=]() mutable { %s_on_cpu%s(%s); }, {%s})) return;\n    %s\n    c2m::check::after(%s, {%s});"
                % (what, c.name.split("<")[0], targs, ", ".join(names), symbols, run, what, ", ".join(watch)))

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
        return out.encode("latin-1", "replace")
