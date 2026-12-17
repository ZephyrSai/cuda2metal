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


class HostWriter:
    def __init__(self, unit):
        self.unit = unit
        self.edits = {}
        for it in unit.items:
            if it.kind == "func":
                self._function(it)
            elif it.kind == "type":
                for c in it.cursors:
                    if c.kind in RECORDS:
                        self._record(it, c)
            elif it.kind == "var":
                if any("attribute(shared)" in c.attrs for c in it.cursors):
                    self._drop(it.file, it.start, it.end)
        for f in unit._project:
            self._launches(f)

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
        for k in c.kids:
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
            if self.device_only(c):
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
        for g in getattr(v, "symbols", []) if v else []:
            args.append("c2m::symbol(%s)" % g.name)
        metal = self.unit.kernel_name(fn) if fn else name
        what = "c2m::variant(\"%s\", {%s})" % (metal, ", ".join(tparams)) if tparams else "\"%s\"" % "::".join([n for n in it.ns if n] + [metal])
        body = "%s {\n    static c2m::kernel shader(\"%s\", %s);\n    shader.dispatch(launch%s);\n}" % (sig, self.unit.stem, what, "".join(", " + a for a in args))
        self._e(it.file).replace(it.start, it.end, body)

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
