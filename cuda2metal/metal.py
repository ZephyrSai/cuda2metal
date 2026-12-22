"""Prints the Metal side: one .metal file for each CUDA source file."""
import os
import re
import struct

from .analyze import (BUILTIN_VARS, FUNCS, HERE, KIT, OPERATORS, RECORDS, Flow, Unit, is_scalar, is_vector, levels_of, param_levels, record_of, strip)
from .lexer import Edits, Source, lex
from .shapes import Key, key_in, spaces_in, suffix

ATTRIBUTES = {"__device__", "__host__", "__global__", "__forceinline__", "__noinline__", "__cdecl", "noexcept", "register", "__inline", "__managed__", "_Noreturn"}
TYPES3 = {t + "3": "packed_" + t + "3" for t in ("char", "uchar", "short", "ushort", "int", "uint", "long", "ulong", "float", "half")}
RENAMES = dict(TYPES3, **{"dim3": "uint3", "double": "f64", "double2": "f64x2", "double3": "f64x3", "double4": "f64x4", "__inline__": "inline", "restrict": "__restrict",
                          "longlong3": "packed_long3", "ulonglong3": "packed_ulong3", "longlong4": "long4", "ulonglong4": "ulong4", "longlong2": "long2", "ulonglong2": "ulong2",
                          "cuDoubleComplex": "f64x2", "__shared__": "threadgroup", "__constant__": "constant", "ssize_t": "long", "__volatile__": "volatile", "_Bool": "bool"})
KEYWORDS = {"kernel", "vertex", "fragment", "device", "constant", "thread", "threadgroup", "threadgroup_imageblock", "ray_data", "object_data", "sampler", "imageblock", "coherent", "as_type"}
TYPE_WORDS = {"half", "half2", "half3", "half4", "bfloat", "bfloat2", "bfloat3", "bfloat4", "uint", "uchar", "ushort", "ulong"}     # fine as variable names in C++, types in Metal
# vector types that Metal has or has reserved: a project's own int8, float16 or simd needs another name
RESERVED = re.compile(r"(?:simd_)?(?:packed_)?(?:bool|char|uchar|short|ushort|int|uint|long|ulong|llong|ullong|half|bfloat|float|double|quad)(?:2|3|4|8|16)(?:x[234])?$|(?:quad|llong|ullong|complex|imaginary|simd|metal)$")
METAL_TYPES = {"half", "bfloat", "array", "vec", "matrix", "sampler", "atomic", "access", "filter", "address", "coord", "tuple", "uniform", "bias", "level", "gradient", "packed_vec", "tensor", "extents", "patch"}
METAL_FUNCS = set("""abs absdiff acos acosh addsat all any asin asinh atan atan2 atanh ceil clamp clz copysign cos cosh cospi cross ctz deinterleave determinant distance distance_squared
divide dot exp exp10 exp2 extract_bits fabs faceforward fdim floor fma fmax fmax3 fmedian3 fmin fmin3 fmod fract frexp hadd ilogb insert_bits interleave isfinite isinf isnan isnormal isordered
isunordered ldexp length length_squared log log10 log2 mad24 madhi madsat max max3 median3 min min3 mix modf mul24 mulhi nextafter normalize popcount pow powr reflect refract reverse_bits rhadd
rint rotate round rsqrt saturate select sign signbit sin sincos sinh sinpi smoothstep sqrt step subsat tan tanh tanpi transpose trunc swap""".split())
BUILTIN_ATTR = {"threadIdx": "uint3 threadIdx [[thread_position_in_threadgroup]]", "blockIdx": "uint3 blockIdx [[threadgroup_position_in_grid]]",
                "blockDim": "uint3 blockDim [[threads_per_threadgroup]]", "gridDim": "uint3 gridDim [[threadgroups_per_grid]]",
                "simdLane": "uint simdLane [[thread_index_in_simdgroup]]"}
EXTRA = {"guard": "thread c2m::guard& c2m_guard", "votes": "threadgroup atomic_uint* votes"}
BUILTIN_ORDER = list(BUILTIN_VARS) + ["simdLane"]


def compat_names():
    """functions that cuda2metal_device.h already defines"""
    with open(os.path.join(HERE, "runtime", "cuda2metal_device.h")) as f:
        text = f.read()
    text = re.sub(r"^namespace \w+ \{\n.*?^\}", "", text, flags=re.S | re.M)         # names inside a namespace do not clash
    names = set(re.findall(r"\binline \w+ (\w+)\(", text)) | set(re.findall(r"C2M_F[12]\((\w+),", text)) | set(re.findall(r"#define (__?\w+|atomic\w+|printf|memcpy|memset)\(", text))
    return names | {"atomicAdd", "atomicMin", "atomicMax", "atomicCAS"}


COMPAT = compat_names()


def fold(expr):
    """`unsigned long long int` and friends: Metal spells 64 bits `long`"""
    out, i = [], 0
    words = ("unsigned", "signed", "long", "int")
    while i < len(expr):
        j = i
        while j < len(expr) and expr[j].text in words:
            j += 1
        run = [t.text for t in expr[i:j]]
        if run.count("long") == 2:
            out.append((expr[i].start, expr[j - 1].end, "ulong" if "unsigned" in run else "long"))
        i = max(j, i + 1)
    return out


class MetalUnit(Unit):
    """adds printing to the analysis"""

    def __init__(self, path, args, diags, stem, by_name=False):
        self.stem = stem
        self.rename_types = {}
        self.vec_ops = {}
        self._dropped = {}
        self.variables = set()
        super().__init__(path, args, diags, by_name)
        for i in self.items:
            if i.kind == "type" and (i.name in METAL_TYPES or RESERVED.match(i.name or "")):
                self.rename_types[i.name] = i.name + "_"
        if not any(os.path.basename(f) in ("cuda_fp16.h", "cuda_bf16.h") for f in self.includes):
            for v in self.reached:
                for c in v.samples:
                    self.variables.update(x.name for x in c.walk() if x.kind in ("VarDecl", "ParmDecl") and x.name in TYPE_WORDS)
            for i in self.items:
                if i.kind == "type":
                    self.variables.update(k.name for c in i.cursors for k in c.kids if k.kind == "FieldDecl" and k.name in TYPE_WORDS)

    def word_for(self, name):
        return self.rename_types.get(name) or self.safe(name)

    def safe(self, name):
        return name + "_" if name in KEYWORDS or name in self.variables else name

    # ---------------------------------------------------------------- words
    def word(self, t):
        x = t.text
        if x in ATTRIBUTES:
            return ""
        if x in KEYWORDS or x in self.variables:
            return x + "_"
        return RENAMES.get(x) or self.rename_types.get(x)

    def token_edits(self, toks, text):
        out = []
        covered = -1
        limit = toks[-1].end if toks else 0
        runs = {s: (e, r) for s, e, r in fold(toks)}
        for n, t in enumerate(toks):
            if t.start < covered:
                continue
            if t.start in runs:
                e, r = runs[t.start]
                out.append((t.start, e, r))
                covered = e
                continue
            if t.kind != "ident":
                continue
            if n and toks[n - 1].text in (".", "->") and t.text not in KEYWORDS and t.text not in self.variables:
                continue
            if t.text in ("__launch_bounds__", "__align__") and n + 1 < len(toks) and toks[n + 1].text == "(":
                if t.text == "__align__":
                    out.append((t.start, t.end, "alignas"))
                    continue
                d, m = 0, n + 1
                while m < len(toks):
                    d += (toks[m].text == "(") - (toks[m].text == ")")
                    if not d:
                        break
                    m += 1
                end = toks[m].end
                while text[end:end + 1] in (" ", "\t", "\n"):
                    end += 1
                out.append((t.start, end, ""))
                covered = end
                continue
            w = self.word(t)
            if w is None:
                continue
            end = t.end
            if w == "":
                while end < limit and text[end:end + 1] in (" ", "\t", "\n"):
                    end += 1
            out.append((t.start, end, w))
            covered = end
        return out

    def retoken(self, text):
        e = Edits()
        for s, t, r in self.token_edits([x for x in lex(text) if x.kind != "comment"], text):
            e.replace(s, t, r)
        return e.apply(text, 0, len(text))

    def render(self, file, start, end, edits=None):
        src = self.src(file)
        e = Edits()
        taken = []
        if edits:
            e = e.merged(edits)
            taken = sorted((s, t) for s, t, _, _x in edits.items if t > s)
        # the preprocessor has already chosen: drop the branches not taken and the #if lines themselves
        for s, t in self.dropped(file):
            if start <= s and t <= end:
                e.replace(s, t, "")
                taken.append((s, t))
        for s, t, r in self.token_edits(src.between(start, end), src.text):
            if not any(a < t and s < b for a, b in taken):
                e.replace(s, t, r)
        return e.apply(src.text, start, end)

    def dropped(self, file):
        """#if lines and the code in branches not taken, as disjoint ranges"""
        if file not in self._dropped:
            out = []
            text = self.src(file).text
            skip = [(s, text.find("\n", t) if text.find("\n", t) >= 0 else t) for s, t in self.skipped.get(file, [])]
            for s, t in sorted(self.src(file).conditionals + skip):
                if out and s <= out[-1][1]:
                    out[-1] = (out[-1][0], max(out[-1][1], t))
                else:
                    out.append((s, t))
            self._dropped[file] = out
        return self._dropped[file]

    # ---------------------------------------------------------------- names
    def renamed(self, d):
        name = d.name.split("<")[0]
        if name.startswith("operator") or name not in METAL_FUNCS | COMPAT | KEYWORDS | METAL_TYPES and not RESERVED.match(name) or d.parent.kind in RECORDS:
            return None
        if d.parent.kind == "Namespace" and d.parent.name and not d.parent.name.startswith("("):
            return None
        return name + "_"

    def operator_name(self, d):
        return {"operator*": "op_mul", "operator+": "op_add", "operator-": "op_sub", "operator/": "op_div", "operator+=": "op_add_to", "operator-=": "op_sub_from",
                "operator*=": "op_mul_by", "operator/=": "op_div_by", "operator==": "op_equal", "operator!=": "op_differs", "operator<": "op_less", "operator>": "op_greater"}.get(d.name, "op_" + re.sub(r"\W", "", d.name[8:]) or "op")

    def elementwise(self, fn, d):
        """does this operator do what Metal's built-in one does?"""
        if fn.loc in self.vec_ops:
            return self.vec_ops[fn.loc]
        ok = False
        name = d.name
        ps = d.args
        if name in OPERATORS:
            f = d.start[0]
            src = self.src(f)
            body = [k for k in d.kids if k.kind == "CompoundStmt"]
            if body:
                txt = "".join(t.text for t in src.between(body[0].start[1] + 1, body[0].end[1] - 1))
                op = name[8:]
                vec = next((p for p in ps if is_vector(p.type)), None)
                n = int(strip(vec.type).spelling[-1])
                a = ps[0].name
                b = ps[1].name if len(ps) > 1 else None
                comps = "xyzw"[:n]

                def term(p, c):
                    return "%s.%s" % (p.name, c) if is_vector(p.type) else p.name
                if op.endswith("=") and b:
                    txt2 = re.sub(r"return%s;$" % re.escape(a), "", txt)
                    ok = txt2 in ("".join("%s.%s%s%s;" % (a, c, op, term(ps[1], c)) for c in comps),
                                  "".join("%s.%s=%s.%s%s%s;" % (a, c, a, c, op[:-1], term(ps[1], c)) for c in comps),
                                  "%s=%s%s%s;" % (a, a, op[:-1], b))
                else:
                    m = re.match(r"^return(?:make_\w+|\w+)?[({](.*)[)}];$", txt)
                    inner = m.group(1) if m else None
                    if inner is None:                # float3 r; r.x = a.x + b.x; ... return r;
                        m = re.match(r"^\w+?(?:([a-z]\w*);)?((?:\w+\.[xyzw]=[^;]+;)+)return\w+;$", txt)
                        inner = ",".join(x.split("=", 1)[1] for x in m.group(2).strip(";").split(";")) if m else None
                    if inner is not None:
                        if b is None:
                            ok = inner == ",".join("%s%s.%s" % (op, a, c) for c in comps)
                        else:
                            want = [",".join("%s%s%s" % (term(ps[0], c), op, term(ps[1], c)) for c in comps)]
                            if op in "+*":
                                want.append(",".join("%s%s%s" % (term(ps[1], c), op, term(ps[0], c)) for c in comps))
                            ok = inner.replace("(float)", "") in want
                        if not ok and op == "/" and len(ps) == 2 and not is_vector(ps[1].type):
                            ok = bool(re.match(r"^floatinv=1\.0f?/%s;return%s\*inv;$" % (b, a), txt))
        self.vec_ops[fn.loc] = ok
        return ok

    # ---------------------------------------------------------------- which source pieces the kernels need
    def need(self, loc):
        it = self.item_at(loc)
        if it is None or it.needed:
            return
        it.needed = True
        for c in it.cursors:
            if it.kind == "func":
                continue
            self._need_from(c, it.kind)

    def _need_from(self, c, kind):
        for k in c.kids:
            if k.kind in FUNCS:
                continue
            if k.kind in ("TypeRef", "TemplateRef", "DeclRefExpr", "MemberRefExpr", "OverloadedDeclRef"):
                r = k.referenced
                if not r.null and r.kind not in FUNCS and self.is_project(r.location[0]):
                    self.need(r.location[:2])
            self._need_from(k, kind)

    def _need_words(self, text):
        for t in lex(text):
            if t.kind == "ident":
                for i in self.items:
                    if i.kind == "type" and i.name == t.text:
                        self.need((i.file, i.start))

    def collect_needs(self):
        for v in self.reached:
            for c in v.samples:
                self._need_body(c)
                for a in c.template_args:
                    if a and not re.match(r"^-?\d+$", a):
                        self._need_words(a)
                for p in c.args:
                    self._need_words(p.type.canonical.spelling)
                if v.fn.is_method or c.parent.kind in RECORDS:
                    self.need(c.parent.location[:2])
                    self._need_words(c.parent.type.canonical.spelling)
        for loc, c in self.globals.items():
            self._need_words(c.type.canonical.spelling)
        for lam in self.lambdas.values():
            for _name, field in lam.captured.values():
                self._need_words(field.type.canonical.spelling)
            for _name, _value, ty in lam.params:
                if ty is not None:
                    self._need_words(ty.canonical.spelling)

    def _need_body(self, c):
        for x in c.walk():
            if x.kind in ("TypeRef", "TemplateRef", "DeclRefExpr", "MemberRefExpr"):
                r = x.referenced
                if r.null or r.kind in FUNCS or not self.is_project(r.location[0]):
                    continue
                loc = r.location[:2]
                if loc in self.globals:
                    continue
                self.need(loc)
            elif x.kind in ("VarDecl", "ParmDecl") and x.type.is_record:
                self._need_words(x.type.canonical.spelling)

    # ---------------------------------------------------------------- types as text
    def type_text(self, t, spaces=()):
        """a type as Metal spells it"""
        t = t.canonical
        if t.is_pointer:
            sp = (spaces[0] if spaces else None) or "device"
            p = t.pointee.canonical
            if p.is_pointer:
                return "%s %s*" % (self.type_text(p, spaces[1:]), sp)
            return "%s %s*" % (sp, self.type_text(p))
        lam = self.lambda_of(t)
        if lam:
            return lam.name
        s = t.spelling
        s = re.sub(r"\(anonymous namespace\)::", "", s)
        return self.retoken(s).strip()

    def declare(self, cursor, space, attr="", ref=True, name=None):
        """a file-scope or shared variable as a parameter (ref) or as a declaration"""
        t, dims = cursor.type.canonical, ""
        open_ended = t.kind == 114
        while t.is_array:
            dims += "[%d]" % t.array_size if t.kind != 114 else ""
            t = t.element.canonical
        name = name or cursor.name
        name = self.safe(name)
        base = self.type_text(t)
        wide = self.wide.get(cursor.location[:2])
        if wide:
            base = self.with_names(base, wide.key(True))
        if space == "constant":
            base = re.sub(r"^const ", "", base)
        if t.is_pointer:
            head = "%s %s" % (base, space)
        else:
            head = "%s %s" % (space, base)
        if open_ended:
            return "%s* %s%s" % (head, name, attr)
        if not ref:
            return "%s %s%s" % (head, name, dims)
        return "%s (&%s%s)%s" % (head, name, attr, dims) if dims else "%s& %s%s" % (head, name, attr)

    # ---------------------------------------------------------------- hidden parameters
    def hidden_sorted(self, v):
        order = {"builtin": 0, "global": 1, "shared": 2, "extra": 3}
        return sorted(v.hidden, key=lambda h: (order[h[0]], BUILTIN_ORDER.index(h[1]) if h[0] == "builtin" else (h[1],) if h[0] == "extra" else self.order(*h[1])))

    def hidden_name(self, h):
        if h == ("extra", "guard"):
            return "c2m_guard"
        if h[0] in ("builtin", "extra"):
            return h[1]
        n = self.unique.get(h[1]) or self.globals[h[1]].name
        return self.safe(n)

    def hidden_param(self, h):
        if h[0] == "builtin":
            return BUILTIN_ATTR[h[1]].split(" [[")[0]
        if h[0] == "extra":
            return EXTRA[h[1]]
        c = self.globals[h[1]]
        return self.declare(c, "threadgroup" if h[0] == "shared" else self.global_space(c), name=self.hidden_name(h))

    def global_space(self, c):
        return "constant" if "attribute(constant)" in c.attrs else "device"

    # ---------------------------------------------------------------- literals
    def literal_edits(self, v, e):
        """in functions that really use double, constants keep all their digits"""
        if not v.literals:
            return
        if not v.double:
            return
        for c, f, o in v.literals:
            if not self.is_project(f):
                continue
            t = self.src(f).next(o)
            val = c.float_value
            if not t or t.start != o or val is None or (t.kind != "number" and (t.kind != "ident" or t.text in self.macros)):
                continue
            # a number, or a library constant such as M_PI
            bits = struct.unpack("<Q", struct.pack("<d", val))[0]
            text = "F64(%s, 0x%016xul)" % (t.text, bits)
            if (t.start, t.end, text) not in [(a, b, x) for a, b, _, x in e.items]:
                e.replace(t.start, t.end, text)

    # ---------------------------------------------------------------- functions
    def call_edits(self, v, e):
        for _fn, paren, cx, has_args in v.calls:
            hs = self.hidden_sorted(cx.variant)
            if not hs:
                continue
            names = ", ".join(self.hidden_name(h) for h in hs)
            if paren is None:
                f, l = self.where(v.fn.file, v.samples[0].start[1])
                self.diags.add("C2M111", (f, l), "%s needs %s but is not called with plain parentheses" % (cx.fn.name, names), self.kernel_of(v))
                continue
            f, o = paren
            text = names + (", " if has_args else "")
            if (o, o, text) not in [(a, b, t) for a, b, _, t in e.items]:
                e.insert(o, text, first=True)

    def memory_of(self, v):
        """for the report: which kinds of memory this version of a function is for"""
        names = [x if isinstance(x, str) else self.with_names(x.decl.name.split("<")[0], x) for s in v.spaces for x in s if x]
        return "/".join(names) or v.this or ""

    def kernel_of(self, v):
        return v.fn.name if v.fn.kernel else None

    def lambda_name(self, lam):
        args = [value if ty is None else self.host_type(ty) for _name, value, ty in lam.params]
        return variant_name("lambda_%d" % lam.number, args)

    def host_type(self, t):
        """as the host's compiler spells it, for the names of template instantiations"""
        lam = self.lambda_of(t)
        return self.lambda_name(lam) if lam else t.canonical.spelling

    def lambda_text(self, lam):
        """a lambda handed to a kernel, as a struct with the captured variables in it"""
        f, s, line = lam.expr.start
        src = self.src(f)
        out = ["struct %s {" % lam.name]
        for name, value, ty in lam.params:
            out.append("    typedef %s %s;" % (self.type_text(ty), name) if ty is not None else "    static constexpr constant auto %s = %s;" % (name, value))
        for name, field in lam.captured.values():
            t, dims = field.type.canonical, ""
            while t.is_array:
                dims += "[%d]" % t.array_size
                t = t.element.canonical
            out.append("    %s %s%s;" % (re.sub(r"^const ", "", self.type_text(t)) if not t.is_pointer else self.type_text(t), self.safe(name), dims))
        intro = src.match(src.next(s, "[").start)
        body = lam.expr.kids[-1]
        fn = next((x for x in self.functions.values() if x.variants and any(i.parent.usr == lam.closure.usr for i in x.instances)), None)
        for v in fn.variants.values() if fn else ():
            for c in v.samples:
                if c.parent.usr != lam.closure.usr:
                    continue
                e = Edits().merged(v.edits)
                self.call_edits(v, e)
                self.literal_edits(v, e)
                fl = self.editor(v, c)
                fl.header_params(c)
                paren = next((t for t in src.between(intro, body.start[1]) if t.text == "("), None)
                params = ""
                if paren:
                    for p in c.args:            # (auto i): each call has its own type
                        for t in src.between(p.start[1], p.location[1] if p.name else p.end[1]):
                            if t.text == "auto":
                                fl.edits.replace(t.start, t.end, self.type_text(strip(p.type)))
                    params = self.render(f, paren.end, src.match(paren.start) - 1, fl.edits)
                hidden = ", ".join(self.hidden_param(h) for h in self.hidden_sorted(v))
                ret = self.with_names(self.type_text(c.result, v.ret), key_in(v.ret))
                constants = "".join(" const %s %s = %s;" % (self.type_text(t).replace("const ", ""), n, self.constant(t, x)) for n, (t, x) in sorted(v.constants.items()))
                out.append("    %s operator()(%s)%s%s {%s%s" % (ret, ", ".join(x for x in (hidden, params) if x), " const" if c.is_const_method else "", " " + v.this if v.this not in (None, "thread") else "",
                                                               constants, self.render(f, body.start[1] + 1, body.end[1], e)))
        out = list(dict.fromkeys(out))
        return "// the lambda in %s, line %d\n%s\n};" % (os.path.basename(f), self.src(f).line(s), "\n".join(out))

    def constant(self, t, value):
        if strip(t).spelling.endswith("double"):
            return "F64(%r, 0x%016xul)" % (float(value), struct.unpack("<Q", struct.pack("<d", value))[0])
        return "%rf" % value if isinstance(value, float) else str(value)

    def editor(self, v, cursor):
        """writes memory spaces into declarations, outside the analysis"""
        fl = Flow.__new__(Flow)
        fl.unit, fl.fn, fl.variant, fl.cursor = self, v.fn, v, cursor
        fl.edits, fl.in_macro = Edits(), []
        return fl

    def signature_edits(self, v, cursor):
        """spaces, hidden parameters, `this` qualifier and new name for one declaration of a function"""
        fl = self.editor(v, cursor)
        real = v.fn.item
        fl.fn = v.fn
        saved, v.fn.item = v.fn.item, None
        fl.edit = lambda f, s, t, x: fl.edits.replace(s, t, x)
        fl.header(cursor)
        v.fn.item = saved or real
        e = fl.edits
        f = cursor.start[0]
        src = self.src(f)
        name = cursor.name.split("<")[0]
        at = cursor.location[1]
        new = self.operator_name(cursor) if (name.startswith("operator") and v.fn.loc in self.vec_ops and not self.vec_ops[v.fn.loc]) else self.renamed(cursor) if not v.fn.is_method else None
        if v.fn.is_ctor and v.shape:
            new = self.new_names(v.shape).get(name)
        if new:
            end = at + len(name) if src.text[at:at + len(name)] == name else src.next(at, "(").start
            e.replace(at, end, new)
        op = at + len("operator()") if name == "operator()" else at + len(name)
        paren = src.next(op, "(")
        close = src.match(paren.start)
        hs = self.hidden_sorted(v) if not v.fn.kernel else []
        if hs:
            e.insert(paren.end, ", ".join(self.hidden_param(h) for h in hs) + (", " if cursor.params else ""), first=True)
            if src.text[paren.end:close - 1].strip() == "void":
                e.replace(paren.end, close - 1, "")
        if v.fn.is_method and not v.fn.is_ctor and v.this and v.this != "thread":
            t = src.next(close)
            while t and t.text in ("const", "noexcept", "override", "final"):
                close = t.end
                t = src.next(close)
            e.insert(close, " " + v.this)
        return e

    def function_text(self, v):
        """a helper or method, complete"""
        c = v.samples[0]
        pattern = self.pattern(c)
        f, start = pattern.start[:2]
        end = pattern.end[1]
        e = Edits().merged(v.edits)
        self.call_edits(v, e)
        self.literal_edits(v, e)
        written = c
        if c.params and pattern.params and not (start <= c.params[0].start[1] < end):
            written = pattern           # clang gives the parameters of a class template's method where the class declares them
        e = e.merged(self.signature_edits(v, written))
        self.drop_untaken(v, pattern, e)
        return self.render(f, start, end, e)

    def drop_untaken(self, v, pattern, e):
        """an `if constexpr` branch that no instantiation uses was never analysed, so it cannot be printed"""
        if pattern.kind != "FunctionTemplate" and v.samples[0].parent.kind not in RECORDS:
            return
        src = self.src(pattern.start[0])
        starts = None
        for x in pattern.walk():
            if x.kind != "IfStmt":
                continue
            t = src.next(x.start[1] + 2)
            if not t or t.text != "constexpr":
                continue
            if starts is None:
                starts = {y.start[1] for s in v.samples for y in s.walk()}
            for b in x.kids[1:]:
                s, t = b.start[1], b.end[1]
                if not any(s <= q < t for q in starts):
                    e.items = [i for i in e.items if not (s <= i[0] and i[1] <= t)]
                    e.replace(s, t, "{}" if src.text[t - 1] == "}" else "")

    def prototype(self, v, cursor):
        f, s = cursor.start[:2]
        e = self.signature_edits(v, cursor)
        end = cursor.end[1]
        body = [k for k in cursor.kids if k.kind == "CompoundStmt"]
        return self.render(f, s, body[0].start[1] if body else end, e).rstrip() + ";"

    def variants_in_order(self, fn, only=lambda v: True):
        out, seen = [], set()
        for v in filter(only, fn.variants.values()):
            t = self.function_text(v)
            if t not in seen:
                seen.add(t)
                out.append((v, t))
        return out

    # ---------------------------------------------------------------- kernels
    def modified(self, cursor):
        """parameters the kernel writes to or takes the address of"""
        out = set()

        def root(e):
            while e.kind in ("ParenExpr", "UnexposedExpr") and e.kids:
                e = e.kids[-1]
            if e.kind == "DeclRefExpr":
                return e.referenced.location[:2]
            if e.kind == "MemberRefExpr" and e.kids and not e.kids[0].type.is_pointer:
                return root(e.kids[0])
            if e.kind == "ArraySubscriptExpr" and e.kids:
                return root(e.kids[0])
            return None
        for x in cursor.walk():
            r = None
            if x.kind == "UnaryOperator" and x.unary_op in ("&", "++", "--", "post++", "post--"):
                r = root(x.kids[0])
            elif (x.kind == "BinaryOperator" and x.binary_op == "=") or x.kind == "CompoundAssignOperator":
                r = root(x.kids[0])
            elif x.kind == "VarDecl" and x.type.is_reference and x.kids:
                r = root(x.kids[-1])
            elif x.kind == "LambdaExpr":
                for y in x.walk():
                    if y.kind == "DeclRefExpr":
                        out.add(y.referenced.location[:2])
            elif x.kind == "CallExpr" and not x.referenced.null:
                for a, p in zip(x.args, x.referenced.args):
                    if p.type.is_reference and not p.type.canonical.pointee.const:
                        out.add(root(a))
            if r:
                out.add(r)
        return out

    def kernel_text(self, v):
        c = v.samples[0]
        f = c.start[0]
        src = self.src(f)
        e = Edits().merged(v.edits)
        self.call_edits(v, e)
        self.literal_edits(v, e)
        sig = self.signature_edits(v, c)
        mod = self.modified(c)
        params, prologue, info = [], [], []
        for i, p in enumerate(c.args):
            name = p.name or "arg%d" % i
            mname = self.safe(name)
            slot = " [[buffer(%d)]]" % i
            s = p.start[1]
            if p.type.is_pointer or p.type.is_array:
                toks = src.between(s, p.end[1])
                nm = next((t for t in toks if t.start == p.location[1]), None)
                pre = self.render(f, s, p.location[1] if p.name else p.end[1], sig).rstrip()
                pre = re.sub(r"\*\s*const$", "*", pre)
                after = src.next(p.location[1] + len(name)) if nm else None
                if after and after.text == "[" and after.start < p.end[1]:
                    inner = (p.type.canonical.element if p.type.is_array else p.type.canonical.pointee).canonical
                    dims = ""
                    while inner.is_array:
                        dims += "[%d]" % inner.array_size
                        inner = inner.element.canonical
                    params.append("%s (*%s%s)%s" % (pre, mname, slot, dims) if dims else "%s* %s%s" % (pre, mname, slot))
                elif pre.endswith("(*") or "(" in pre:
                    tail = self.render(f, p.location[1] + len(name), p.end[1], sig)
                    params.append("%s%s%s%s" % (pre, mname, slot, tail))
                else:
                    params.append("%s %s%s" % (pre, mname, slot))
                info.append((i, name, "buffer", p.type.spelling))
            else:
                ty = self.render(f, s, p.location[1] if p.name else p.end[1]).strip()
                ty = re.sub(r"^const\s+|\s+const$", "", ty)
                if (is_scalar(p.type) or is_vector(p.type)) and p.location[:2] not in mod:
                    params.append("constant %s& %s%s" % (ty, mname, slot))
                else:
                    params.append("constant %s& %s_in%s" % (ty, mname, slot))
                    prologue.append("%s %s = %s_in;" % (ty, mname, mname))
                info.append((i, name, "value", p.type.spelling))
        n = len(c.args)
        hs = self.hidden_sorted(v)
        extra = sum(1 for h in hs if h[0] == "global" or h == ("extra", "guard"))
        v.packed = n + extra > 31
        pack = ""
        if v.packed:
            params, prologue, pack = self.pack_arguments(v, c, params, prologue)
            n = 1
        v.symbols = []
        dynamic, late = [], []
        for h in hs:
            if h[0] == "global":
                g = self.globals[h[1]]
                params.append(self.declare(g, self.global_space(g), " [[buffer(%d)]]" % n, name=self.hidden_name(h)))
                info.append((n, g.name, "file-scope variable", g.type.spelling))
                v.symbols.append(g)
                n += 1
        for h in hs:
            if h[0] == "shared":
                g = self.globals[h[1]]
                if g.type.canonical.kind == 114:
                    if dynamic:
                        prologue.insert(0, "%s = (%s)%s;" % (self.hidden_param(h), self.declare(g, "threadgroup").rsplit(" ", 1)[0], dynamic[0]))
                    else:
                        params.append(self.declare(g, "threadgroup", " [[threadgroup(0)]]", name=self.hidden_name(h)))
                        dynamic.append(self.hidden_name(h))
                else:
                    prologue.insert(0, self.declare(g, "threadgroup", ref=False, name=self.hidden_name(h)) + ";")
            elif h == ("extra", "guard"):
                params.append("device atomic_uint* runaway [[buffer(%d)]]" % n)
                n += 1
                if self.has_barrier(c):             # all threads of a block have to leave together
                    late.append("uint c2m_index [[thread_index_in_threadgroup]]")
                    prologue.insert(0, "threadgroup uint c2m_stopped;")
                    prologue.insert(1, "c2m::guard c2m_guard = {runaway, 0, 0}; if (c2m_guard.stopped(c2m_stopped, c2m_index)) return;")
                else:
                    prologue.insert(0, "c2m::guard c2m_guard = {runaway, 0, 0}; if (c2m_guard.tripped()) return;")
            elif h == ("extra", "votes"):
                prologue.insert(0, "threadgroup atomic_uint votes[1];")
        v.dynamic = bool(dynamic)
        for h in hs:
            if h[0] == "builtin":
                params.append(BUILTIN_ATTR[h[1]])
        params += late
        if n > 31:
            self.diags.add("C2M110", self.where(f, c.start[1]), "%s binds %d buffers" % (v.fn.name, n), v.fn.name)
        body = [k for k in c.kids if k.kind == "CompoundStmt"][0]
        text = self.render(f, body.start[1] + 1, body.end[1], e)
        head = ""
        pattern = self.pattern(c)
        if pattern.kind == "FunctionTemplate":
            ps = pattern.start[1]
            m = src.next(ps, "<")
            depth, end = 0, m.end
            for t in src.between(m.start, len(src.text)):
                depth += {"<": 1, ">": -1, ">>>": -3}.get(t.text, 0)
                if depth <= 0:
                    end = t.end
                    break
            head = self.render(f, ps, end) + "\n"
        name = self.kernel_name(v.fn)
        out = pack + "%skernel void %s(\n    %s)\n{" % (head, name, ",\n    ".join(params))
        self.drop_untaken(v, pattern, e)
        text = self.render(f, body.start[1] + 1, body.end[1], e)
        out += "".join("\n    " + p for p in prologue) + text
        v.info = info
        v.names = []
        for s in v.samples:
            if s.template.null:
                v.names.append((name, []))
                continue
            types = s.template_types
            args = [a if t is None else self.host_type(t) for a, t in zip(s.template_args, types)]
            host = variant_name(name, args)
            margs = ", ".join(self.template_argument(c.template, i, a) for i, a in enumerate(args))
            line = "template [[host_name(\"%s\")]] kernel decltype(%s<%s>) %s<%s>;" % (host, name, margs, name, margs)
            lams = [self.lambda_of(t) for t in types if t is not None and self.lambda_of(t)]
            if any("(lambda at" in a for a in args if a) or any(lam.problem for lam in lams):
                self.diags.add("C2M115", self.where(*lams[0].expr.start[:2]) if lams else self.where(f, c.start[1]), next((lam.problem for lam in lams if lam.problem), "it is part of another type"), v.fn.name)
            elif lams:                          # after the lambda, which is further down than the kernel
                self.with_lambdas.append((max([self.item_at(lam.expr.start[:2]) for lam in lams] + [v.fn.item], key=lambda i: i.key), line))
            else:
                out += "\n" + line
            v.names.append((host, args))
        return out

    def template_argument(self, template, i, a):
        """an enum or bool parameter does not accept a plain number"""
        ps = [k for k in template.kids if k.kind in ("TemplateTypeParameter", "NonTypeTemplateParameter", "TemplateTemplateParameter")]
        a = re.sub(r"\(anonymous namespace\)::", "", a or "")
        if i < len(ps) and ps[i].kind == "NonTypeTemplateParameter":
            t = ps[i].type.canonical
            if t.kind == 106:
                return "%s(%s)" % (self.retoken(t.spelling), a)
            if t.spelling == "bool":
                return "true" if a != "0" else "false"
            return a
        return self.retoken(a)

    def layout_checks(self):
        """the host and the GPU must agree on the size of every struct they share"""
        out = {}

        def add(t):
            t = strip(t)
            while t.is_pointer:
                t = strip(t.pointee)
            if t.is_record and t.size > 0 and self.is_project(t.decl.location[0]):
                name = self.type_text(t)
                if "(" not in name:
                    out[name] = t.size
        for v in self.reached:
            if v.fn.kernel:
                for c in v.samples:
                    for p in c.args:
                        add(p.type)
                for g in getattr(v, "symbols", []):
                    add(g.type)
        if not out:
            return ""
        return "\n// the host code was compiled with these sizes\n" + "".join("static_assert(sizeof(%s) == %d, \"%s has a different layout on the host\");\n" % (n, s, n) for n, s in sorted(out.items()))

    def pack_arguments(self, v, c, params, prologue):
        """Metal binds 31 buffers at most: with more, all arguments travel in one struct"""
        name = self.kernel_name(v.fn) + "_arguments"
        fields, locals_, size, widest = [], [], 0, 8
        for p, text in zip(c.args, params):
            decl = re.sub(r" ?\[\[buffer\(\d+\)\]\]", "", text)
            m = re.match(r"constant (.*)& (\w+)$", decl, re.S)
            ptr = p.type.is_pointer or p.type.is_array
            a, b = (8, 8) if ptr else (p.type.align, p.type.size)
            size = (size + a - 1) // a * a + b
            widest = max(widest, a)
            if m:
                fields.append("%s %s;" % (m.group(1), m.group(2)))
                locals_.append("%s = arguments.%s;" % (decl, m.group(2)))
            else:
                fields.append(decl + ";")
                field = self.safe(p.name or "arg")
                locals_.append("%s = arguments.%s;" % (decl, field))
        size = (size + widest - 1) // widest * widest
        struct_ = "struct %s {\n    %s\n};\nstatic_assert(sizeof(%s) == %d, \"the host packs these arguments in the same way\");\n" % (name, "\n    ".join(fields), name, size)
        return ["constant %s& arguments [[buffer(0)]]" % name], locals_ + prologue, struct_

    def name_kernels(self):
        """two kernels can share a name in C++; a Metal library needs them apart"""
        self._kernel_names, used = {}, {}
        for k in self.kernels:
            loc = k.location[:2]
            if loc in self._kernel_names:
                continue
            n = self.renamed(k) or k.name.split("<")[0]
            used[n] = used.get(n, 0) + 1
            self._kernel_names[loc] = n if used[n] == 1 else "%s_%d" % (n, used[n])

    def kernel_name(self, fn):
        return self._kernel_names.get(fn.loc) or self.renamed(fn.cursor) or fn.name

    # ---------------------------------------------------------------- types and variables
    def alias_text(self, name, key):
        """`using Floats = View<float>`: a name that cannot stand for a second version of the struct, so the struct itself is written"""
        for i in self.items:
            if i.kind == "type" and i.name == name and i.cursors[0].kind in ("TypedefDecl", "TypeAliasDecl"):
                d = record_of(i.cursors[0].type)
                if d is not None and d.location[:2] == key.decl.location[:2] and self.new_names(key):
                    return self.with_names(self.type_text(i.cursors[0].type), key)
        return None

    def versions(self, it):
        """for a struct used with several kinds of memory: each combination, the original name first"""
        for c in it.cursors:
            if c.kind in RECORDS:
                keys = {suffix(k): k for k in self.shape_names.values() if k.decl.location[:2] == c.location[:2]}
                if keys:
                    return keys
        return {}

    def record_text(self, it, key=None):
        """key: which version of a struct that exists in several"""
        src = self.src(it.file)
        shape = self.shape_of(key.decl).fill(key) if key is not None else None
        top = [c for c in it.cursors if c.kind in RECORDS]
        mine = {f.location[:2] for c in top for f in self.record_fields(c)} if shape else ()
        e = Edits()
        skip, bases = [], []

        def visit(c):
            for k in c.kids:
                f, s, _ = k.start
                if f != it.file:
                    continue
                if k.kind in FUNCS:
                    self._method(k, e, skip, c, key if c in top else None)
                elif k.kind == "FriendDecl":
                    t = src.next(k.end[1])
                    skip.append((s, t.end if t and t.text == ";" else k.end[1]))
                elif k.kind == "FieldDecl":
                    at = k.location[:2]
                    lv = shape.fields.get(at) if at in mine else None
                    fields.setdefault(s, []).append((k, lv or self.fields.get(at) or [None] * levels_of(k.type)))
                elif k.kind == "VarDecl":
                    t = src.next(s)
                    while t.text in ("static", "constexpr", "inline"):
                        t = src.next(t.end)
                    e.insert(t.start, "constant ")
                elif k.kind in RECORDS:
                    visit(k)
                elif k.kind == "C++ base class specifier":
                    bases.append((c, k))
        fields = {}
        for c in it.cursors:
            if c.kind in RECORDS:
                visit(c)
                for group in fields.values():
                    if any(lv for _k, lv in group):
                        fl = Flow.__new__(Flow)
                        fl.unit, fl.in_macro, fl.edit = self, [], lambda f, a, b, x: e.replace(a, b, x)
                        fl._declarators([k for k, _lv in group], [lv for _k, lv in group])
                fields.clear()
            elif c.kind in ("TypedefDecl", "TypeAliasDecl") and levels_of(c.type) and not any(k.kind in RECORDS for k in it.cursors):
                eq = src.next(it.start, "=")
                if c.kind == "TypeAliasDecl" and eq:
                    self._place(e, it.file, src.next(eq.end).start, it.end - 1, [None] * 4)
                else:
                    self._place(e, it.file, src.next(src.next(it.start).end).start, c.location[1], [None] * 4)
        named = [c for c in it.cursors if c.kind == "TypedefDecl"]
        if len(named) > 1 and len(named) == len(it.cursors) and any(levels_of(c.type) for c in named) and not any(c.type.canonical.is_array for c in named):
            return "\n".join("typedef %s %s;" % (self.type_text(c.type), self.word_for(c.name)) for c in named)        # `typedef int *a, b;`
        self._flatten(it, bases, e, key)
        for c in it.cursors:
            if any(k.kind == "CXXMethod" and k.is_virtual for k in c.kids):
                self.diags.add("C2M102", self.where(it.file, it.start), "%s has virtual functions" % it.name)
            if c.kind == "TypedefDecl" and levels_of(c.type) and any(k.kind in RECORDS for k in it.cursors):
                star = next((t for t in src.between(max(k.end[1] for k in it.cursors if k.kind in RECORDS), c.location[1]) if t.text == "*"), None)
                if star and sum(1 for k in it.cursors if k.kind == "TypedefDecl") == 1:
                    e.insert(src.next(it.start, "typedef").end, " device")
        if any(k.kind == "FriendDecl" for c in it.cursors if c.kind in RECORDS for k in c.kids):
            for t in src.between(it.start, it.end):
                if t.text in ("private", "protected"):
                    e.replace(t.start, t.end, "public")          # its friends are printed as ordinary functions
        for c in it.cursors:
            self._shared_ctor(it, c, e, key)
        for s, t in skip:
            # take the blank space before it too
            b = s
            while src.text[b - 1] in " \t":
                b -= 1
            if src.text[b - 1] == "\n":
                b -= 1
            e.items = [x for x in e.items if not (s <= x[0] and x[1] <= t)]
            e.replace(b, t, "")
        names = self.new_names(key) if key is not None else {}
        for c in top if names else ():          # its own name: after `struct`, and after the closing brace of a typedef
            for t in src.between(it.start, it.end):
                if t.text in names and (t.start < src.next(c.location[1], "{").start or t.start >= c.end[1]):
                    e.replace(t.start, t.end, names[t.text])
        return self.render(it.file, it.start, it.end, e)

    def _flatten(self, it, bases, e, key=None):
        """Metal has no derived classes: copy the members of simple bases into the class"""
        src = self.src(it.file)
        done = set()
        for c, k in bases:
            t = k.type.canonical
            d = t.decl if t.decl.definition.null else t.decl.definition
            base = self.item_at(d.location[:2]) if self.is_project(d.location[0]) else None
            text = self.src(it.file).text[k.start[1]:k.end[1]]
            fn = [self.functions.get((x if x.definition.null else x.definition).location[:2]) for x in d.kids if x.kind == "CXXConstructor"]
            simple = base is not None and t.is_record and d.kind in ("StructDecl", "ClassDecl") and c.kind in ("StructDecl", "ClassDecl") and "virtual" not in text and not any(f and f.variants for f in fn)
            if not simple:
                self.diags.add("C2M102", self.where(it.file, k.start[1]), "%s derives from %s" % (it.name, t.spelling))
                continue
            brace = src.next(k.end[1], "{")
            if c.location[:2] not in done:
                done.add(c.location[:2])
                colon = src.next(c.location[1], ":")
                e.replace(colon.start, brace.start, "")
            part = self.part(self.shape_of(key.decl).fill(key), d).key(True) if key is not None and self.is_split(d) else None
            body = self.record_text(base, part)
            inner = body[body.index("{") + 1:body.rindex("}")].strip()
            e.insert(brace.end, "\n    // from %s\n    %s%s%s\n    // end of %s\n   " % (base.name, "public:\n    " if c.kind == "ClassDecl" else "", inner, "\n    private:" if c.kind == "ClassDecl" else "", base.name))

    def _shared_ctor(self, it, c, e, key=None):
        """a class with constructors needs an extra empty one to be declared in threadgroup memory"""
        if c.kind not in RECORDS or not any(k.kind == "CXXConstructor" for k in c.kids):
            return
        used = False
        for g in self.globals.values():
            if "attribute(shared)" in g.attrs and strip(g.type).decl.location[:2] == c.location[:2]:
                used = True
        for v in self.reached:
            for x in v.samples[0].walk():
                if x.kind == "VarDecl" and "attribute(shared)" in x.attrs and strip(x.type).decl.location[:2] == c.location[:2]:
                    used = True
        if used:
            src = self.src(it.file)
            brace = src.next(c.location[1], "{")
            e.insert(brace.end, " public: %s() threadgroup {}" % (self.new_names(key).get(c.name, c.name) if key is not None else c.name))

    def _place(self, e, file, s, stop, lv):
        fl = Flow.__new__(Flow)
        fl.unit, fl.in_macro = self, []
        fl.edit = lambda f, a, b, x: e.replace(a, b, x)
        fl.place(file, s, stop, list(lv))

    def _method(self, k, e, skip, owner, key):
        f, s, _ = k.start
        src = self.src(f)
        end = k.end[1]
        d = k.definition if not k.definition.null else k
        text = src.text[s:end]
        if re.search(r"=\s*default$", text):
            return
        t = src.next(end)
        stop = t.end if t and t.text == ";" else end
        fn = self.functions.get(d.location[:2])
        fits = lambda v: key is None or v.shape is None or suffix(v.shape) == suffix(key)
        if fn is None or not any(fits(v) for v in fn.variants.values()) or re.search(r"=\s*delete$", text):
            skip.append((s, stop))
            return
        if k.is_definition:
            parts = [t for _, t in self.variants_in_order(fn, fits)]
        else:
            parts = []
            for v in filter(fits, fn.variants.values()):
                p = self.prototype(v, k)
                if p not in parts:
                    parts.append(p)
            end = stop
        indent = re.search(r"[ \t]*$", src.text[:s]).group()
        e.replace(s, end, ("\n" + indent).join(parts))

    def variable_text(self, it):
        """a file-scope constant"""
        src = self.src(it.file)
        c = next((x for x in it.cursors if x.kind == "VarDecl"), it.cursors[0])
        e = Edits()
        toks = src.between(it.start, c.location[1])
        drop = {"static", "const", "inline", "extern", "__device__", "__constant__", "__host__", "__forceinline__"}
        stars = [t for t in toks if t.text == "*"]
        keep_const = bool(stars)
        first = None
        for t in toks:
            if t.text in drop and not (t.text == "const" and keep_const):
                end = t.end
                while src.text[end:end + 1] in " \t\n":
                    end += 1
                e.replace(t.start, end, "")
            elif first is None and t.text != "constexpr":
                first = t.start
        if first is None:
            first = c.location[1]
        one = [x for x in it.cursors if x.kind == "VarDecl"]
        eq = src.next(c.location[1], "=")
        if len(one) == 1 and c.type.canonical.spelling in ("const double", "double") and c.float_value is not None and eq and eq.end < it.end:
            bits = struct.unpack("<Q", struct.pack("<d", c.float_value))[0]
            return "constant f64 %s = F64(%s, 0x%016xul);" % (c.name, " ".join(src.text[eq.end:it.end].rstrip("; \n").split()).replace(",", " "), bits)
        if any(strip(x.type).spelling == "double" for x in it.cursors if x.kind == "VarDecl"):
            for x in it.cursors:
                for y in x.walk():
                    if y.kind == "FloatingLiteral" and y.start[0] == it.file:
                        t = src.next(y.start[1])
                        if t.kind == "number" and t.start == y.start[1] and y.float_value is not None:
                            bits = struct.unpack("<Q", struct.pack("<d", y.float_value))[0]
                            e.replace(t.start, t.end, "F64(%s, 0x%016xul)" % (t.text, bits))
        if stars:
            self._place(e, it.file, first, c.location[1], ["constant"] * len(stars))
            e.insert(stars[-1].end, " constant ")
        else:
            e.insert(first, "constant ")
        return self.render(it.file, it.start, it.end, e)

    def macro_text(self, it):
        return self.render(it.file, it.start, it.end)

    # ---------------------------------------------------------------- the file
    def comment_before(self, it):
        """the comment directly above an item, without leaving a file header behind"""
        src = self.src(it.file)
        toks = src.tokens
        i = src.index_at(it.start) - 1
        start = it.start
        while i >= 0 and toks[i].kind == "comment" and src.text[toks[i].end:start].count("\n") <= 1 and src.text[toks[i].end:start].strip() == "":
            if "\n" not in src.text[toks[i - 1].end if i else 0:toks[i].start] and i:
                break
            start = toks[i].start
            i -= 1
        return src.text[start:it.start].rstrip() + "\n" if start < it.start else ""

    def _print_versions(self, several, pieces):
        """structs that point to different memory in different places: print the versions that the code printed so far uses, and those they use"""
        words, done = {t.text for _, _, p in pieces for t in lex(p) if t.kind == "ident"}, {}
        while True:
            new = []
            for it in several:
                names = [n for c in it.cursors if c.kind in RECORDS or c.kind == "TypedefDecl" for n in [c.name.split("<")[0]]]
                keys = dict({"": None}, **self.versions(it))
                for x, key in sorted(keys.items()):
                    if (id(it), x) not in done and any(n + x in words for n in names):
                        if key is None:
                            d = next((c for c in it.cursors if self.is_split(c)), None) or next((record_of(c.type) for c in it.cursors if c.kind == "TypedefDecl"), None)
                            key = self.shape_of(d).everywhere("device").key(True) if d is not None else None
                        done[(id(it), x)] = text = self.record_text(it, key)
                        new.append(text)
            if not new:
                break
            words |= {t.text for p in new for t in lex(p) if t.kind == "ident"}
        for it in several:
            mine = [x for i, x in done if i == id(it)]
            if mine:
                pieces.append((it, "type", "\n".join(done[(id(it), x)].strip() for x in sorted(mine))))
            if len(mine) > 1:
                name = next(c.name.split("<")[0] for c in reversed(it.cursors) if c.kind in RECORDS or c.kind == "TypedefDecl")
                self.diags.add("C2M012", self.where(it.file, it.start), ", ".join(name + x for x in sorted(mine)))
        return done

    def _print_usings(self, versions, pieces):
        """`using a::name`, where the name is something that was printed"""
        printed = {id(it) for it, _, _ in pieces}
        for it in self.items:
            if it.kind != "using" or it.cursors[0].kind != "UsingDeclaration":
                continue
            refs = [k for k in it.cursors[0].kids if k.kind == "OverloadedDeclRef"]
            lines = []
            for d in (refs[0].candidates if refs else []):
                there = [self.item_at(c.location[:2]) for c in (d, d.definition) if not c.null and self.is_project(c.location[0])]
                there = next((x for x in there if x is not None and id(x) in printed), None)
                if there is None:
                    continue
                text = self.render(it.file, it.start, it.end).strip()
                for x in sorted(x for i, x in versions if i == id(there)) or [""]:
                    line = re.sub(r"\s*;$", x + ";", text)
                    if line not in lines:
                        lines.append(line)
            if lines:
                pieces.append((it, "using", "\n".join(lines)))

    def metal_source(self):
        before = len(self.diags.items)
        text = self._metal_source()
        # remarks about the kit's own headers are of no use to anyone
        self.diags.items[before:] = [d for d in self.diags.items[before:] if d in self.diags.blocking or not (d[1][0] or "").startswith(KIT)]
        return text

    def _metal_source(self):
        self.collect_needs()
        pieces = []
        special = {}
        for fn in self.functions.values():
            if fn.variants and self.explicit(fn.cursor) and not fn.is_method:
                special.setdefault(fn.cursor.template.location[:2], []).extend(fn.variants.values())
        self.name_kernels()
        several, self.with_lambdas = [], []
        for lam in self.lambdas.values():
            lam.name = self.lambda_name(lam)
            if not lam.problem:
                pieces.append((self.item_at(lam.expr.start[:2]), "lambda", self.lambda_text(lam)))
        for it in self.items:
            if it.kind == "func":
                for c in it.cursors:
                    d = c.definition if not c.definition.null else c
                    fn = self.functions.get(d.location[:2])
                    if c.kind == "FunctionTemplate" and c.location[:2] in special:
                        done = []          # explicit specializations need the primary template declared first
                        for v in special[c.location[:2]]:
                            p = self.prototype(v, c)
                            if p not in done:
                                done.append(p)
                        pieces.append((it, "func", "\n".join(done)))
                    if not fn or not fn.variants:
                        continue
                    if fn.name.startswith("operator") and self.vec_ops.get(fn.loc) is True:
                        continue
                    if c.is_definition:
                        if fn.kernel:
                            vs = list(fn.variants.values())
                            pieces.append((it, "kernel", self.kernel_text(vs[0])))
                        else:
                            vs = self.variants_in_order(fn)
                            if len(vs) > 1:
                                self.diags.add("C2M003", self.where(it.file, it.start), "%s: %s" % (fn.name, ", ".join(sorted({self.memory_of(v) for v, _ in vs}))))
                            pieces.append((it, "func", "\n".join(t for _, t in vs)))
                    elif not fn.kernel:
                        done = []
                        for v in fn.variants.values():
                            p = self.prototype(v, c)
                            if p not in done:
                                done.append(p)
                        pieces.append((it, "func", "\n".join(done)))
            elif it.needed and it.kind == "type":
                if any(self.is_split(c) for c in it.cursors if c.kind in RECORDS) or any(self.is_split(record_of(c.type)) for c in it.cursors if c.kind == "TypedefDecl"):
                    several.append(it)
                else:
                    pieces.append((it, "type", self.record_text(it)))
            elif it.needed and it.kind == "var":
                if any(c.location[:2] in self.globals for c in it.cursors):
                    continue
                pieces.append((it, "var", self.variable_text(it)))
            elif it.kind == "using" and it.cursors[0].kind != "UsingDeclaration":
                t = self.src(it.file).text[it.start:it.end]
                names = re.findall(r"\w+", t)
                if names and (any(names[-1] in p[0].ns for p in pieces) or {"cooperative_groups", "cub"} & set(names)) and "std" not in names:
                    pieces.append((it, "using", self.render(it.file, it.start, it.end)))
        pieces += [(it, "lambda", line) for it, line in self.with_lambdas]
        self._print_usings(self._print_versions(several, pieces), pieces)
        for v in self.reached:
            for code, where, detail in v.diags:
                self.diags.add(code, where, detail, v.fn.name if v.fn.kernel else None)
        # macros: those whose names appear in what was printed, and those they use in turn
        used, todo = set(), [t.text for _, _, p in pieces for t in lex(p) if t.kind == "ident"]
        while todo:
            n = todo.pop()
            if n in self.macros and n not in used:
                used.add(n)
                for it in self.macros[n]:
                    todo += [t.text for t in lex(self.src(it.file).text[it.start:it.end]) if t.kind == "ident"]
        many = {}
        for n in used:
            for it in self.macros[n]:
                text = self.macro_text(it)
                if re.match(r"#\s*define\s+\w+\s*(?:inline|static|__\w+__|\s)*$", self.src(it.file).text[it.start:it.end]) and n not in ("inline",):
                    pass
                if many.get(n):
                    text = "#undef %s\n%s" % (n, text)
                many[n] = True
                pieces.append((it, "macro", text))
        pieces.sort(key=lambda p: p[0].key)
        out, ns, last_file = [], (), None
        for it, kind, text in pieces:
            want = it.ns if kind not in ("macro", "lambda") else ()
            if kind == "kernel":                    # Metal has no kernels in unnamed namespaces
                want = tuple(n for n in want if n)
            if want != ns:
                if ns:
                    out.append("}  // namespace %s\n" % "::".join(ns) if any(ns) else "}  // namespace\n")
                    out[-1] = "}" * (len(ns) - 1) + out[-1]
                if want:
                    out.append(" ".join("namespace %s{" % (n + " " if n else "") for n in want) + "\n")
                ns = want
            if it.file != last_file and (it.file != self.path or last_file):
                out.append("\n// ---- %s\n" % os.path.basename(it.file))
            last_file = it.file
            if kind in ("kernel", "func"):
                out.append("\n" + self.comment_before(it) + text.strip() + "\n")
            elif kind == "type":
                out.append("\n" + self.comment_before(it) + text.strip() + "\n")
            elif kind == "lambda":
                out.append(("\n" if text.startswith("//") else "") + text + "\n")
            else:
                out.append(text.strip() + "\n")
        if ns:
            out.append("}" * len(ns) + "\n")
        given = []
        text = "".join(out)
        for a in self.args:                     # macros from the command line (-Dreal=float) that the code relies on
            m = re.match(r"-D(\w+)(?:=(.*))?$", a, re.S)
            if m and re.search(r"\b%s\b" % m.group(1), text):
                given.append("#define %s %s\n" % (m.group(1), self.retoken(m.group(2)) if m.group(2) is not None else "1"))
        text = "".join(given) + pointers_in_angles(text) + self.layout_checks()
        if any(d[0] == "C2M118" for v in self.reached for d in v.diags):
            text += "\n#error \"C2M118: recursive functions give wrong results in Metal; see PORTING.md\"\n"
        doubles = bool(re.search(r"\bf64", text))
        if doubles:
            f, l = self.path, 1
            for v in self.reached:
                if v.double:
                    self.diags.add("C2M002", self.where(v.fn.file, v.samples[0].start[1]), "%s" % v.fn.name, v.fn.name if v.fn.kernel else None)
        for v in self.reached:
            if v.literals and not v.double:
                self.diags.add("C2M001", self.where(v.fn.file, v.samples[0].start[1]), v.fn.name)
            if "warp" in v.flags and v.fn.kernel:
                self.diags.add("C2M006", self.where(v.fn.file, v.samples[0].start[1]), v.fn.name, v.fn.name)
            if v.fn.kernel:
                c = v.samples[0]
                waits = [x.start[1] for x in c.walk() if x.kind == "CallExpr" and self.has_barrier(x)]
                for x in c.walk():
                    if waits and x.kind == "ReturnStmt" and x.start[1] < max(waits):
                        self.diags.add("C2M011", self.where(x.start[0], x.start[1]), v.fn.name, v.fn.name)
                        break
            if "clock" in v.flags:
                self.diags.add("C2M008", self.where(v.fn.file, v.samples[0].start[1]), v.fn.name)
            if v.fn.kernel and any(h[0] == "global" for h in v.hidden):
                self.diags.add("C2M004", self.where(v.fn.file, v.samples[0].start[1]), "%s: %s" % (v.fn.name, ", ".join(self.hidden_name(h) for h in v.hidden if h[0] == "global")), v.fn.name)
            if v.fn.name != (self.renamed(v.samples[0]) or v.fn.name):
                self.diags.add("C2M005", self.where(v.fn.file, v.samples[0].start[1]), "%s is now %s" % (v.fn.name, self.renamed(v.samples[0])))
        if any(self.vec_ops.values()):
            self.diags.add("C2M009", (self.path, 1), "%d operators" % sum(1 for x in self.vec_ops.values() if x))
        steps = next((a.split("=")[1] for a in self.args if a.startswith("-DC2M_MAX_STEPS=")), None)
        limit = "#define C2M_MAX_STEPS %s\n" % steps if steps and self.guard else ""
        head = "// Metal version of %s, written by cuda2metal. Yours to edit.\n%s#include \"cuda2metal_device.h\"\n" % (os.path.basename(self.path), limit)
        if doubles:
            head += "#include \"cuda2metal_double.h\"\n"
        self.uses_double = doubles
        return head + text


def pointers_in_angles(text):
    """kind<int*>(), decay_t<const T&>: Metal wants to know the memory of a pointer type here as well. Where the code
    does not say, a pointer is to GPU memory and a reference is to something of the thread's own"""
    toks = [t for t in lex(text) if t.kind not in ("comment", "space")]
    edits = []
    for i, t in enumerate(toks):
        if t.text not in ("*", "&") or i + 1 >= len(toks) or toks[i + 1].text not in (",", ">", ">>", ">>>"):
            continue
        k, depth, start, ok = i - 1, 0, None, False
        while k > 0:
            x = toks[k].text
            if x in (">", ">>"):
                depth += len(x)
            elif x == "<":
                if depth == 0:
                    start = start if start is not None else k + 1
                    ok = toks[k - 1].kind == "ident" and toks[k - 1].text not in ("template",)
                    break
                depth -= 1
            elif x == "," and depth == 0:
                start = start if start is not None else k + 1
            elif toks[k].kind not in ("ident", "number") and x not in ("::", "*", "&", ","):
                break
            k -= 1
        if ok and start < i and toks[start].kind == "ident" and not {"device", "thread", "threadgroup", "constant"} & {x.text for x in toks[start:i]}:
            edits.append((toks[start].start, "device " if t.text == "*" else "thread "))
    for at, word in reversed(edits):
        text = text[:at] + word + text[at:]
    return text


def variant_name(name, args):
    """the Metal name of one instantiation of a kernel template; c2m::variant in cuda_runtime.h builds the same string"""
    s = name + "".join("_" + str(a) for a in args)
    return re.sub(r"\W+", "_", s).strip("_")
