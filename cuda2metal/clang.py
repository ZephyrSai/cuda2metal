"""A small binding to the libclang that ships with Xcode, so the translator needs no Python packages."""
import ctypes as C
import os
import re
import shutil
import subprocess
import sys


class ToolError(Exception):
    pass


class _Cursor(C.Structure):
    _fields_ = [("kind", C.c_int), ("xdata", C.c_int), ("data", C.c_void_p * 3)]


class _String(C.Structure):
    _fields_ = [("data", C.c_void_p), ("flags", C.c_uint)]


class _Location(C.Structure):
    _fields_ = [("ptr", C.c_void_p * 2), ("int_data", C.c_uint)]


class _Range(C.Structure):
    _fields_ = [("ptr", C.c_void_p * 2), ("begin", C.c_uint), ("end", C.c_uint)]


class _RangeList(C.Structure):
    _fields_ = [("count", C.c_uint), ("ranges", C.POINTER(_Range))]


class _Type(C.Structure):
    _fields_ = [("kind", C.c_int), ("data", C.c_void_p * 2)]


_VISIT = C.CFUNCTYPE(C.c_int, _Cursor, _Cursor, C.c_void_p)
_FIELD = C.CFUNCTYPE(C.c_int, _Cursor, C.c_void_p)
_INCLUDE = C.CFUNCTYPE(None, C.c_void_p, C.POINTER(_Location), C.c_uint, C.c_void_p)
_P, _I, _U, _LL = C.c_void_p, C.c_int, C.c_uint, C.c_longlong

_API = {
    "clang_createIndex": (_P, [_I, _I]),
    "clang_parseTranslationUnit2": (_I, [_P, C.c_char_p, _P, _I, _P, _U, _U, C.POINTER(_P)]),
    "clang_getTranslationUnitCursor": (_Cursor, [_P]),
    "clang_getNumDiagnostics": (_U, [_P]),
    "clang_getDiagnostic": (_P, [_P, _U]),
    "clang_getDiagnosticSeverity": (_I, [_P]),
    "clang_formatDiagnostic": (_String, [_P, _U]),
    "clang_getChildDiagnostics": (_P, [_P]),
    "clang_getNumDiagnosticsInSet": (_U, [_P]),
    "clang_getDiagnosticInSet": (_P, [_P, _U]),
    "clang_visitChildren": (_U, [_Cursor, _VISIT, _P]),
    "clang_getCursorSpelling": (_String, [_Cursor]),
    "clang_getCursorKindSpelling": (_String, [_I]),
    "clang_getCursorUSR": (_String, [_Cursor]),
    "clang_Cursor_getMangling": (_String, [_Cursor]),
    "clang_getCursorReferenced": (_Cursor, [_Cursor]),
    "clang_getCursorDefinition": (_Cursor, [_Cursor]),
    "clang_getCursorSemanticParent": (_Cursor, [_Cursor]),
    "clang_getCursorType": (_Type, [_Cursor]),
    "clang_getCursorResultType": (_Type, [_Cursor]),
    "clang_getCursorExtent": (_Range, [_Cursor]),
    "clang_getCursorLocation": (_Location, [_Cursor]),
    "clang_getRangeStart": (_Location, [_Range]),
    "clang_getRangeEnd": (_Location, [_Range]),
    "clang_getFileLocation": (None, [_Location, C.POINTER(_P), C.POINTER(_U), C.POINTER(_U), C.POINTER(_U)]),
    "clang_getExpansionLocation": (None, [_Location, C.POINTER(_P), C.POINTER(_U), C.POINTER(_U), C.POINTER(_U)]),
    "clang_getSpellingLocation": (None, [_Location, C.POINTER(_P), C.POINTER(_U), C.POINTER(_U), C.POINTER(_U)]),
    "clang_Location_isInSystemHeader": (_I, [_Location]),
    "clang_getFileName": (_String, [_P]),
    "clang_isCursorDefinition": (_U, [_Cursor]),
    "clang_getSpecializedCursorTemplate": (_Cursor, [_Cursor]),
    "clang_Cursor_getNumTemplateArguments": (_I, [_Cursor]),
    "clang_Cursor_getTemplateArgumentKind": (_I, [_Cursor, _U]),
    "clang_Cursor_getTemplateArgumentType": (_Type, [_Cursor, _U]),
    "clang_Cursor_getTemplateArgumentValue": (_LL, [_Cursor, _U]),
    "clang_Cursor_getNumArguments": (_I, [_Cursor]),
    "clang_Cursor_getArgument": (_Cursor, [_Cursor, _U]),
    "clang_getTypeSpelling": (_String, [_Type]),
    "clang_getCanonicalType": (_Type, [_Type]),
    "clang_getPointeeType": (_Type, [_Type]),
    "clang_getArrayElementType": (_Type, [_Type]),
    "clang_getArraySize": (_LL, [_Type]),
    "clang_getTypeDeclaration": (_Cursor, [_Type]),
    "clang_isConstQualifiedType": (_U, [_Type]),
    "clang_Type_getSizeOf": (_LL, [_Type]),
    "clang_Type_getAlignOf": (_LL, [_Type]),
    "clang_Type_getOffsetOf": (_LL, [_Type, C.c_char_p]),
    "clang_Cursor_getOffsetOfField": (_LL, [_Cursor]),
    "clang_Type_visitFields": (_U, [_Type, _FIELD, _P]),
    "clang_CXXMethod_isStatic": (_U, [_Cursor]),
    "clang_CXXMethod_isConst": (_U, [_Cursor]),
    "clang_CXXMethod_isVirtual": (_U, [_Cursor]),
    "clang_getCursorUnaryOperatorKind": (_I, [_Cursor]),
    "clang_getCursorBinaryOperatorKind": (_I, [_Cursor]),
    "clang_equalCursors": (_U, [_Cursor, _Cursor]),
    "clang_hashCursor": (_U, [_Cursor]),
    "clang_Cursor_isNull": (_I, [_Cursor]),
    "clang_getInclusions": (None, [_P, _INCLUDE, _P]),
    "clang_Cursor_getStorageClass": (_I, [_Cursor]),
    "clang_getTemplateCursorKind": (_I, [_Cursor]),
    "clang_Cursor_Evaluate": (_P, [_Cursor]),
    "clang_EvalResult_getKind": (_I, [_P]),
    "clang_EvalResult_getAsLongLong": (_LL, [_P]),
    "clang_EvalResult_getAsDouble": (C.c_double, [_P]),
    "clang_EvalResult_dispose": (None, [_P]),
    "clang_Cursor_isFunctionInlined": (_U, [_Cursor]),
    "clang_isInvalid": (_U, [_I]),
    "clang_getNumOverloadedDecls": (_U, [_Cursor]),
    "clang_getOverloadedDecl": (_Cursor, [_Cursor, _U]),
    "clang_getAllSkippedRanges": (C.POINTER(_RangeList), [_P]),
    "clang_getClangVersion": (_String, []),
}

_lib = None
_kinds = {}


def _find_library():
    env = os.environ.get("C2M_LIBCLANG")
    if env:
        return env
    names = []
    if sys.platform == "darwin":
        try:
            clang = subprocess.check_output(["xcrun", "-f", "clang"], text=True, stderr=subprocess.DEVNULL).strip()
            names.append(os.path.join(os.path.dirname(os.path.dirname(clang)), "lib", "libclang.dylib"))
        except (OSError, subprocess.CalledProcessError):
            pass
        names += ["/Applications/Xcode.app/Contents/Developer/Toolchains/XcodeDefault.xctoolchain/usr/lib/libclang.dylib",
                  "/Library/Developer/CommandLineTools/usr/lib/libclang.dylib", "/opt/homebrew/opt/llvm/lib/libclang.dylib"]
    else:
        from ctypes.util import find_library
        import glob
        names += sorted(glob.glob("/usr/lib/llvm-*/lib/libclang.so*"), reverse=True)
        if find_library("clang"):
            names.append(find_library("clang"))
    for n in names:
        if os.path.exists(n) or "/" not in n:
            return n
    raise ToolError("libclang not found. On a Mac run: xcode-select --install. Elsewhere install LLVM's libclang and set C2M_LIBCLANG to its path.")


def lib():
    global _lib
    if _lib is None:
        path = _find_library()
        _lib = C.CDLL(path)
        _lib.clang_getCString.restype = C.c_char_p
        _lib.clang_getCString.argtypes = [_String]
        _lib.clang_disposeString.restype = None
        _lib.clang_disposeString.argtypes = [_String]
        for name, (res, args) in _API.items():
            try:
                f = getattr(_lib, name)
            except AttributeError:
                raise ToolError("%s is too old (no %s); LLVM 19 or Xcode 16.3 and later work" % (path, name))
            f.restype, f.argtypes = res, args
    return _lib


def _lib_version():
    return lib().clang_getClangVersion()


def _text(s):
    raw = _lib.clang_getCString(s)
    out = raw.decode("utf-8", "replace") if raw else ""
    _lib.clang_disposeString(s)
    return out


_files = {}


def _where(fn, loc):
    f, line, col, off = _P(), _U(), _U(), _U()
    fn(loc, C.byref(f), C.byref(line), C.byref(col), C.byref(off))
    if not f.value:
        return None, 0, 0
    if f.value not in _files:
        _files[f.value] = os.path.realpath(_text(_lib.clang_getFileName(f.value)))
    return _files[f.value], off.value, line.value


UNARY = {1: "post++", 2: "post--", 3: "++", 4: "--", 5: "&", 6: "*", 7: "+", 8: "-", 9: "~", 10: "!"}
BINARY = {3: "*", 4: "/", 5: "%", 6: "+", 7: "-", 22: "=", 33: ","}


class Type:
    __slots__ = ("raw",)

    def __init__(self, raw):
        self.raw = raw

    @property
    def kind(self):
        return self.raw.kind

    @property
    def spelling(self):
        return _text(_lib.clang_getTypeSpelling(self.raw))

    @property
    def canonical(self):
        return Type(_lib.clang_getCanonicalType(self.raw))

    @property
    def pointee(self):
        return Type(_lib.clang_getPointeeType(self.raw))

    @property
    def element(self):
        return Type(_lib.clang_getArrayElementType(self.raw))

    @property
    def array_size(self):
        return _lib.clang_getArraySize(self.raw)

    @property
    def size(self):
        return _lib.clang_Type_getSizeOf(self.raw)

    @property
    def align(self):
        return _lib.clang_Type_getAlignOf(self.raw)

    @property
    def fields(self):
        """a struct's own fields; unlike `kids` this works for template instantiations too"""
        out = []

        def add(c, _d):
            out.append(Cursor(_Cursor.from_buffer_copy(c)))
            return 1

        _lib.clang_Type_visitFields(self.raw, _FIELD(add), None)
        return out

    @property
    def const(self):
        return bool(_lib.clang_isConstQualifiedType(self.raw))

    @property
    def decl(self):
        return Cursor(_lib.clang_getTypeDeclaration(self.raw))

    # canonical kinds
    @property
    def is_pointer(self):
        return self.canonical.kind == 101

    @property
    def is_reference(self):
        return self.canonical.kind in (103, 104)

    @property
    def is_array(self):
        return self.canonical.kind in (112, 114, 115, 116)

    @property
    def is_record(self):
        return self.canonical.kind == 105

    @property
    def is_function(self):
        return self.canonical.kind in (110, 111)


class Cursor:
    __slots__ = ("raw", "_kids", "_kind", "_start", "_end")

    def __init__(self, raw):
        self.raw = raw
        self._kids = self._kind = self._start = self._end = None

    @property
    def kind(self):
        if self._kind is None:
            k = self.raw.kind
            if k not in _kinds:
                _kinds[k] = _text(_lib.clang_getCursorKindSpelling(k))
            self._kind = _kinds[k]
        return self._kind

    @property
    def null(self):
        return bool(_lib.clang_Cursor_isNull(self.raw)) or bool(_lib.clang_isInvalid(self.raw.kind))

    @property
    def name(self):
        return _text(_lib.clang_getCursorSpelling(self.raw))

    @property
    def mangled(self):
        """the name nvcc gives a kernel in PTX: plain for extern "C", _Z1kPi for k(int*)"""
        name = _text(_lib.clang_Cursor_getMangling(self.raw))
        name = name[1:] if name.startswith("_") else name           # macOS puts one more in front of everything
        return re.sub(r"^_Z(\d+)__device_stub__", lambda m: "_Z%d" % (int(m.group(1)) - 15), name).replace("__device_stub__", "")

    @property
    def usr(self):
        """a name for what is declared, the same for every declaration of it"""
        u = _text(_lib.clang_getCursorUSR(self.raw))
        if "@Sa" in u:              # lambdas and unnamed structs in one function all get the same one
            d = _lib.clang_getCursorDefinition(self.raw)
            u += "#%x" % ((self.raw if _lib.clang_Cursor_isNull(d) else d).data[0] or 0)
        return u

    @property
    def type(self):
        return Type(_lib.clang_getCursorType(self.raw))

    @property
    def result(self):
        return Type(_lib.clang_getCursorResultType(self.raw))

    @property
    def referenced(self):
        return Cursor(_lib.clang_getCursorReferenced(self.raw))

    @property
    def definition(self):
        return Cursor(_lib.clang_getCursorDefinition(self.raw))

    @property
    def is_definition(self):
        return bool(_lib.clang_isCursorDefinition(self.raw))

    @property
    def parent(self):
        return Cursor(_lib.clang_getCursorSemanticParent(self.raw))

    @property
    def candidates(self):
        """what the name in `using a::name` stands for"""
        return [Cursor(_lib.clang_getOverloadedDecl(self.raw, i)) for i in range(_lib.clang_getNumOverloadedDecls(self.raw))]

    @property
    def template(self):
        return Cursor(_lib.clang_getSpecializedCursorTemplate(self.raw))

    @property
    def template_args(self):
        out = []
        for i in range(max(0, _lib.clang_Cursor_getNumTemplateArguments(self.raw))):
            k = _lib.clang_Cursor_getTemplateArgumentKind(self.raw, i)
            if k == 1:
                out.append(Type(_lib.clang_Cursor_getTemplateArgumentType(self.raw, i)).canonical.spelling)
            elif k == 4:
                out.append(str(_lib.clang_Cursor_getTemplateArgumentValue(self.raw, i)))
            else:
                out.append(None)
        return out

    @property
    def template_types(self):
        """the type arguments, None in the place of others"""
        return [Type(_lib.clang_Cursor_getTemplateArgumentType(self.raw, i)) if _lib.clang_Cursor_getTemplateArgumentKind(self.raw, i) == 1 else None
                for i in range(max(0, _lib.clang_Cursor_getNumTemplateArguments(self.raw)))]

    @property
    def field_offset(self):
        """of a field, in bits; negative if it has none"""
        return _lib.clang_Cursor_getOffsetOfField(self.raw)

    @property
    def args(self):
        return [Cursor(_lib.clang_Cursor_getArgument(self.raw, i)) for i in range(max(0, _lib.clang_Cursor_getNumArguments(self.raw)))]

    @property
    def params(self):
        """parameters, also of a function template"""
        return self.args or [k for k in self.kids if k.kind == "ParmDecl"]

    @property
    def kids(self):
        if self._kids is None:
            out = []

            def add(c, _p, _d):
                out.append(Cursor(_Cursor.from_buffer_copy(c)))
                return 1

            _lib.clang_visitChildren(self.raw, _VISIT(add), None)
            self._kids = out
        return self._kids

    @property
    def start(self):
        """(file, offset) of the first character; inside a macro argument this is where the argument is written"""
        if self._start is None:
            r = _lib.clang_getCursorExtent(self.raw)
            self._start = _where(_lib.clang_getFileLocation, _lib.clang_getRangeStart(r))
        return self._start

    @property
    def end(self):
        if self._end is None:
            r = _lib.clang_getCursorExtent(self.raw)
            self._end = _where(_lib.clang_getFileLocation, _lib.clang_getRangeEnd(r))
        return self._end

    @property
    def location(self):
        return _where(_lib.clang_getFileLocation, _lib.clang_getCursorLocation(self.raw))

    @property
    def in_system_header(self):
        return bool(_lib.clang_Location_isInSystemHeader(_lib.clang_getCursorLocation(self.raw)))

    @property
    def is_static_method(self):
        return bool(_lib.clang_CXXMethod_isStatic(self.raw))

    @property
    def is_const_method(self):
        return bool(_lib.clang_CXXMethod_isConst(self.raw))

    @property
    def is_virtual(self):
        return bool(_lib.clang_CXXMethod_isVirtual(self.raw))

    @property
    def is_static(self):
        return _lib.clang_Cursor_getStorageClass(self.raw) == 3

    @property
    def unary_op(self):
        return UNARY.get(_lib.clang_getCursorUnaryOperatorKind(self.raw), "")

    @property
    def binary_op(self):
        return BINARY.get(_lib.clang_getCursorBinaryOperatorKind(self.raw), "")

    @property
    def value(self):
        """of a constant: an int or a float"""
        r = _lib.clang_Cursor_Evaluate(self.raw)
        if not r:
            return None
        k = _lib.clang_EvalResult_getKind(r)
        v = _lib.clang_EvalResult_getAsDouble(r) if k == 2 else _lib.clang_EvalResult_getAsLongLong(r) if k == 1 else None
        _lib.clang_EvalResult_dispose(r)
        return v

    @property
    def float_value(self):
        v = self.value
        return v if isinstance(v, float) else None

    @property
    def attrs(self):
        return {k.kind for k in self.kids if k.kind.startswith("attribute(")}

    def walk(self):
        stack = [self]
        while stack:
            c = stack.pop()
            yield c
            stack.extend(reversed(c.kids))

    def __eq__(self, other):
        return isinstance(other, Cursor) and bool(_lib.clang_equalCursors(self.raw, other.raw))

    def __hash__(self):
        return _lib.clang_hashCursor(self.raw)


def system_args():
    """where the C and C++ standard headers are"""
    if sys.platform != "darwin":
        res = subprocess.run([shutil.which("clang") or "clang", "-print-resource-dir"], capture_output=True, text=True).stdout.strip() if shutil.which("clang") else ""
        return ["-resource-dir", res] if res else []
    sdk = subprocess.check_output(["xcrun", "--show-sdk-path"], text=True).strip()
    res = subprocess.check_output(["xcrun", "clang", "-print-resource-dir"], text=True).strip()
    return ["-isysroot", sdk, "-resource-dir", res]


_sys_args = None


class _Unsaved(C.Structure):
    _fields_ = [("name", C.c_char_p), ("text", C.c_char_p), ("length", C.c_ulong)]


def parse(path, args, replaced=None):
    """returns (translation unit cursor, list of (severity, text), {path: (file, offset) of its first #include})"""
    global _sys_args
    L = lib()
    if _sys_args is None:
        _sys_args = system_args()
    full = list(args) + _sys_args
    arr = (C.c_char_p * len(full))(*[a.encode() for a in full])
    index = L.clang_createIndex(0, 0)
    tu = _P()
    replaced = replaced or {}
    files = (_Unsaved * max(1, len(replaced)))(*[_Unsaved(p.encode(), t.encode("latin-1"), len(t)) for p, t in replaced.items()])
    err = L.clang_parseTranslationUnit2(index, path.encode(), arr, len(full), files, len(replaced), 0x201, C.byref(tu))  # record macros, keep going after errors
    if err or not tu.value:
        raise ToolError("clang could not read %s (error %d)" % (path, err))
    diags = []
    for i in range(L.clang_getNumDiagnostics(tu)):
        d = L.clang_getDiagnostic(tu, i)
        notes = L.clang_getChildDiagnostics(d)
        diags.append((L.clang_getDiagnosticSeverity(d), _text(L.clang_formatDiagnostic(d, 3)),
                      [_text(L.clang_formatDiagnostic(L.clang_getDiagnosticInSet(notes, k), 3)) for k in range(L.clang_getNumDiagnosticsInSet(notes))]))
    includes = {}

    def inc(f, stack, n, _d):
        name = os.path.realpath(_text(L.clang_getFileName(f)))
        if name not in includes:
            includes[name] = _where(L.clang_getFileLocation, stack[0])[:2] if n else None

    L.clang_getInclusions(tu, _INCLUDE(inc), None)
    skipped = {}
    lst = L.clang_getAllSkippedRanges(tu)
    for i in range(lst.contents.count if lst else 0):
        r = lst.contents.ranges[i]
        f, s, _ = _where(L.clang_getFileLocation, L.clang_getRangeStart(r))
        skipped.setdefault(f, []).append((s, _where(L.clang_getFileLocation, L.clang_getRangeEnd(r))[1]))
    return Cursor(L.clang_getTranslationUnitCursor(tu)), diags, includes, skipped
