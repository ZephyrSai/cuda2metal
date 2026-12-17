"""cuda2metal: port CUDA projects to Metal."""
import argparse
import os
import subprocess
import sys
import tempfile

from . import __version__
from .clang import ToolError
from .diagnostics import CODES, STOP
from .project import Project, build, gather


def add_compile_options(p):
    p.add_argument("paths", nargs="+", help=".cu/.cpp files, or a folder")
    p.add_argument("-I", dest="inc", action="append", default=[], metavar="DIR", help="include folder")
    p.add_argument("-D", dest="defs", action="append", default=[], metavar="NAME=VALUE", help="macro")
    p.add_argument("--std", default="c++17", help="C++ standard of the source (default c++17)")
    p.add_argument("--strict-double", action="store_true", help="compute in emulated double wherever C++ would, even if only a constant is double")
    p.add_argument("--root", help="project folder; paths in the output are relative to it")


def project(a, name=None):
    files = gather(a.paths)
    if not files:
        raise ToolError("no source files in " + " ".join(a.paths))
    for f in files:
        if not os.path.exists(f):
            raise ToolError("no such file: " + f)
    root = a.root or (a.paths[0] if len(a.paths) == 1 and os.path.isdir(a.paths[0]) else None)
    args = ["-I" + os.path.realpath(i) for i in a.inc] + ["-D" + d for d in a.defs] + (["--strict-double"] if a.strict_double else [])
    return Project(files, root, args, name, a.std).translate()


def summary(p, out=sys.stdout):
    c = p.counts()
    n = sum(1 for _ in p.kernels())
    print("%d kernels, %d by hand, %d warnings, %d notes" % (n, c[STOP], c["warning"], c["note"]), file=out)
    seen = set()
    for code, (f, line), detail, _ in p.diags.items:
        if CODES[code][0] == STOP and (code, detail) not in seen:
            seen.add((code, detail))
            print("  %s:%d  %s %s: %s" % (p.rel(f), line, code, CODES[code][1], detail), file=out)


def cmd_port(a):
    p = project(a, a.name)
    p.write(a.output)
    summary(p)
    print("wrote %s (read PORTING.md first, then: make -C %s)" % (a.output, a.output))
    if a.build:
        ok, log = build(a.output)
        if not ok:
            print(log)
            return 1
        print("built %s" % os.path.join(a.output, p.name))
    return 0


def cmd_run(a):
    with tempfile.TemporaryDirectory(prefix="cuda2metal-") as tmp:
        p = project(a, "app")
        p.write(tmp)
        if p.diags.blocking:
            summary(p, sys.stderr)
        ok, log = build(tmp)
        if not ok:
            print(log, file=sys.stderr)
            return 1
        return subprocess.call([os.path.join(tmp, "app")] + a.args)


def cmd_scan(a):
    p = project(a)
    print(p.report())
    return 0


def cmd_explain(a):
    c = CODES.get(a.code.upper())
    if not c:
        raise ToolError("unknown code %s; codes run from C2M001 to C2M203" % a.code)
    print("%s: %s (%s)\n\n%s\n\nWhat to do: %s" % (a.code.upper(), c[1], c[0], c[2], c[3]))
    return 0


def cmd_doctor(_a):
    from . import clang
    ok = True
    try:
        clang.lib()
        print("parser    ok   %s" % clang._text(clang._lib_version()))
    except ToolError as e:
        ok = False
        print("parser    missing: %s" % e)
    if sys.platform == "darwin":
        v = subprocess.run(["sw_vers", "-productVersion"], capture_output=True, text=True).stdout.strip()
        good = int(v.split(".")[0]) >= 15
        ok &= good
        print("macOS     %s %s" % ("ok  " if good else "too old, needs 15:", v))
        m = subprocess.run(["xcrun", "metal", "--version"], capture_output=True, text=True)
        print("metal     " + ("ok   " + m.stdout.splitlines()[0] if m.returncode == 0 else "not installed: shaders will be compiled when the program starts. Install Xcode (and run: xcodebuild -downloadComponent MetalToolchain) to build .metallib files"))
        a = subprocess.run(["uname", "-m"], capture_output=True, text=True).stdout.strip()
        print("chip      " + ("ok   Apple silicon" if a == "arm64" else "Intel Macs are not supported"))
    else:
        print("platform  translation only: building and running need a Mac")
    return 0 if ok else 1


def main(argv=None):
    ap = argparse.ArgumentParser(prog="cuda2metal", description="Port CUDA projects to Metal: readable .metal files, working host code, and a list of what is left to do.")
    ap.add_argument("--version", action="version", version=__version__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("port", help="translate sources into a new folder")
    add_compile_options(p)
    p.add_argument("-o", "--output", required=True, help="folder to write")
    p.add_argument("--name", help="name of the program")
    p.add_argument("--build", action="store_true", help="build it too")
    p.set_defaults(fn=cmd_port)
    p = sub.add_parser("run", help="translate, build and run in a temporary folder")
    add_compile_options(p)
    p.add_argument("--args", nargs=argparse.REMAINDER, default=[], help="everything after this goes to the program")
    p.set_defaults(fn=cmd_run)
    p = sub.add_parser("scan", help="report what a port would involve, without writing files")
    add_compile_options(p)
    p.set_defaults(fn=cmd_scan)
    p = sub.add_parser("explain", help="explain a message, for example C2M103")
    p.add_argument("code")
    p.set_defaults(fn=cmd_explain)
    p = sub.add_parser("doctor", help="check that this machine has what is needed")
    p.set_defaults(fn=cmd_doctor)
    a = ap.parse_args(argv)
    try:
        return a.fn(a)
    except ToolError as e:
        print("cuda2metal: %s" % e, file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
