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
    p.add_argument("--max-steps", type=int, metavar="N", help="with the guard on: loop steps a thread may make in one launch (default 2,000,000)")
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
    if getattr(a, "guard", False):
        args += ["--guard"] + (["-DC2M_MAX_STEPS=%d" % a.max_steps] if a.max_steps else [])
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


def built(p, folder, target=None):
    """builds it, and says what stands in the way in terms of the CUDA source"""
    ok, log = build(folder, target)
    if not ok and not p.blame(log) and not p.diags.blocking:
        print(log, file=sys.stderr)
    if p.diags.blocking:
        summary(p, sys.stderr)
    if not ok:
        print("to look at the generated files: python3 -m cuda2metal port ... -o a-new-folder", file=sys.stderr)
    return ok


def cmd_port(a):
    p = project(a, a.name)
    p.write(a.output)
    if a.build:
        ok, log = build(a.output)
        if not ok and not p.blame(log) and not p.diags.blocking:
            print(log)
    else:
        ok = p.try_metal(a.output) or True
    p.write_report(a.output)
    summary(p)
    print("wrote %s. Read PORTING.md first, then: make -C %s check" % (a.output, a.output))
    if a.build and ok:
        print("built %s" % os.path.join(a.output, p.name))
    return 0 if ok else 1


def cmd_run(a):
    with tempfile.TemporaryDirectory(prefix="cuda2metal-") as tmp:
        p = project(a, "app")
        p.write(tmp)
        if not built(p, tmp):
            return 1
        return subprocess.call([os.path.join(tmp, "app")] + a.args)


def cmd_check(a):
    """the same as run, with every kernel also executed on the CPU and compared"""
    with tempfile.TemporaryDirectory(prefix="cuda2metal-") as tmp:
        p = project(a, "app")
        p.write(tmp)
        if not built(p, tmp, "app_check"):
            return 1
        env = dict(os.environ)
        if a.cpu_only:
            env["C2M_CPU_ONLY"] = "1"
        if a.launches:
            env["C2M_CHECK_LAUNCHES"] = str(a.launches)
        return subprocess.call([os.path.join(tmp, "app_check")] + a.args, env=env)


def cmd_scan(a):
    p = project(a)
    print(p.report())
    return 0


def cmd_explain(a):
    c = CODES.get(a.code.upper())
    if not c:
        raise ToolError("unknown code %s; codes run from C2M001 to C2M204" % a.code)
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
    ap = argparse.ArgumentParser(prog="cuda2metal", description="Port CUDA projects to Metal: readable .metal files, working host code, and a check that the results match.")
    ap.add_argument("--version", action="version", version=__version__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("port", help="translate sources into a new folder")
    add_compile_options(p)
    p.add_argument("-o", "--output", required=True, help="folder to write")
    p.add_argument("--name", help="name of the program")
    p.add_argument("--build", action="store_true", help="build it too")
    p.add_argument("--guard", action="store_true", help="make every loop stop after --max-steps, so that a bug cannot freeze the Mac")
    p.set_defaults(fn=cmd_port)
    p = sub.add_parser("run", help="translate, build and run in a temporary folder")
    add_compile_options(p)
    p.add_argument("--no-guard", dest="guard", action="store_false", help="let kernels loop as long as they like. An endless one can freeze the whole Mac")
    p.add_argument("--args", nargs=argparse.REMAINDER, default=[], help="everything after this goes to the program")
    p.set_defaults(fn=cmd_run)
    p = sub.add_parser("check", help="run the program with every kernel executed on the CPU too, and compare the results")
    add_compile_options(p)
    p.add_argument("--cpu-only", action="store_true", help="run the kernels on the CPU only and send nothing to the GPU")
    p.add_argument("--launches", type=int, metavar="N", help="how many launches of each kernel to compare (default 5)")
    p.add_argument("--no-guard", dest="guard", action="store_false", help="let kernels loop as long as they like. An endless one can freeze the whole Mac")
    p.add_argument("--args", nargs=argparse.REMAINDER, default=[], help="everything after this goes to the program")
    p.set_defaults(fn=cmd_check)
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
