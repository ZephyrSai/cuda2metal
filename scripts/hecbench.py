#!/usr/bin/env python3
"""Measures the translator on HeCBench (https://github.com/zjin-lcf/HeCBench), a collection of CUDA programs.

    python3 scripts/hecbench.py <HeCBench>/src --work /tmp/hec --json results.json [--only name,name] [--run] [-j 8]

Each program goes through: parse, translate, compile the Metal, compile the host code, and with --run, run it and look
at what it prints. Compile flags and arguments come from the program's own Makefile (make -n)."""
import argparse
import json
import multiprocessing
import os
import re
import shlex
import shutil
import subprocess
import sys
import time
import traceback

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from cuda2metal.diagnostics import CODES, STOP  # noqa: E402
from cuda2metal.project import Project  # noqa: E402

GOOD = re.compile(r"\b(pass|passed|success|successful|correct|verified|match(es|ed)?|ok)\b", re.I)
BAD = re.compile(r"\b(fail|failed|failure|mismatch(es)?|incorrect|wrong|invalid result|not match|error:)\b", re.I)
NONE = re.compile(r"\b(0|no|zero|without) (fail\w*|mismatch\w*|errors?|wrong)|(fail\w*|mismatch\w*|errors?|wrong)\s*[:=]\s*0(\.0*)?\b", re.I)


def recipe(d):
    """what the Makefile would compile and run"""
    r = subprocess.run(["make", "-n", "-B", "-C", d, "run", "CC=nvcc", "MAKEFLAGS=n"], capture_output=True, text=True, errors="replace")
    files, inc, defs, args, std = [], [], [], None, "c++17"
    for line in r.stdout.replace("\\\n", " ").splitlines():
        try:
            w = shlex.split(line)
        except ValueError:
            continue
        if w and any(os.path.basename(x) in ("nvcc", "g++", "gcc", "clang++", "cc", "c++") for x in w[:2]):
            it = iter(w)
            for x in it:
                if x.startswith("-I"):
                    inc.append(x[2:] or next(it, ""))
                elif x.startswith("-D"):
                    defs.append(x[2:] or next(it, ""))
                elif x.startswith("-std="):
                    std = x[5:]
                elif x.endswith((".cu", ".cpp", ".cc", ".c", ".cxx")):
                    files.append(x)
        elif args is None:
            for i, x in enumerate(w):
                if x.startswith("./"):
                    args = [y for y in w[i + 1:] if y not in (">", "2>&1", "|")]
                    break
    uniq = lambda l: list(dict.fromkeys(l))
    files = uniq(os.path.normpath(os.path.join(d, f)) for f in files)
    if not files:
        files = [os.path.join(d, f) for f in sorted(os.listdir(d)) if f.endswith((".cu", ".cpp", ".cc", ".c"))]
    return [f for f in files if os.path.exists(f)], uniq(os.path.normpath(os.path.join(d, i)) for i in inc), uniq(defs), args or [], std


def errors(log, n=4):
    out = []
    for l in log.splitlines():
        m = re.search(r"([^/\s]+:\d+:\d+: )?(?:fatal )?error: (.*)", l)
        if m:
            out.append((m.group(1) or "") + m.group(2))
    return out[:n] or log.strip().splitlines()[-n:]


def one(job):
    d, work, rt = job
    name = os.path.basename(d)
    res = {"name": name, "stage": "parse"}
    t0 = time.time()
    try:
        files, inc, defs, args, std = recipe(d)
        res["args"] = args
        if not files:
            res["stage"], res["why"] = "no source", []
            return res
        out = os.path.join(work, name)
        shutil.rmtree(out, ignore_errors=True)
        root = d
        p = Project(files, root, ["-I" + i for i in inc if os.path.isdir(i)] + ["-D" + x for x in defs], "app", std).translate()
        p.write(out)
        res["kernels"] = sum(1 for _ in p.kernels())
        res["codes"] = sorted({c for c, *_ in p.diags.items})
        stops = [(c, det) for c, _, det, _ in p.diags.items if CODES[c][0] == STOP]
        res["stops"] = stops[:8]
        if any(c == "C2M203" for c, _ in stops):
            res["stage"], res["why"] = "parse", [x for c, x in stops if c == "C2M203"][:4]
            return res
        if any(c in ("C2M201", "C2M107", "C2M108") for c, _ in stops):
            res["stage"], res["why"] = "library", ["%s %s" % s for s in stops if s[0] in ("C2M201", "C2M107", "C2M108")][:4]
            return res
        res["by_hand"] = bool(stops)
        res["stage"] = "metal"
        for m in sorted(p.metal):
            r = subprocess.run(["xcrun", "metal", "-std=metal3.2", "-fno-fast-math", "-fmetal-enable-logging", "-I", out + "/c2m", out + "/metal/%s.metal" % m, "-o", out + "/%s.metallib" % m], capture_output=True, text=True, errors="replace")
            if r.returncode:
                res["why"] = (["%s %s" % s for s in stops[:3]] if stops else []) + errors(r.stderr)
                return res
        res["stage"] = "host"
        srcs = [os.path.join(out, s) for s in sorted(set(p.sources))]
        flags = p.extra_flags()
        r = subprocess.run(["clang++", "-std=" + std, "-O2", "-w", "-I" + out + "/c2m", "-I" + out] + [("-I" + os.path.join(out, f[2:])) if f.startswith("-I") and not f.startswith("-I/") else f for f in flags] +
                           srcs + [rt, "-framework", "Metal", "-framework", "Foundation", "-framework", "IOKit", "-framework", "Accelerate", "-o", out + "/app"], capture_output=True, text=True, errors="replace")
        if r.returncode:
            res["why"] = errors(r.stderr)
            return res
        res["stage"], res["why"] = "built", []
    except Exception:
        res["why"] = traceback.format_exc().strip().splitlines()[-3:]
        res["stage"] = "crash"
    finally:
        res["seconds"] = round(time.time() - t0, 1)
    return res


def run(res, src, work, limit):
    out = os.path.join(work, res["name"])
    t0 = time.time()
    try:
        r = subprocess.run([out + "/app"] + res["args"], cwd=os.path.join(src, res["name"]), capture_output=True, timeout=limit)
        text = (r.stdout + b"\n" + r.stderr).decode("utf-8", "replace")
        res["exit"] = r.returncode
    except subprocess.TimeoutExpired as e:
        text = ((e.stdout or b"") + b"\n" + (e.stderr or b"")).decode("utf-8", "replace")
        res["exit"] = "timeout"
    res["run_seconds"] = round(time.time() - t0, 1)
    open(out + "/output.txt", "w").write(text)
    clean = NONE.sub("", text)
    if "cuda2metal:" in text:
        res["verdict"] = "runtime error"
        res["why"] = [l for l in text.splitlines() if "cuda2metal:" in l][:3]
    elif res["exit"] == "timeout":
        res["verdict"] = "timeout"
    elif BAD.search(clean):
        res["verdict"] = "wrong"
        res["why"] = [l.strip() for l in clean.splitlines() if BAD.search(l)][:3]
    elif res["exit"] != 0:
        res["verdict"] = "exit code"
        res["why"] = text.strip().splitlines()[-3:]
    elif GOOD.search(text):
        res["verdict"] = "verified"
    else:
        res["verdict"] = "ran"
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("--work", required=True)
    ap.add_argument("--json", required=True)
    ap.add_argument("--only")
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--limit", type=int, default=40)
    ap.add_argument("-j", type=int, default=6)
    a = ap.parse_args()
    os.makedirs(a.work, exist_ok=True)
    here = os.path.dirname(os.path.abspath(__file__))
    rt = os.path.join(a.work, "c2m_runtime.o")
    subprocess.check_call(["clang++", "-std=c++17", "-O2", "-fobjc-arc", "-I", here + "/../cuda2metal/runtime", "-c", here + "/../cuda2metal/runtime/c2m_runtime.mm", "-o", rt])
    names = a.only.split(",") if a.only else [d for d in sorted(os.listdir(a.src)) if d.endswith("-cuda")]
    jobs = [(os.path.join(os.path.realpath(a.src), n), os.path.realpath(a.work), rt) for n in names]
    old = {r["name"]: r for r in json.load(open(a.json))} if a.only and os.path.exists(a.json) else {}
    with multiprocessing.Pool(a.j, maxtasksperchild=4) as pool:
        for i, r in enumerate(pool.imap_unordered(one, jobs)):
            old[r["name"]] = r
    if a.run:
        for n in names:
            r = old[n]
            if r["stage"] == "built":
                run(r, a.src, a.work, a.limit)
    res = [old[k] for k in sorted(old)]
    json.dump(res, open(a.json, "w"), indent=1)
    tally = {}
    for r in res:
        k = r["stage"] if r["stage"] != "built" else "built" + (": " + r["verdict"] if "verdict" in r else "")
        tally[k] = tally.get(k, 0) + 1
    print(len(res), "programs:", ", ".join("%s %d" % kv for kv in sorted(tally.items(), key=lambda x: -x[1])))


if __name__ == "__main__":
    main()
