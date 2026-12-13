"""Audit native Pi imports and private Softwell entry points without a build.

This measures source inclusion, not branch coverage. The compiler injects
rt.pi separately into every native executable. Staged research, generated
outputs and scripts are deliberately outside the executable roots.
"""
import argparse
from collections import deque
import json
from pathlib import Path
import posixpath
import re
import sys


ROOT = Path(__file__).resolve().parents[1]
CHAT = "examples/native/chat.pi"
COMPILER = "examples/pic.pi"
RUNTIME = "examples/native/rt.pi"
GUEST = "src/pi/swguest.pi"
IMPORT = re.compile(r'^[ \t]*import\b([^\n]*)', re.M)
LITERAL = re.compile(r' [ \t]*"([^"]+)"\s*(?:#.*)?')
# pic.lex accepts both quote styles and line-leading // comments. Elsewhere
# // is integer division. Ignore example commands embedded in strings.
NONCODE = re.compile(r"""^[ \t]*//[^\n]*|#[^\n]*|"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*'""", re.M)


def sources():
    files = [path for folder in ("src/pi", "examples/native")
             for path in (ROOT / folder).rglob("*.pi")]
    files.extend((ROOT / "examples").glob("*.pi"))
    return {p.relative_to(ROOT).as_posix(): p.read_text(encoding="utf-8") for p in sorted(files)}


def imports(files, errors):
    # Resolve against the importing directory, as in pic.expand. Only pull
    # top-level examples into the audit when required (pic imports grown).
    pending = deque(p for p in files if p.startswith(("src/pi/", "examples/native/")) or p == COMPILER)
    graph = {}
    while pending:
        path = pending.popleft()
        if path in graph:
            continue
        graph[path] = []
        for match in IMPORT.finditer(files[path]):
            literal = LITERAL.fullmatch(match[1])
            if literal:
                target = posixpath.normpath(posixpath.join(posixpath.dirname(path), literal[1]))
                if target in files:
                    graph[path].append(target)
                    pending.append(target)
                    continue
            line = files[path].count("\n", 0, match.start()) + 1
            errors.append(f"{path}:{line}: unresolved {match[0].strip()}")
    return graph


def paths(graph, entry):
    """A shortest import path from a native entry point to each dependency."""
    reached = {entry: [entry], RUNTIME: [entry, RUNTIME]}
    pending = deque(reached)
    while pending:
        path = pending.popleft()
        for dep in graph.get(path, []):
            if dep not in reached:
                reached[dep] = reached[path] + [dep]
                pending.append(dep)
    return reached


def guest_clients(code, graph, errors):
    # The public ISA and native CPU tests use the shared machine. Only
    # swguest may enter the raw executor from outside the runtime.
    guest = code.get(GUEST, "")
    bodies = {m[1]: m[2] for m in re.finditer(
        r"^[ \t]*skill\s+(\w+)\s*\((.*?)(?=^[ \t]*skill\b|\Z)", guest, re.M | re.S)}
    if not re.search(r"\brt_sw_isolated\s*\(", bodies.get("rt_sw_registers", "")):
        errors.append(f"{GUEST}: register loader must call rt_sw_isolated")
    if (not re.search(r"\brt_sw_exec_loop\s*\(", bodies.get("rt_sw_isolated", ""))
            or len(re.findall(r"\brt_sw_exec_loop\b", guest)) != 1):
        errors.append(f"{GUEST}: expected a single raw executor call in rt_sw_isolated")
    clients = {}
    for path, text in code.items():
        if path not in (RUNTIME, GUEST) and re.search(r"\brt_sw_exec_loop\b", text):
            errors.append(f"{path}: raw Softwell loop bypasses {GUEST}")
        if not path.startswith("src/pi/"):
            continue
        if path != "src/pi/swisa.pi" and re.search(r"\b(?:rt_sw_exec2?|sw_run)\b", text):
            errors.append(f"{path}: shared executor bypasses {GUEST}")
        calls = sorted(set(re.findall(r"\b(rt_sw_registers|rt_sw_isolated)\s*\(", text)))
        if path != GUEST and calls:
            clients[path] = calls
            if GUEST not in graph[path]:
                errors.append(f"{path}: private guest caller must import {GUEST}")
    for name in ("bodymotor", "sensecpu", "stationpolicy", "trustguest", "workpolicy", "swprobe"):
        path = f"src/pi/{name}.pi"
        expected = "rt_sw_isolated" if name == "swprobe" else "rt_sw_registers"
        if clients.get(path) != [expected]:
            errors.append(f"{path}: expected private execution through {expected}")
    return clients


def audit(files):
    errors = []
    graph = imports(files, errors)
    code = {path: NONCODE.sub(" ", files[path]) for path in graph}
    # Mirror chat_source: only top-level native names with their own main
    # can be launched by chat. A library importing a core file is no root.
    native = [p for p, text in code.items() if re.fullmatch(r"examples/native/[a-z0-9_]+\.pi", p)
              and re.search(r"^skill main\(", text, re.M)]
    if CHAT not in native:
        errors.append(f"{CHAT}: missing native main")
    if not re.search(r"^skill main\(", code.get(COMPILER, ""), re.M):
        errors.append(f"{COMPILER}: missing compiler main")
    if RUNTIME not in graph or not re.search(r'^\s*let rt\s*=\s*read_file\("examples/native/rt\.pi"\)',
                                            files.get(COMPILER, ""), re.M):
        errors.append(f"{COMPILER}: missing injected runtime {RUNTIME}")
    clients = guest_clients(code, graph, errors)
    workers = sorted(set(native) - {CHAT})
    modules = {p: {"targets": [], "path": []} for p in graph if p.startswith("src/pi/")}
    # Prefer a chat witness when possible. Keep all target names so users
    # can distinguish a native test driver from a deployed worker.
    for entry in [CHAT, *workers, COMPILER]:
        if entry not in graph:
            continue
        for path, chain in paths(graph, entry).items():
            if path in modules:
                info = modules[path]
                info["targets"].append(entry)
                if not info["path"]:
                    info["path"] = chain
    for path, info in modules.items():
        if not info["targets"]:
            errors.append(f"{path}: unreachable from any native main or compiler")
    stats = {
        "core": len(modules),
        "chat": sum(CHAT in m["targets"] for m in modules.values()),
        "worker_only": sum(bool(m["targets"]) and CHAT not in m["targets"]
                           and COMPILER not in m["targets"] for m in modules.values()),
        "workers": len(workers),
        "guest_clients": len(clients),
    }
    return {"stats": stats, "errors": errors, "modules": modules, "imports": graph,
            "injected_runtime": RUNTIME, "workers": workers, "guest_clients": clients}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true", help="include every module's targets and import path")
    args = parser.parse_args()
    report = audit(sources())
    if args.json:
        print(json.dumps(report, indent=2, sort_keys=True))
    else:
        for message in report["errors"]:
            print("FAIL", message, file=sys.stderr)
        print(("FAIL" if report["errors"] else "ok"), "  Pi integration",
              "{core} core modules, {chat} in chat, {worker_only} worker-only, "
              "{workers} native jobs, {guest_clients} private guest callers".format(**report["stats"]))
    return int(bool(report["errors"]))


if __name__ == "__main__":
    sys.exit(main())
