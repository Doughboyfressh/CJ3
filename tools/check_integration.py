"""Audit native Pi imports and private Softwell entry points without a build.

This checks imports and named calls. Runtime tests exercise decisions.
The compiler injects rt.pi only into host executables. Softwell programs have their own target
marker. Staged research, generated outputs and scripts are outside the roots.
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
SOFTWELL = "# target softwell"
GUEST_PROGRAMS = {f"examples/native/{name}.pi"
                  for name in ("pkgtest", "pkgtest2", "swops", "swmatvec", "swlayer0")}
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


def paths(graph, entry, host=True):
    """A shortest import path from an entry point to each dependency."""
    reached = {entry: [entry]}
    if host:
        reached[RUNTIME] = [entry, RUNTIME]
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
    for api in ("rt_sw_registers", "rt_sw_window"):
        if not re.search(r"\brt_sw_load\s*\(", bodies.get(api, "")):
            errors.append(f"{GUEST}: {api} must use the shared register loader")
    if (not re.search(r"\brt_sw_isolated\s*\(", bodies.get("rt_sw_load", ""))
            or len(re.findall(r"\brt_sw_isolated\s*\(", guest)) != 2):
        errors.append(f"{GUEST}: only the register loader may call rt_sw_isolated")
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
        if path != GUEST and re.search(r"\brt_sw_load\b", text):
            errors.append(f"{path}: use a checked register interface in {GUEST}")
        calls = sorted(set(re.findall(r"\b(rt_sw_registers|rt_sw_window|rt_sw_isolated)\s*\(", text)))
        if path != GUEST and calls:
            clients[path] = calls
            if GUEST not in graph[path]:
                errors.append(f"{path}: private guest caller must import {GUEST}")
    routes = {name: ["rt_sw_registers"] for name in
              ("bodymotor", "sensecpu", "stationpolicy", "trustguest", "workpolicy", "swclock")}
    routes.update({name: ["rt_sw_window"] for name in ("swworld", "swcognition", "swmind", "swtrial")})
    for name in ("swbody", "swcontract"):
        routes[name] = ["rt_sw_registers", "rt_sw_window"]
    routes["swprobe"] = ["rt_sw_isolated"]
    for path, calls in clients.items():
        if "rt_sw_isolated" in calls and path != "src/pi/swprobe.pi":
            errors.append(f"{path}: only the probe planner has a private data window")
    for name, expected in routes.items():
        path = f"src/pi/{name}.pi"
        if clients.get(path) != expected:
            errors.append(f"{path}: expected private execution through {', '.join(expected)}")
    return clients


# Follow named Pi calls from the deployed entry, separately for each binary.
# An import or a test-only main is not evidence that a reader uses a check.
# Calls through function values and branch feasibility require execution tests.
SKILL = re.compile(r"^[ \t]*skill\s+(\w+)\s*\((.*?)(?=^[ \t]*skill\s+|\Z)", re.M | re.S)
CALL = re.compile(r"\b([a-zA-Z_]\w*)\s*\(")


def shared_paths(code, graph, errors):
    readers = {
        "chat": ["chat_converse", "chat_ask"],
        "ask": ["chat_ask"],
        "self": ["answer_to"],
        "mind": ["live"],
        "mindsvc": ["md_profile_mode"],
    }
    # Paths are broken into segments so a second use in an unrelated
    # branch cannot stand in for a required caller, e.g. practice vs restore.
    common = {
        "load_lessons": ["lesson_tree", "hm_book"],
        "memory_restore": ["memory_program", "memory_operations", "verify"],
        "discovery_ingest": ["memory_program", "memory_operations", "transfer_programs"],
        "memory_operations": ["discovery_operations", "world_alternatives"],
        "transfer_programs": ["transfer_bind"],
    }
    questions = {
        "situated_answer": ["history_programs", "flat_energy", "profile_word_report", "sw_clock_current"],
        "history_programs": ["history_practice", "load_lessons", "memory_restore", "discovery_ingest",
                             "practice_curriculum", "profile_word_view"],
        "history_practice": ["practice_records"],
        "flat_energy": ["world_value"],
        "world_value": ["world_trace"],
        "world_trace": ["swc_value", "world_saved_models"],
    }
    dialogue = {
        "chat_session_turn": ["situated_answer", "task_budget_visit", "task_turn", "transfer_fit",
                              "chat_open_probe", "world_trial", "walk_study_agree"],
        "task_turn": ["task_preview", "task_execute"],
        "task_execute": ["task_route_count"],
        "task_preview": ["task_route_count"],
        "world_trial": ["world_forecasts"],
        "world_forecasts": ["world_ready", "swc_readings"],
        "task_budget_visit": ["flat_energy"],
        "task_route_count": ["world_value", "transfer_value"],
        "transfer_fit": ["transfer_bind"],
    }
    practice = {
        "live_state": ["practice_curriculum"],
        "mind_checkpoint_restore": ["memory_restore", "memory_profile_wake", "word_wake"],
        "word_wake": ["word_merge"],
        "memory_profile_wake": ["discovery_ingest"],
        "live_night": ["discovery_ingest"],
        "memory_trace_start": ["sw_clock_current"],
        "live_day": ["sw_mind_schedule"],
    }
    modules = {}
    result = {}
    for name, entries in readers.items():
        path = f"examples/native/{name}.pi"
        calls = {}
        for module in paths(graph, path):
            if module not in modules:
                modules[module] = {fn: sorted(set(CALL.findall(body)))
                                   for fn, body in SKILL.findall(code.get(module, ""))}
            calls.update(modules[module])
        needs = {"main": [*entries, "load_lessons"], **common}
        if name in ("mind", "mindsvc"):
            needs.update(practice)
            needs[entries[0]] = ["live_state", "live_day", "live_night", "mind_checkpoint_restore",
                                 "memory_trace_start", "word_export"]
        else:
            needs.update(questions)
            if name == "self":
                needs["answer_to"] = ["situated_answer"]
            else:
                needs.update(dialogue)
                for entry in entries:
                    needs[entry] = ["chat_session_turn"]
        result[name] = {}
        for origin, targets in needs.items():
            chains = paths(calls, origin, host=False)
            result[name][origin] = {}
            for target in targets:
                if target not in chains or target not in calls:
                    errors.append(f"{path}: no call path from {origin} to {target}")
                else:
                    result[name][origin][target] = chains[target]
    return result


def audit(files):
    errors = []
    graph = imports(files, errors)
    code = {path: NONCODE.sub(" ", files[path]) for path in graph}
    # Match chat_source's exact line prefix and first-line target marker.
    # A library shim with a parameterized main is not a launchable program.
    native = []
    guests = []
    for path, text in code.items():
        if not re.fullmatch(r"examples/native/[a-z0-9_]+\.pi", path):
            continue
        main = re.search(r"^skill main\(\)", text, re.M)
        if files[path].partition("\n")[0].strip() == SOFTWELL:
            if not main:
                errors.append(f"{path}: missing Softwell main()")
            else:
                guests.append(path)
        elif main:
            native.append(path)
    for path in sorted(GUEST_PROGRAMS - set(guests)):
        errors.append(f"{path}: expected first line '{SOFTWELL}' and a main()")
    guests.sort()
    if CHAT not in native:
        errors.append(f"{CHAT}: missing native main")
    if not re.search(r"^skill main\(\)", code.get(COMPILER, ""), re.M):
        errors.append(f"{COMPILER}: missing compiler main")
    if RUNTIME not in graph or not re.search(r'^\s*let rt\s*=\s*read_file\("examples/native/rt\.pi"\)',
                                            files.get(COMPILER, ""), re.M):
        errors.append(f"{COMPILER}: missing injected runtime {RUNTIME}")
    clients = guest_clients(code, graph, errors)
    workers = sorted(set(native) - {CHAT})
    modules = {p: {"targets": [], "path": []} for p in graph if p.startswith("src/pi/")}
    # Prefer a chat witness when possible. Keep all target names so users
    # can distinguish a native test driver from a deployed worker.
    for entry in [CHAT, *workers, COMPILER, *guests]:
        if entry not in graph:
            continue
        reached = paths(graph, entry, host=entry not in guests)
        if entry in guests and RUNTIME in reached:
            errors.append(f"{entry}: Softwell program depends on host runtime")
        for path, chain in reached.items():
            if path in modules:
                info = modules[path]
                info["targets"].append(entry)
                if not info["path"]:
                    info["path"] = chain
    for path, info in modules.items():
        if not info["targets"]:
            errors.append(f"{path}: unreachable from any host, Softwell or compiler main")
    # A test driver alone is insufficient. Profile replay needs the same
    # body, time and execution modules in each deployed reader.
    for name in ("chat", "ask", "self", "mind", "mindsvc"):
        target = f"examples/native/{name}.pi"
        required = ["swbody", "swworld", "swtrial", "swclock", "swcognition", "swcontract"]
        required.extend(["worldtrace", "mindmemory", "wordexchange"])
        if name in ("mind", "mindsvc"):
            required.append("swmind")
        for dep in required:
            module = f"src/pi/{dep}.pi"
            if target not in modules.get(module, {}).get("targets", []):
                errors.append(f"{target}: missing shared Softwell dependency {module}")
    checks = shared_paths(code, graph, errors)
    stats = {
        "shared_paths": sum(len(routes) for reader in checks.values() for routes in reader.values()),
        "core": len(modules),
        "chat": sum(CHAT in m["targets"] for m in modules.values()),
        "worker_only": sum(bool(m["targets"]) and set(m["targets"]).issubset(workers)
                           for m in modules.values()),
        "host_mains": len(native),
        "workers": len(workers),
        "guest_programs": len(guests),
        "guest_clients": len(clients),
    }
    return {"stats": stats, "errors": errors, "modules": modules, "imports": graph,
            "injected_runtime": RUNTIME, "workers": workers, "guest_programs": guests,
            "guest_clients": clients, "shared_paths": checks}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true", help="include import paths, targets and shared named call paths")
    args = parser.parse_args()
    report = audit(sources())
    if args.json:
        print(json.dumps(report, indent=2, sort_keys=True))
    else:
        for message in report["errors"]:
            print("FAIL", message, file=sys.stderr)
        print(("FAIL" if report["errors"] else "ok"), "  Pi integration",
              "{core} core modules, {chat} in chat, {worker_only} worker-only, "
              "{host_mains} host mains ({workers} jobs plus chat), {guest_programs} Softwell programs, "
              "{guest_clients} private guest callers, {shared_paths} shared call paths".format(**report["stats"]))
    return int(bool(report["errors"]))


if __name__ == "__main__":
    sys.exit(main())
