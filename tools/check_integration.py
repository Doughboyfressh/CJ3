"""Audit native Pi imports and private Softwell entry points without a build.

Check imports and possible direct and indirect calls. Runtime tests exercise decisions.
The compiler injects rt.pi only into host executables. Softwell programs have their own target
marker. Include the staged Mind reuse driver with the same shim as its test.
"""
import argparse
from collections import deque
import gc
import json
import os
from pathlib import Path
import posixpath
import re
import sys

if __package__:
    from .pi_calls import Reader, trace
else:
    from pi_calls import Reader, trace


ROOT = Path(__file__).resolve().parents[1]
CHAT = "examples/native/chat.pi"
COMPILER = "examples/pic.pi"
RUNTIME = "examples/native/rt.pi"
GUEST = "src/pi/swguest.pi"
REUSE = "research/eating/pi-mind-reuse/mind-reuse.pi"
FORCED = "research/eating/pi-cold-interventions/force-hidden.pi"
SOFTWELL = "# target softwell"
GUEST_PROGRAMS = {f"examples/native/{name}.pi"
                  for name in ("pkgtest", "pkgtest2", "swops", "swmatvec", "swlayer0")}
IMPORT = re.compile(r'^[ \t]*import\b([^\n]*)', re.M)
LITERAL = re.compile(r' [ \t]*"([^"]+)"\s*(?:#.*)?')
# pic.lex accepts both quote styles and line-leading // comments. Elsewhere
# // is integer division. Ignore example commands embedded in strings.
NONCODE = re.compile(r"""^[ \t]*//[^\n]*|#[^\n]*|"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*'""", re.M)


def sources(root=ROOT):
    # New studies need no directory registration. Use the same walk in a
    # checkout and a source archive, without descending into build output,
    # user profiles, checkpoint history or linked directories.
    excluded = {".git", "out", ".pi-profile", ".pi-checkpoints", "__pycache__"}
    files = {}
    for folder, dirs, names in os.walk(root):
        base = Path(folder)
        dirs[:] = [d for d in dirs if d not in excluded and not (base / d).is_symlink()]
        for name in names:
            if not name.endswith(".pi"):
                continue
            path = base / name
            if not path.is_symlink() and path.is_file():
                files[path.relative_to(root).as_posix()] = path.read_text(encoding="utf-8")
    return dict(sorted(files.items()))


def imports(files, errors):
    # Independent examples and libraries can introduce new entry points.
    pending = deque(files)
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
                if path == REUSE and literal[1] == "mindcore.pi":
                    target = "examples/native/mindcore.pi"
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
        if path != GUEST and re.search(r"\brt_sw_load\b", text):
            errors.append(f"{path}: use a checked register interface in {GUEST}")
        if (path not in (GUEST, "src/pi/swprobe.pi", "examples/native/guestcheck.pi")
                and re.search(r"\brt_sw_isolated\b", text)):
            errors.append(f"{path}: only the probe planner and its test have a private data window")
        if not path.startswith("src/pi/"):
            continue
        if path != "src/pi/swisa.pi" and re.search(r"\b(?:rt_sw_exec2?|sw_run)\b", text):
            errors.append(f"{path}: shared executor bypasses {GUEST}")
        calls = sorted(set(re.findall(r"\b(rt_sw_registers|rt_sw_window|rt_sw_isolated)\b", text)))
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
    for name, expected in routes.items():
        path = f"src/pi/{name}.pi"
        if clients.get(path) != expected:
            errors.append(f"{path}: expected private execution through {', '.join(expected)}")
    return clients


# These drivers use data instead of a function in optional slots. The two
# offline solvers pass examples to search directly. The three policy tests
# supply assembled words. All three live readers can compare rates.
def optional(entry, site, status):
    if site == "examples_of.f":
        return status == "null" and entry in ("arcmind", "oeis")
    return status == "data" and site == "sw_assemble.sw_guest_builder_fn" and entry in (
        "objectcheck", "procedurecheck", "workcheck")


# Names alone cannot establish a shared implementation. A standalone
# experiment can compile without the real module by defining its own copy.
# Reserve the actual entry points and the operations that guard their inputs.
AUTHORITY = {
    "reasoning": {"evidence_resolve", "evidence_reusable", "evidence_decide", "evidence_execution",
                  "evidence_inputs", "evidence_transfers", "transfer_value",
                  "world_program", "world_reusable", "cog_library", "world_value", "world_decision"},
    "transferquery": {"transfer_examples"},
    "discoverybook": {"discovery_resolve", "discovery_supported", "discovery_evidence",
                      "discovery_journal", "discovery_state", "discovery_record"},
    "profilelock": {"rt_deploy_lock", "rt_deploy_unlock"},
    "observations": {"discovery_path", "observation_path", "observation_lock", "observation_journal",
                     "observation_snapshot", "observation_commit", "observation_save",
                     "observation_fixture"},
    "walkenergy": {"walk_energy_turn"},
    "walkstudy": {"walk_study_publish"},
    "demonstrations": {"chat_demonstration"},
    "pairinstruments": {"pair_remember", "pair_probe"},
    "quantities": {"qty_investigate", "qty_replay"},
    "polynomials": {"chat_polynomial"},
    "actioncosts": {"action_replay", "action_prices", "action_result", "action_check"},
    "quantityprograms": {"chat_qty_binding", "qty_network", "qty_query"},
    "researchmemory": {"research_index", "research_recall", "research_record", "research_remember",
                       "research_disagrees", "research_observation"},
    "instrumentcall": {"instrument_call"},
    "worldtrace": {"world_ready_with", "world_sources", "world_trace", "world_trace_with"},
    "simulation": {"world_options", "world_imagine", "world_forecasts", "world_compare", "world_valid"},
    "swcognition": {"swc_run", "swc_word"},
    "cognition": {"prediction_accept", "cog_admit", "cog_answer_checked", "cog_candidates", "cog_prediction_reply",
                  "cog_pending_open", "cog_question", "cog_prepare", "cog_save", "cog_turn",
                  "cog_save_comparisons", "solver_turn", "cog_resume"},
    "curiosity": {"curiosity_experiment", "curiosity_control"},
    "predictions": {"prediction_record", "prediction_remember", "prediction_query", "prediction_current",
                    "prediction_replay", "prediction_recheck"},
    "situated": {"situated_answer"},
    "chatlessons": {"chat_handle", "chat_read_turn"},
    "conversation": {"converse", "converse_with"},
    "heedlessons": {"hm_command"},
    "chatprofile": {"profile_replace", "rt_profile_stage", "profile_read", "chat_data", "profile_path", "observation_source", "discovery_source",
                    "explicit_memory_path_ok", "explicit_memory_file_ok", "explicit_lesson_path",
                    "explicit_memory_location", "profile_record_key", "rt_memory_absolute", "rt_memory_single_link",
                    "profile_active", "profile_mode", "rt_profile_lease", "rt_profile_kind"},
    "bodymemory": {"body_commit"},
    "walkdecision": {"walking_decision", "walking_spent", "flat_energy"},
    "tasklanguage": {"task_typed"},
    "checkpoint": {"checkpoint_write"},
    "induce": {"induce_service_read", "induce_service_save", "induce_packages"},
    "minddriver": {"md_induction_night", "md_induction_run"},
    "mindmemory": {"memory_save", "memory_program_valid", "memory_record_valid", "memory_task_rows", "memory_records", "memory_executable",
                   "memory_discoveries", "discovery_ingest", "memory_restore_lessons", "memory_trace_path_ok",
                   "memory_trace_start"},
    "mindcore": {"practice_result_valid", "attempt_cached", "attempt_task_g", "practice_attempt",
                 "load_lib", "live_day", "live_night", "attempt_pools", "try_transport",
                 "night_offer", "effort_probe", "probe_retains", "judge_covers", "trace_write"},
    "mindrecall": {"recall_flags"},
    "legacywords": {"legacy_load", "legacy_decode", "legacy_parse", "legacy_save"},
    "judge": {"judge_attempt", "judge_assess", "judge_selection", "judge_practice", "judge_run",
              "score_tasks", "score_unit", "judge_improves"},
    "replay": {"replay_eligible", "replay_evaluate"},
    "trialpolicy": {"trial_policy", "trial_policy_key"},
}
DEFINITIONS = {skill: f"src/pi/{module}.pi" for module, skills in AUTHORITY.items() for skill in skills}
JOURNALS = {"demonstrations.txt": "observation_source", "cognition.txt": "discovery_source"}
# These call boundaries also apply when compiling a single program outside
# the audit. Keep the compiler declarations and graph policy in agreement.
DIRECT_OWNERS = {
    "md_induction_run": {"md_induction_night"},
    "profile_replace": {"memory_save", "checkpoint_write", "body_commit", "legacy_save"},
    "profile_path": {"chat_data", "observation_path", "discovery_path"},
    "observation_path": {"observation_journal", "observation_commit", "observation_fixture"},
    "discovery_path": {"discovery_journal", "observation_save"},
    "observation_commit": {"pair_remember", "walk_energy_turn", "walk_study_publish",
                           "chat_demonstration", "cog_turn"},
    "observation_save": {"cog_save"},
    "observation_fixture": {"main"},
    "cog_save": {"cog_save_comparisons", "solver_turn", "cog_turn", "cog_resume", "cog_admit",
                 "cog_answer_checked", "curiosity_control", "chat_demonstration", "pair_probe",
                 "qty_investigate", "chat_qty_binding", "walk_study_publish"},
    "discovery_resolve": {"evidence_resolve"},
    "world_program": {"evidence_resolve", "discovery_supported"},
    "discovery_supported": {"world_program"},
    "world_reusable": {"evidence_reusable"},
    "world_trace": {"evidence_decide"},
    "world_sources": {"world_ready_with", "world_trace_with"},
    "world_trace_with": {"world_trace", "world_sources"},
    "transfer_examples": {"evidence_transfers"},
    "cog_candidates": {"world_options"},
    "flat_energy": {"walking_decision"},
    "prediction_query": {"situated_answer"},
    "prediction_current": {"prediction_query", "prediction_recheck"},
    "prediction_record": {"prediction_replay", "cog_prediction_reply"},
    "prediction_remember": {"prediction_accept"},
    "memory_discoveries": {"memory_restore_lessons", "discovery_ingest"},
    "memory_executable": {"memory_program_valid"},
    "practice_result_valid": {"attempt_cached", "practice_attempt"},
}
OBSERVATION_WRITERS = {"observation_commit", "observation_save", "observation_fixture"}


def profile_access(path, reader, errors):
    # Check literals even in unused helpers. A filename passed through a
    # record, closure or imported alias need never appear next to chat_data.
    for owner, literal in reader.literals():
        if path == "src/pi/chip.pi" and literal == ".pi-profile/":
            continue  # Validate an explicitly supplied path.
        record = posixpath.normpath(literal.replace("\\", "/"))
        if path != "src/pi/chatprofile.pi" and (record == ".pi-profile" or record.startswith(".pi-profile/")):
            errors.append(f"{path}: use chat_data to resolve profile paths")
            break
        # A private trial or static fixture can have its own nested copy.
        source = JOURNALS.get((record[4:] if record.startswith("out/") else record).casefold())
        if source and (owner != source or path != DEFINITIONS[source]):
            errors.append(f"{path}: {record} belongs to {source} in {DEFINITIONS[source]}")
            break


def check_direct_rules(path, reader, errors):
    """Match top-level reach declarations, even for currently unused writers."""
    missing = {target for target in DIRECT_OWNERS if DEFINITIONS[target] == path}
    tokens = reader.tokens
    if not missing and "reach" not in tokens:
        return
    i = 0
    while tokens[i]:
        if tokens[i] != "{":
            i += 1
            continue
        # Skip whole bodies. A nested declaration, comment or quoted example
        # cannot stand in for the compiler policy on the defining module.
        start = i
        end = reader.end[start]
        i = end + 1
        if tokens[start - 1] != "reach" or tokens[start + 1] != "direct":
            continue
        target = tokens[start + 2]
        if target not in DIRECT_OWNERS:
            continue
        if path != DEFINITIONS[target]:
            errors.append(f"{path}: reach direct {target} belongs in {DEFINITIONS[target]}")
            continue
        if target not in missing:
            errors.append(f"{path}: duplicate reach direct {target}")
            continue
        missing.remove(target)
        owners = tokens[start + 4:end]
        expected = DIRECT_OWNERS[target]
        if tokens[start + 3] != "from" or len(owners) != len(expected) or set(owners) != expected:
            errors.append(f"{path}: reach direct {target} must list exactly these owners: {' '.join(sorted(expected))}")
    for target in sorted(missing):
        errors.append(f"{path}: missing reach direct {target}")


def declarations(files, errors):
    modules = {}
    for path, text in files.items():
        try:
            reader = Reader(text)
            modules[path] = reader.skills
            check_direct_rules(path, reader, errors)
            profile_access(path, reader, errors)
        except (IndexError, KeyError, ValueError) as exc:
            errors.append(f"{path}: cannot trace Pi source: {exc}")
            modules[path] = {}
        for skill in modules[path]:
            expected = DEFINITIONS.get(skill)
            if expected and expected != path:
                errors.append(f"{path}: {skill} must use the definition in {expected}")
    return modules


def is_host(files, path):
    return not path.startswith("softwell/pi/") and files.get(path, "").partition("\n")[0].strip() != SOFTWELL


def executable_paths(files, graph, native, guests, errors, entries=None):
    if entries is None:
        entries = {}
    modules = declarations(files, errors)
    for skill, expected in DEFINITIONS.items():
        if skill not in modules.get(expected, {}):
            errors.append(f"{expected}: missing authority {skill}")
    builtins = files.get(COMPILER, "").partition("skill builtins()")[2].partition("skill ")[0]
    primitives = set(re.findall(r'"(\w+)":\s*\[', builtins))
    programs = {}
    indirect = {}
    registered = set(native) | set(guests) | {COMPILER}
    extra = [p for p in graph if p not in registered and "main" in modules[p]]
    for path in (REUSE, FORCED):
        if path not in extra:
            errors.append(f"{path}: missing research main")
    for path in [*native, *guests, COMPILER, *sorted(extra, key=lambda p: p not in (REUSE, FORCED))]:
        name = Path(path).stem
        if name in programs:
            # A new standalone main can share a filename with an existing
            # executable. Never inherit its evidence or optional callbacks.
            name = path
        entries[name] = path
        host = is_host(files, path)
        skills = {}
        for dep in paths(graph, path, host):
            if not host and dep == RUNTIME:
                errors.append(f"{path}: Softwell program depends on host runtime")
            imported = modules.get(dep, {})
            for duplicate in skills.keys() & imported.keys():
                errors.append(f"{path}: two definitions of {duplicate} in this executable")
            skills.update(imported)
        if "main" in skills and skills["main"].params:
            errors.append(f"{path}: executable main() must take no arguments")
        evidence = {}
        calls, sites = trace(skills, builtins=primitives, evidence=evidence)
        if "main" not in calls:
            errors.append(f"{path}: no executable main")
        for site, choices in sites.items():
            status = evidence[site]["status"]
            if status in ("unknown", "partial") or (not choices and not optional(name, site, status)):
                errors.append(f"{path}: no callback target for {site} ({status})")
        programs[name] = calls
        indirect[name] = sites
    return programs, indirect


def enforce_boundaries(name, calls, errors, entry=None):
    """Guard every entry, even if the same program has another valid route."""
    # A later operation might perform the same check on different inputs.
    # In particular, validating a proposed test does not validate the goal.
    direct = {
        "cog_answer_checked": {"evidence_inputs", "world_options"},
        "world_compare": {"evidence_inputs", "world_forecasts"},
        "world_forecasts": {"evidence_inputs", "swc_readings"},
        "world_valid": {"evidence_inputs"},
        "cog_pending_open": {"evidence_inputs", "cog_question", "world_trial"},
        "cog_admit": {"cog_prepare", "world_decision"},
        "practice_result_valid": {"memory_word_mask", "recall_flags", "try_transport", "memory_task_rows"},
        "effort_probe": {"night_offer", "practice_attempt", "probe_retains"},
        "probe_retains": {"judge_covers"},
        "profile_mode": {"rt_profile_kind", "rt_profile_lease"},
        "chat_data": {"profile_path", "observation_source", "discovery_source", "profile_record_key"},
        "explicit_memory_path_ok": {"observation_source", "discovery_source", "explicit_memory_file_ok",
                                    "explicit_memory_location"},
        "explicit_memory_location": {"rt_memory_absolute", "rt_profile_kind", "profile_record_key"},
        "explicit_memory_file_ok": {"rt_profile_kind", "rt_memory_single_link"},
        "explicit_lesson_path": {"explicit_memory_path_ok", "chat_data", "explicit_memory_file_ok"},
        "converse": {"explicit_memory_path_ok", "load_facts"},
        "converse_with": {"explicit_memory_path_ok"},
        "hm_command": {"explicit_lesson_path"},
        "memory_trace_path_ok": {"explicit_memory_path_ok", "chat_data", "explicit_memory_file_ok"},
        "memory_trace_start": {"memory_trace_path_ok"},
        "trace_write": {"memory_trace_path_ok"},
        "shard_main": {"explicit_memory_path_ok"},
        "eval_sharded": {"explicit_memory_path_ok"},
        "write_mind_state": {"explicit_memory_path_ok"},
        "legacy_load": {"explicit_memory_path_ok", "profile_read", "legacy_decode"},
        "legacy_save": {"explicit_memory_path_ok", "legacy_decode", "save_lib", "profile_replace"},
        "profile_replace": {"rt_profile_stage", "profile_read", "explicit_memory_file_ok", "rt_move"},
        "checkpoint_write": {"profile_replace", "checkpoint_text"},
        "memory_save": {"profile_replace"},
        "body_commit": {"profile_replace", "body_decode", "body_encode", "sw_clock_read"},
        "deployment_ready": {"explicit_memory_path_ok", "deployment_profile"},
        "deployment_save_improvement": {"explicit_memory_path_ok", "deployment_profile"},
        "induce_service_read": {"explicit_memory_path_ok", "profile_read"},
        "induce_service_save": {"explicit_memory_path_ok", "memory_save", "induce_service_read"},
        "induce_packages": {"mind_settings_text", "word_decode_local", "json_record"},
        "md_induction_night": {"explicit_memory_file_ok", "rt_profile_kind", "rt_deploy_lock",
                               "rt_deploy_unlock", "md_induction_run"},
        "md_induction_run": {"induce_service_save", "induce_service_read", "json_record",
                               "json_record_text", "induce_packages"},
        "observation_path": {"profile_path", "observation_source"},
        "discovery_path": {"profile_path", "discovery_source"},
        "profile_path": {"profile_active"},
        "profile_read": {"rt_memory_single_link", "rt_profile_kind", "rt_file_size", "rt_read_at"},
        "observation_lock": {"rt_deploy_lock", "explicit_memory_file_ok"},
        "observation_journal": {"observation_path", "profile_read"},
        "discovery_journal": {"discovery_path", "profile_read"},
        "observation_snapshot": {"observation_journal", "discovery_journal", "discovery_state"},
        "observation_commit": {"observation_path", "discovery_journal", "profile_read", "rt_append_file",
                               "observation_lock", "rt_deploy_unlock"},
        "observation_fixture": {"observation_path", "explicit_memory_file_ok", "profile_mode", "chat_data",
                                "profile_read", "rt_write_file", "observation_lock", "rt_deploy_unlock"},
        "observation_save": {"discovery_path", "rt_append_file", "rt_profile_kind", "rt_file_size",
                             "observation_journal", "discovery_journal", "discovery_record",
                             "observation_lock", "rt_deploy_unlock"},
        "cog_save": {"observation_save"},
        "research_index": {"profile_read", "chat_data", "research_record", "research_missing_bit"},
        "research_remember": {"chat_data", "research_record", "research_missing_bit", "rt_append_file",
                              "profile_read", "rt_deploy_lock", "rt_deploy_unlock"},
        "research_recall": {"research_index", "bench_recall", "research_observation"},
        "research_observation": {"research_disagrees"},
    }
    if entry in ("examples/native/mind.pi", "examples/native/heed.pi"):
        direct["main"] = {"explicit_memory_path_ok", "explicit_lesson_path"}
    if entry in ("examples/native/memorycheck.pi", "examples/native/checkpointcheck.pi"):
        direct["main"] = {"explicit_memory_path_ok"}
    if entry == "examples/native/mindsvc.pi":
        for mode in ("md_seed_mode", "md_run_mode", "md_m5_mode", "md_hostday_mode"):
            direct[mode] = {"explicit_memory_path_ok"}
    if entry == "examples/native/heedsvc.pi":
        direct["main"] = {"explicit_memory_path_ok", "induce_service_read", "json_record", "induce_packages",
                          "json_record_text", "induce_service_save"}
    for caller, checks in direct.items():
        if caller in calls:
            for target in sorted(checks.difference(calls[caller])):
                errors.append(f"{name}: {caller} must call {target} directly")
    # Trace resolves closures and recorded function values into call edges.
    # A new direct or indirect caller of an internal operation needs review.
    owners = {
        **DIRECT_OWNERS,
        # The compiler sees only a skill named main. Bind that permission
        # to the isolated withdrawal driver in the per-program audit.
        "observation_fixture": DIRECT_OWNERS["observation_fixture"] if entry == "examples/native/discoverynight.pi" else set(),
        "observation_source": {"chat_data", "observation_path", "discovery_evidence", "cog_prepare",
                               "explicit_memory_path_ok"},
        "discovery_source": {"chat_data", "discovery_path", "explicit_memory_path_ok"},
        "observation_lock": {"observation_commit", "observation_fixture", "observation_save"},
        "profile_read": {"observation_journal", "discovery_journal", "observation_commit", "observation_fixture",
                         "research_index", "research_remember", "legacy_load", "profile_replace", "induce_service_read"},
        "evidence_decide": {"world_decision", "world_imagine"},
        "swc_run": {"evidence_execution", "swc_word"},
        "cog_admit": {"cog_answer_checked", "curiosity_experiment"},
        "situated_answer": {"chat_read_turn"},
        "legacy_parse": {"legacy_decode", "legacy_parse"},
        "attempt_cached": {"live_day", "live_night"},
        "attempt_task_g": {"practice_attempt", "judge_attempt"},
        "judge_attempt": {"score_tasks", "score_unit"},
        "judge_assess": {"judge_run", "replay_evaluate"},
        "judge_selection": {"judge_improves", "replay_eligible"},
    }
    if name == "self":
        owners["situated_answer"].add("answer_to")
    if name == "generations":
        owners["judge_attempt"].add("measure")
    if name == "frontier":
        owners["judge_assess"].add("run_arm")
    if name in ("frontier", "replaycheck"):
        owners["judge_selection"].add("main")
    # These executable controls compare raw search implementations.
    # A new study must submit a result to practice or independent scoring.
    controls = {
        "analogycheck": {"check_unit"},
        "crepcheck": {"check_analogy_arms", "check_full", "check_search", "check_unit"},
        "hdpidiag": {"main"},
        "swmind2": {"solve_uses"},
    }
    owners["attempt_task_g"].update(controls.get(name, ()))
    for caller, targets in calls.items():
        for target in targets:
            if target in owners and caller not in owners[target]:
                errors.append(f"{name}: {caller} bypasses the shared entry to {target}")
    # A preview or report must not acquire a writer through a helper.
    writers = OBSERVATION_WRITERS | {
        "observation_lock", "rt_deploy_lock", "cog_save", "prediction_accept", "body_commit", "pair_probe",
        "research_remember",
        "memory_save", "profile_replace", "rt_profile_stage", "checkpoint_write", "rt_append_file", "rt_write_file",
        "rt_chat_unlink", "rt_move", "rt_spawn", "rt_spawn_out", "rt_sw_ssd_save",
        "rt_sw_fs_write", "rt_sw_fs_append", "rt_sw_fs_create", "rt_sw_fs_delete"}
    for reader in ("profile_read", "observation_snapshot", "observation_journal", "discovery_journal", "discovery_state",
                   "research_recall", "research_index", "bench_recall", "qty_replay", "action_replay", "chat_polynomial",
                   "prediction_query", "situated_answer", "chat_read_turn", "world_imagine", "task_preview",
                   "evidence_resolve", "evidence_decide", "evidence_reusable", "evidence_execution", "evidence_transfers",
                   "walking_decision", "memory_task_rows", "memory_program_valid", "memory_record_valid",
                   "memory_discoveries", "judge_practice", "judge_selection"):
        if reader not in calls:
            continue
        reached = paths(calls, reader, host=False)
        for target in sorted(writers.intersection(reached)):
            errors.append(f"{name}: read-only path reaches a writer: {' -> '.join(reached[target])}")


def observation_access(programs):
    """One witness per caller, including parallel routes to the same writer."""
    operations = OBSERVATION_WRITERS | {"observation_snapshot", "observation_journal", "discovery_journal", "cog_save"}
    result = {}
    for name, calls in programs.items():
        if operations.isdisjoint(calls):
            continue
        chains = paths(calls, "main", host=False)
        routes = {}
        for caller, targets in calls.items():
            for target in operations.intersection(targets):
                routes.setdefault(target, {})[caller] = [*chains[caller], target]
        result[name] = routes
    return result


def shared_paths(programs, indirect, errors, entry_points):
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
        "chat_data": ["profile_path"],
        "profile_path": ["profile_active"],
        "profile_active": ["profile_mode"],
        "profile_mode": ["rt_profile_kind", "rt_profile_lease"],
        "memory_restore_lessons": ["memory_discoveries", "memory_record_valid", "memory_same_program", "memory_task_rows", "verify"],
        "discovery_ingest": ["memory_discoveries", "memory_same_program"],
        "memory_discoveries": ["evidence_reusable", "transfer_programs", "ser"],
        "evidence_resolve": ["discovery_resolve", "world_program"],
        "evidence_reusable": ["evidence_resolve", "world_reusable"],
        "world_program": ["discovery_supported", "cog_fit", "verify", "demo_guard"],
        "discovery_resolve": ["demo_guard", "rates_compare"],
        "demo_guard": ["demo_inferred"],
        "discovery_supported": ["dim_unique", "dim_project"],
        "dim_unique": ["dim_transfer"],
        "world_reusable": ["world_alternatives"],
        "transfer_programs": ["evidence_transfers", "transfer_bind"],
        "evidence_transfers": ["transfer_examples", "demo_worked", "demo_matches"],
        "pair_replay": ["instrument_matches"],
        "instrument_matches": ["instrument_call"],
        "memory_record_valid": ["memory_shape"],
        "memory_program_valid": ["memory_shape", "memory_executable"],
        "memory_task_rows": ["examples_of", "held_inputs", "extra_inputs", "memory_program_valid", "check_candidate", "verify"],
    }
    questions = {
        "prediction_query": ["prediction_state", "cog_library", "world_decision", "prediction_record"],
        "prediction_record": ["observation_support"],
        "prediction_current": ["transfer_fit", "prediction_word_record", "cog_library", "prediction_replay"],
        "prediction_replay": ["world_decision", "prediction_record"],
        "transfer_fit": ["evidence_transfers", "transfer_bind"],
        "transfer_value": ["evidence_inputs", "swc_word"],
        "prediction_word_record": ["observation_support", "prediction_word_shape"],
        "prediction_recheck": ["prediction_current", "observation_support"],
        "prediction_page": ["checkpoint_parse"],
        "discovery_rows": ["observation_support"],
        "chat_meaning": ["chat_readings"],
        "chat_readings": ["tg_learn", "tg_understand"],
        "situated_answer": ["prediction_query", "chat_meaning", "history_programs", "flat_energy", "profile_word_report", "sw_clock_current"],
        "history_programs": ["history_practice", "load_lessons", "memory_restore", "discovery_ingest",
                             "practice_curriculum", "profile_word_view"],
        "history_practice": ["practice_records"],
        "memory_restore": ["memory_restore_lessons"],
        "walking_model": ["cog_library", "terrain_model"],
        "walking_forecast": ["walking_decision"],
        "walking_decision": ["flat_energy", "terrain_forecast", "walk_endpoints"],
        "flat_energy": ["world_value", "walk_energy_pair"],
        "prediction_frame": ["walk_energy_pair"],
        "world_value": ["world_decision"],
        "world_decision": ["evidence_decide"],
        "evidence_decide": ["evidence_inputs", "world_trace"],
        "evidence_execution": ["swc_run", "cog_eval", "sev"],
        "world_trace": ["world_trace_with", "world_saved_models"],
        "world_trace_with": ["demo_agrees", "evidence_execution", "world_sources"],
    }
    dialogue = {
        "checkpoint_managed": ["profile_mode"],
        "demo_probe_open": ["demo_current", "demo_probe_question"],
        "chat_session_turn": ["chat_nested_question", "prediction_archive", "situated_answer", "task_budget_visit", "task_turn", "transfer_fit",
                              "chat_open_probe", "world_trial", "walk_study_agree"],
        "prediction_archive": ["checkpoint_write"],
        "chat_mind_turn": ["chat_poll_wait", "chat_run", "chat_spawn"],
        "chat_program_turn": ["population_indices"],
        "population_indices": ["population_genomes", "trial_policy_key"],
        "chat_ask": ["profile_question"],
        "chat_handle": ["chat_read_turn", "prediction_recheck", "chat_self_question"],
        "chat_read_turn": ["situated_answer", "chat_learning_report", "chat_body_lessons", "terrain_query",
                           "evidence_query", "probability_query", "chat_apply_steps", "station_gloss", "chat_grounded",
                           "chat_research_memory", "qty_replay", "chat_polynomial", "action_replay"],
        "chat_polynomial": ["qty_functions"],
        "action_replay": ["qty_network", "action_prices", "action_order", "bench_recall", "sensor_saved",
                          "chat_known_outcomes", "action_check", "action_result"],
        "chat_grounded": ["research_recall"],
        "chat_research_memory": ["research_recall"],
        "chat_research": ["research_recall"],
        "chat_known_outcomes": ["research_index"],
        "chat_follow_goal": ["chat_known_outcomes", "bench_recall", "research_observation"],
        "action_probe": ["chat_known_outcomes", "bench_recall", "research_disagrees"],
        "bench_recall": ["bench_stamp", "bench_value", "instrument_call"],
        "chat_state": ["prediction_state"],
        "chat_demonstration": ["demo_probe_open", "cog_chat_answer", "cog_compare_arithmetic", "prediction_word_record", "prediction_accept",
                               "cog_pending_stale"],
        "cog_chat_answer": ["cog_answer_checked"],
        "demo_after_read": ["demo_reply"],
        "cog_compare_arithmetic": ["cog_answer_checked"],
        "chat_qty_binding": ["evidence_reusable"],
        "cog_turn": ["cog_pending_stale", "evidence_reusable"],
        "qty_investigate": ["cog_pending_stale", "cog_answer_budget"],
        "cog_pending_stale": ["demo_disputed", "demo_inferred", "world_trial"],
        "cog_library": ["evidence_resolve"],
        "cog_answer_budget": ["cog_answer_checked"],
        "cog_answer_checked": ["world_decision", "evidence_execution", "world_options", "demo_disputed", "demo_after_read"],
        "cog_pending_open": ["world_options", "cog_question", "evidence_inputs"],
        "world_options": ["world_saved_models", "world_rival_models", "cog_candidates"],
        "world_search": ["world_options"],
        "world_compare": ["world_search", "demo_disputed"],
        "future_compare": ["world_search"],
        "world_imagine": ["world_decision", "transfer_fit", "world_word_trace", "walk_energy_pair"],
        "walk_energy_query": ["walk_energy_pair"],
        "world_word_trace": ["transfer_value"],
        "qty_compute": ["world_value"],
        "qty_stock_answer": ["cog_prediction_reply"],
        "qty_replay": ["qty_network", "prediction_replay", "qty_search", "qty_query"],
        "qty_network": ["observation_snapshot", "cog_library"],
        "qty_query": ["prediction_sources"],
        "cog_prediction_reply": ["prediction_remember", "prediction_record", "cog_save_comparisons"],
        "cog_prepare": ["dim_unique", "dim_sources", "evidence_resolve"],
        "cog_admit": ["world_decision"],
        "dim_search": ["dim_transfer"],
        "dim_transfer": ["dim_tier", "dim_sources"],
        "curiosity_run": ["curiosity_followup", "curiosity_experiment"],
        "curiosity_followup": ["prediction_replay"],
        "curiosity_topic": ["world_options"],
        "curiosity_experiment": ["world_options", "curiosity_forecast", "pair_read", "cog_save_comparisons", "demo_inferred"],
        "body_turn": ["body_commit"],
        "episode_manual": ["body_commit"],
        "episode_commit": ["body_commit"],
        "body_commit": ["body_decode", "body_encode", "sw_clock_read"],
        "walk_study_stage": ["world_options"],
        "task_turn": ["task_preview", "task_execute", "task_walk_plan"],
        "task_walk_plan": ["task_phrase", "task_walk_search"],
        "task_walk_search": ["station_policy", "walking_model"],
        "task_walk_edges": ["walking_decision"],
        "task_count_with_rates": ["walking_decision", "world_value"],
        "task_typed": ["task_groundings"],
        "task_phrase": ["task_groundings"],
        "station_turn": ["task_typed"],
        "object_seek": ["task_typed"],
        "route_turn": ["task_phrase"],
        "task_compile": ["task_phrase", "transfer_fit"],
        "future_action": ["world_ready", "evidence_execution", "demo_agrees"],
        "task_execute": ["task_route_count", "task_walk", "walking_spent", "body_commit"],
        "walking_spent": ["walk_energy_reading"],
        "task_search_stops": ["task_crossings"],
        "task_walk_stops": ["task_crossings"],
        "task_route_stops": ["task_deferred_rates"],
        "task_crossings": ["terrain_forecast"],
        "task_preview": ["task_deferred_rates", "task_route_count", "task_search_stops", "task_walk_stops", "task_route_stops"],
        "world_trial": ["world_forecasts"],
        "world_forecasts": ["world_ready", "swc_readings", "evidence_inputs"],
        "world_predictions": ["evidence_execution"],
        "swc_readings": ["evidence_execution"],
        "world_ready": ["world_ready_with"],
        "walk_study_agree": ["world_ready_with"],
        "task_budget_visit": ["walking_decision", "walking_model", "walking_spent"],
        "task_route_count": ["world_value", "transfer_value"],
    }
    practice = {
        "mind_profile_settings": ["mind_settings_text"],
        "live_state": ["practice_curriculum", "word_decode_local"],
        "memory_records": ["md_episode_record"],
        "memory_load": ["js_record_at"],
        "mind_checkpoint_restore": ["memory_record_valid", "memory_restore_lessons", "memory_profile_wake", "memory_uses_chat", "word_wake",
                                    "mind_checkpoint_curriculum", "mind_checkpoint_stale"],
        "mind_checkpoint_value": ["mind_checkpoint_curriculum"],
        "word_wake": ["word_merge"],
        "memory_profile_wake": ["discovery_ingest"],
        "live_night": ["memory_uses_chat", "discovery_ingest", "attempt_cached", "memory_records"],
        "memory_apply": ["memory_uses_chat", "memory_restore_lessons"],
        "memory_trace_start": ["sw_clock_current"],
        "live_day": ["sw_mind_schedule", "practice_queue", "practice_queue_names", "attempt_cached", "memory_task_rows"],
        "attempt_cached": ["practice_result_valid", "practice_attempt"],
        "practice_attempt": ["attempt_task_g", "practice_result_valid"],
        "effort_probe": ["night_offer", "practice_attempt", "judge_covers"],
        "hdpi_night": ["practice_attempt"],
        "practice_result_valid": ["memory_program_valid", "memory_task_rows", "recall_flags", "try_transport"],
    }
    contracts = {}
    for name, entries in readers.items():
        needs = {"main": [*entries, "load_lessons"], **common}
        if name in ("mind", "mindsvc"):
            needs.update(practice)
            needs["main"].extend(["live_finish", "mind_report"])
            needs["mind_report"] = ["score_sequential"]
            needs["score_sequential"] = ["score_unseen"]
            needs["score_unseen"] = ["score_unit"]
            needs["score_unit"] = ["judge_attempt", "crep_replay_search"]
            needs["crep_replay_search"] = ["crep_verify"]
            needs["crep_verify"] = ["word_decode_program", "memory_program_valid", "check_candidate"]
            if name == "mind":
                needs["shard_main"] = ["read_mind_state", "score_unit"]
                needs["read_mind_state"] = ["word_decode_local", "memory_program_valid", "mind_settings_text"]
            else:
                needs["md_hostday_mode"] = ["mind_settings_text"]
                needs["md_load_genome"] = ["mind_settings_text"]
                needs["md_run_days"] = ["md_next_day", "md_step"]
                needs["md_load_mode"] = ["md_next_day", "md_step"]
                needs["md_step"] = ["live_day", "live_night"]
            needs[entries[0]] = ["live_state", "live_day", "live_night", "mind_checkpoint_restore",
                                 "memory_trace_start", "word_export"]
        else:
            needs.update(questions)
            if name == "self":
                needs["answer_to"] = ["situated_answer"]
                needs["main"].append("profile_question")
            else:
                needs.update(dialogue)
                for entry in entries:
                    needs[entry] = ["chat_session_turn"]
        contracts[name] = needs

    # Independent experiments share the verifier and scorer, keeping their
    # own examples. Check each driver separately, including locked trials.
    selection = {
        "judge_practice": ["practice_curriculum", "memory_task_rows"],
        "judge_assess": ["judge_practice"],
        "judge_attempt": ["judge_with_genome", "attempt_task_g"],
        "score_tasks": ["judge_attempt"],
        "memory_task_rows": common["memory_task_rows"],
    }
    for name in ("improve", "population", "hyperspeed"):
        entry = "judge_evidence" if name == "improve" else "evaluate"
        contracts[name] = {"main": [entry], entry: ["judge_run"],
                           "judge_run": ["trial_policy", "judge_assess", "live", "score_tasks"], **selection}
    contracts["improve"]["main"].extend(["mind_settings_text", "mind_profile_base", "judge_selection"])
    for name in ("population", "hyperspeed"):
        contracts[name]["population_run"] = ["population_genomes"]
    contracts["frontier"] = {"main": ["run_arm", "mind_profile_settings", "frontier_suite_error", "judge_selection"],
                             "single_arm": ["frontier_suite_error"],
                             "run_arm": ["trial_policy", "live", "judge_assess"], **selection}
    for name in ("replay", "swmind4"):
        dream = "replay_dream" if name == "replay" else "m4_dream_mode"
        contracts[name] = {
            "main": ["replay_life", "replay_evaluate", dream],
            dream: ["replay_choose", "replay_trial_policy", "replay_ordered", "replay_life", "replay_evaluate"],
            "replay_trial_policy": ["mind_settings_text"],
            "replay_life": ["trial_policy", "replay_needs_chat", "replay_complete", "live_day", "live_night", "live_finish", "memory_records"],
            "replay_consistent": ["memory_task_rows"],
            "replay_cache_populate": ["replay_needs_chat", "replay_complete"],
            "replay_complete": ["replay_genome", "replay_curriculum", "replay_episodes", "practice_queue", "practice_queue_names"],
            "replay_genome": ["replay_lessons", "load_lessons", "memory_trace_lessons"],
            "replay_curriculum": ["practice_curriculum"],
            "live_day": ["attempt_cached"],
            "live_night": ["attempt_cached"],
            "replay_episodes": ["memory_record_valid"],
            "replay_evaluate": ["score_tasks", "judge_assess"],
            "replay_choose": ["replay_eligible"],
            "replay_eligible": ["judge_selection"],
            **selection,
        }
    contracts["swmind4"]["replay_probe_lib"] = ["memory_task_rows"]
    contracts["generations"] = {"main": ["live", "practice_attempt", "load_lessons"], "measure": ["judge_attempt"]}
    contracts["mind-reuse"] = {"main": ["solve_recall", "memory_check_library", "sev", "examples_of",
                                        "word_decode_local", "memory_program_valid", "recall_examples", "recall_verified"]}
    contracts["force-hidden"] = {"main": ["forced"]}
    contracts["agent"] = {"converse_with": ["handle"], "handle": ["answer", "add_fact"]}
    contracts["heed"] = {"main": ["practice_attempt", "examples_of"], "hd_rounds": ["practice_attempt"]}
    contracts["heedsvc"] = {"main": ["practice_attempt", "examples_of"]}
    contracts["induce"] = {"main": ["verify"]}
    for name in ("learn", "listlearn"):
        contracts[name] = {"main": ["verify", "legacy_load", "legacy_save"]}

    # A direct call elsewhere cannot discharge the callback obligation.
    def require(name, site, *providers):
        choices = indirect.get(name, {}).get(site, [])
        got = {v.partition("@")[0] for v in choices}
        for provider in providers:
            if provider not in got:
                errors.append(f"{name}: {site} does not invoke a callback from {provider}")

    require("mind", "mind_report.evaluate_life", "eval_scores")
    require("research", "instrument_call.read", "instrument_bench")
    require("mindsvc", "mind_report.evaluate_life", "score_sequential")
    require("agent", "converse_with.respond", "handle")
    require("habits", "filter.fn_given", "main")
    require("habits", "map.fn_given", "edit_distance")
    # Sharing the pure comparator must never give the self-check a path
    # to publish discoveries, answers, measurements or physical actions.
    for writer in ("cog_save", "prediction_accept", "body_commit", "pair_probe"):
        if writer in programs.get("self", {}):
            errors.append(f"self: read-only question can reach {writer}")
    for name in ("chat", "ask"):
        require(name, "instrument_call.read", "instrument_bench")
    for name in readers:
        require(name, "instrument_call.read", "instrument_measure")
        require(name, "sw_assemble.sw_guest_builder_fn", "body_motor_program", "swbody_state_program",
                "swtrial_change_program", "swworld_walk")
    for name in ("improve", "hyperspeed", "population"):
        require(name, "examples_of.f", "own_exam")
    require("frontier", "examples_of.f", "frontier_tasks", "frontier_tasks_from_text")
    require("generations", "examples_of.f", "hard_tasks")
    require("heed", "hd_agrees.f", "hd_new_lists")
    for name in ("learn", "listlearn"):
        require(name, "examples_of.f", "problems", "unseen")
    for site in ("ex1.f", "ex2.f"):
        require("induce", site, "main")

    # The named contracts require the entry points to stay connected.
    # Additionally, inherit obligations at each shared skill reached by
    # any executable, including a new standalone experiment or test driver.
    inherited = {
        **common, **questions, **dialogue, **practice, **selection,
        "world_saved_models": ["feature_reuse", "feature_compositions"],
        "population_genomes": ["mind_profile_settings"],
        "mind_profile_base": ["mind_settings_text"],
        "deployment_snapshot_locked": ["mind_profile_base"],
        "solve_recall": ["recall_flags", "recall_verified"],
        "recall_verified": ["check_candidate"],
        "judge_selection": ["judge_retains", "judge_verdict"],
        "judge_improves": ["judge_selection"],
        "improve_next": ["trial_policy_key"],
        "replay_ordered": ["trial_policy_key"],
        "score_unit": ["judge_attempt"],
        "memory_check_library": ["word_library_valid"],
        "load_lib": ["word_decode_local"],
        "legacy_load": ["legacy_decode", "profile_read", "explicit_memory_path_ok"],
        "legacy_save": ["legacy_decode", "save_lib", "profile_replace"],
        "legacy_decode": ["legacy_parse", "legacy_header"],
        "legacy_parse": ["legacy_symbol"],
        "replay_life": ["replay_complete", "live_day", "live_night", "live_finish"],
        "replay_evaluate": ["score_tasks", "judge_assess"],
    }
    result = {}
    for name, calls in programs.items():
        enforce_boundaries(name, calls, errors, entry_points[name])
        if name == "name":
            result.setdefault(name, {})["main"] = [
                "word_decode_line", "word_library_valid", "word_decode_program", "memory_program_valid"]
        if name == "research":
            result.setdefault(name, {})["main"] = ["research_recall", "research_remember"]
        for origin, targets in inherited.items():
            if origin in calls:
                result.setdefault(name, {})[origin] = list(targets)
    for name, needs in contracts.items():
        calls = programs.get(name, {})
        path = {"mind-reuse": REUSE, "force-hidden": FORCED}.get(name, f"examples/native/{name}.pi")
        if name not in ("agent", "learn", "listlearn", "induce", "force-hidden"):
            require(name, "examples_of.f", "list_tasks")
            require(name, "apply_values.action", "value_action")
            for loop in ("element_values", "fold_run", "rec2_run"):
                require(name, loop + ".step", "step_for", "prepare_eval")
            if name not in ("chat", "ask", "self"):
                needs["solve_recall"] = ["recall_flags", "recall_verified"]
                needs["recall_verified"] = ["check_candidate"]
        if name == "mind-reuse" and "sev" not in calls.get("main", ()):
            errors.append(f"{path}: the evaluation driver must call sev directly")
        for origin, targets in needs.items():
            required = result.setdefault(name, {}).setdefault(origin, [])
            required.extend(target for target in targets if target not in required)
    for name, needs in result.items():
        calls = programs.get(name, {})
        for origin, targets in needs.items():
            chains = paths(calls, origin, host=False)
            result[name][origin] = {}
            for target in targets:
                if target not in chains or target not in calls:
                    errors.append(f"{name}: no call path from {origin} to {target}")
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
    entries = {}
    programs, indirect = executable_paths(files, graph, native, guests, errors, entries)
    modules = {p: {"targets": [], "path": []} for p in graph if p.startswith("src/pi/")}
    # Prefer a chat witness when possible. Keep all target names so users
    # can distinguish a native test driver from a deployed worker.
    for entry in sorted(entries.values(), key=lambda path: path != CHAT):
        if entry not in graph:
            continue
        reached = paths(graph, entry, host=is_host(files, entry))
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
        required.extend(["reasoning", "worldtrace", "mindmemory", "wordexchange"])
        if name in ("mind", "mindsvc"):
            required.append("swmind")
        for dep in required:
            module = f"src/pi/{dep}.pi"
            if target not in modules.get(module, {}).get("targets", []):
                errors.append(f"{target}: missing shared Softwell dependency {module}")
    checks = shared_paths(programs, indirect, errors, entries)
    stats = {
        "programs": len(programs),
        "bound": sum(bool(v) for sites in indirect.values() for v in sites.values()),
        "unbound": sum(not v for sites in indirect.values() for v in sites.values()),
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
    return {"stats": stats, "errors": errors, "modules": modules, "imports": graph, "entry_points": entries,
            "injected_runtime": RUNTIME, "workers": workers, "guest_programs": guests,
            "call_edges": programs, "indirect_calls": indirect, "guest_clients": clients, "shared_paths": checks,
            "observation_access": observation_access(programs)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true", help="include import paths, targets and direct and indirect call paths")
    args = parser.parse_args()
    # The per-entry worklists are short lived and acyclic. Avoid repeated
    # collections of the shared source graph while building the report.
    gc.disable()
    try:
        report = audit(sources())
    finally:
        gc.enable()
    if args.json:
        print(json.dumps(report, indent=2, sort_keys=True))
    else:
        for message in report["errors"]:
            print("FAIL", message, file=sys.stderr)
        print(("FAIL" if report["errors"] else "ok"), "  Pi integration",
              "{core} core modules, {chat} in chat, {worker_only} worker-only, "
              "{host_mains} host mains ({workers} jobs plus chat), {guest_programs} Softwell programs, "
              "{guest_clients} private guest callers, {shared_paths} shared call paths, "
              "{programs} programs, {bound} callback bindings, {unbound} optional slots".format(**report["stats"]))
    return int(bool(report["errors"]))


if __name__ == "__main__":
    sys.exit(main())
