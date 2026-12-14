"""Audit native Pi imports and private Softwell entry points without a build.

Check imports and possible direct and indirect calls. Runtime tests exercise decisions.
The compiler injects rt.pi only into host executables. Softwell programs have their own target
marker. Include the staged Mind reuse driver with the same shim as its test.
"""
import argparse
from collections import deque
import gc
import json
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


def sources():
    files = [path for folder in ("src", "examples", "research", "softwell", "tools")
             for path in (ROOT / folder).rglob("*.pi")]
    files.extend(ROOT.glob("*.pi"))
    return {p.relative_to(ROOT).as_posix(): p.read_text(encoding="utf-8") for p in sorted(files)}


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
        if not path.startswith("src/pi/"):
            continue
        if path != "src/pi/swisa.pi" and re.search(r"\b(?:rt_sw_exec2?|sw_run)\b", text):
            errors.append(f"{path}: shared executor bypasses {GUEST}")
        if path != GUEST and re.search(r"\brt_sw_load\b", text):
            errors.append(f"{path}: use a checked register interface in {GUEST}")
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
    for path, calls in clients.items():
        if "rt_sw_isolated" in calls and path != "src/pi/swprobe.pi":
            errors.append(f"{path}: only the probe planner has a private data window")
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


def executable_paths(files, graph, native, guests, errors):
    modules = {p: Reader(files[p]).skills for p in graph}
    builtins = files.get(COMPILER, "").partition("skill builtins()")[2].partition("skill ")[0]
    primitives = set(re.findall(r'"(\w+)":\s*\[', builtins))
    programs = {}
    indirect = {}
    registered = set(native) | set(guests) | {COMPILER}
    extra = [p for p in graph if p not in registered and "main" in modules[p]]
    for path in (REUSE, FORCED):
        if path not in extra:
            errors.append(f"{path}: missing research main")
    for path in [*native, *guests, COMPILER, *extra]:
        name = Path(path).stem
        if name in programs:
            errors.append(f"{path}: duplicate program name {name}")
            continue
        host = path not in guests and not path.startswith("softwell/pi/")
        skills = {fn: skill for dep in paths(graph, path, host)
                  for fn, skill in modules.get(dep, {}).items()}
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


def enforce_boundaries(name, calls, errors):
    """Guard every entry, even if the same program has another valid route."""
    # Trace resolves closures and recorded function values into call edges.
    # A new direct or indirect caller of an internal operation needs review.
    owners = {
        "discovery_resolve": {"cog_library", "memory_operations"},
        "world_trace_with": {"world_trace", "world_sources"},
        "prediction_remember": {"prediction_accept"},
        "memory_program": {"memory_restore_lessons", "discovery_ingest"},
        "cache_verified": {"attempt_cached"},
        "attempt_cached": {"live_day", "live_night"},
    }
    for caller, targets in calls.items():
        for target in targets:
            if target in owners and caller not in owners[target]:
                errors.append(f"{name}: {caller} bypasses the shared entry to {target}")
    # A preview or report must not acquire a writer through a helper.
    writers = {"cog_save", "prediction_accept", "body_commit", "body_save",
               "pair_probe", "memory_save", "checkpoint_write", "rt_append_file"}
    for reader in ("prediction_query", "situated_answer", "world_imagine", "task_preview"):
        if reader not in calls:
            continue
        reached = paths(calls, reader, host=False)
        for target in sorted(writers.intersection(reached)):
            errors.append(f"{name}: read-only path reaches a writer: {' -> '.join(reached[target])}")


def shared_paths(programs, indirect, errors):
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
        "memory_restore_lessons": ["memory_program", "memory_operations", "memory_same_program", "memory_task_rows", "verify"],
        "discovery_ingest": ["memory_program", "memory_operations", "transfer_programs", "memory_same_program"],
        "memory_program": ["world_program"],
        "world_program": ["discovery_supported", "cog_fit", "verify", "demo_guard"],
        "discovery_resolve": ["demo_guard", "rates_compare"],
        "demo_guard": ["demo_inferred"],
        "discovery_supported": ["dim_unique", "dim_project"],
        "dim_unique": ["dim_transfer"],
        "memory_operations": ["discovery_resolve", "world_reusable"],
        "world_reusable": ["world_alternatives"],
        "transfer_programs": ["transfer_bind"],
        "pair_replay": ["instrument_matches"],
        "instrument_matches": ["instrument_call"],
        "memory_task_rows": ["examples_of", "held_inputs", "extra_inputs", "memory_executable", "check_candidate", "verify"],
    }
    questions = {
        "prediction_query": ["cog_library", "world_decision", "prediction_record"],
        "prediction_record": ["observation_support"],
        "prediction_current": ["transfer_fit", "prediction_word_record", "cog_library"],
        "transfer_fit": ["demo_worked", "transfer_bind"],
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
        "walking_model": ["cog_library", "world_program", "terrain_model"],
        "flat_energy": ["world_value", "walk_energy_pair"],
        "prediction_frame": ["walk_energy_pair"],
        "world_value": ["world_decision"],
        "world_decision": ["world_trace"],
        "world_trace": ["swc_value", "world_saved_models"],
        "world_trace_with": ["demo_agrees"],
    }
    dialogue = {
        "demo_probe_open": ["demo_current", "demo_probe_question"],
        "chat_session_turn": ["chat_nested_question", "prediction_archive", "situated_answer", "task_budget_visit", "task_turn", "transfer_fit",
                              "chat_open_probe", "world_trial", "walk_study_agree"],
        "prediction_archive": ["checkpoint_write"],
        "chat_mind_turn": ["chat_poll_wait", "chat_run", "chat_spawn"],
        "chat_program_turn": ["population_indices"],
        "population_indices": ["population_genomes"],
        "chat_ask": ["profile_question"],
        "chat_demonstration": ["demo_probe_open", "cog_chat_answer", "cog_compare_arithmetic", "prediction_word_record", "prediction_accept",
                               "cog_pending_stale"],
        "cog_chat_answer": ["cog_answer_checked"],
        "demo_after_read": ["demo_reply"],
        "cog_compare_arithmetic": ["cog_answer_checked"],
        "chat_qty_binding": ["world_reusable"],
        "cog_turn": ["cog_pending_stale", "world_reusable"],
        "qty_investigate": ["cog_pending_stale", "cog_answer_budget"],
        "cog_pending_stale": ["demo_disputed", "demo_inferred", "world_trial"],
        "cog_library": ["discovery_resolve", "world_program"],
        "cog_answer_budget": ["cog_answer_checked"],
        "cog_answer_checked": ["world_decision", "swc_execute", "demo_disputed", "demo_after_read"],
        "world_compare": ["demo_disputed"],
        "world_imagine": ["world_decision", "transfer_fit", "world_word_trace", "walk_energy_pair"],
        "walk_energy_query": ["walk_energy_pair"],
        "world_word_trace": ["transfer_value"],
        "qty_compute": ["world_value"],
        "qty_stock_answer": ["cog_prediction_reply"],
        "cog_prediction_reply": ["prediction_remember", "prediction_record", "cog_save_comparisons"],
        "cog_prepare": ["dim_unique", "dim_sources"],
        "dim_search": ["dim_transfer"],
        "dim_transfer": ["dim_tier", "dim_sources"],
        "curiosity_run": ["curiosity_followup", "curiosity_experiment"],
        "curiosity_followup": ["prediction_record", "world_decision"],
        "curiosity_experiment": ["curiosity_forecast", "pair_read", "cog_save_comparisons", "demo_inferred"],
        "task_turn": ["task_preview", "task_execute", "task_walk_plan"],
        "task_walk_plan": ["task_phrase", "task_walk_search"],
        "task_walk_search": ["station_policy", "walking_estimate", "walking_model"],
        "route_turn": ["task_phrase"],
        "task_compile": ["task_phrase", "transfer_fit"],
        "walking_estimate": ["flat_energy", "terrain_predict"],
        "future_action": ["world_ready", "swc_run", "demo_agrees"],
        "task_execute": ["task_route_count", "task_walk", "walk_energy_reading", "body_commit"],
        "task_search_stops": ["task_crossings"],
        "task_walk_stops": ["task_crossings"],
        "task_route_stops": ["task_deferred_rates"],
        "task_crossings": ["terrain_forecast"],
        "task_preview": ["task_deferred_rates", "task_route_count", "task_search_stops", "task_walk_stops", "task_route_stops"],
        "world_trial": ["world_forecasts"],
        "world_forecasts": ["world_ready", "swc_readings"],
        "task_budget_visit": ["flat_energy", "walking_model"],
        "task_route_count": ["world_value", "transfer_value"],
    }
    practice = {
        "mind_profile_settings": ["mind_settings_text"],
        "live_state": ["practice_curriculum"],
        "mind_checkpoint_restore": ["memory_restore_lessons", "memory_profile_wake", "memory_uses_chat", "word_wake",
                                    "mind_checkpoint_curriculum", "mind_checkpoint_stale"],
        "mind_checkpoint_value": ["mind_checkpoint_curriculum"],
        "word_wake": ["word_merge"],
        "memory_profile_wake": ["discovery_ingest"],
        "live_night": ["memory_uses_chat", "discovery_ingest"],
        "memory_apply": ["memory_uses_chat", "memory_restore_lessons"],
        "memory_trace_start": ["sw_clock_current"],
        "live_day": ["sw_mind_schedule", "practice_queue", "practice_queue_names"],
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
            needs["score_unit"] = ["judge_with_genome", "crep_replay_search", "attempt_task_g"]
            needs["crep_replay_search"] = ["crep_verify"]
            needs["crep_verify"] = ["word_decode_program", "memory_shape", "memory_executable", "check_candidate"]
            if name == "mind":
                needs["shard_main"] = ["read_mind_state", "score_unit"]
                needs["read_mind_state"] = ["word_decode_local", "memory_shape", "mind_settings_text"]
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
        "judge_practice": ["practice_curriculum", "memory_shape", "memory_task_rows"],
        "memory_task_rows": common["memory_task_rows"],
    }
    for name in ("improve", "population", "hyperspeed"):
        entry = "judge_evidence" if name == "improve" else "evaluate"
        contracts[name] = {"main": [entry], entry: ["judge_run"],
                           "judge_run": ["judge_practice", "live", "judge_with_genome", "attempt_task_g"], **selection}
    contracts["improve"]["main"].extend(["mind_settings_text", "mind_profile_base"])
    for name in ("population", "hyperspeed"):
        contracts[name]["population_run"] = ["population_genomes"]
    contracts["frontier"] = {"main": ["run_arm", "mind_profile_settings", "frontier_suite_error"],
                             "single_arm": ["frontier_suite_error"],
                             "run_arm": ["live", "judge_practice"], **selection}
    for name in ("replay", "swmind4"):
        dream = "replay_dream" if name == "replay" else "m4_dream_mode"
        contracts[name] = {
            "main": ["replay_life", "replay_evaluate", dream],
            dream: ["replay_choose", "replay_trial_policy", "replay_ordered", "replay_life", "replay_evaluate"],
            "replay_trial_policy": ["mind_settings_text"],
            "replay_life": ["replay_needs_chat", "replay_complete", "live_day", "live_night", "live_finish"],
            "replay_cache_populate": ["replay_needs_chat", "replay_complete"],
            "replay_complete": ["replay_genome", "replay_curriculum", "replay_episodes", "practice_queue", "practice_queue_names"],
            "replay_genome": ["replay_lessons", "load_lessons", "memory_trace_lessons"],
            "replay_curriculum": ["practice_curriculum"],
            "live_day": ["attempt_cached"],
            "live_night": ["attempt_cached"],
            "attempt_cached": ["cache_verified", "attempt_task_g"],
            "cache_verified": ["memory_shape", "memory_task_rows"],
            "replay_evaluate": ["judge_practice", "judge_with_genome"],
            **selection,
        }
    contracts["generations"] = {"main": ["live", "attempt_task_g", "load_lessons"]}
    contracts["mind-reuse"] = {"main": ["solve_recall", "memory_check_library", "sev", "examples_of",
                                        "word_decode_local", "memory_executable", "recall_examples", "recall_verified"]}
    contracts["force-hidden"] = {"main": ["forced"]}
    contracts["agent"] = {"converse_with": ["handle"], "handle": ["answer", "add_fact"]}
    for name in ("heed", "heedsvc"):
        contracts[name] = {"main": ["attempt_task_g", "examples_of"]}
    for name in ("learn", "listlearn", "induce"):
        contracts[name] = {"main": ["verify"]}

    # A direct call elsewhere cannot discharge the callback obligation.
    def require(name, site, *providers):
        choices = indirect.get(name, {}).get(site, [])
        got = {v.partition("@")[0] for v in choices}
        for provider in providers:
            if provider not in got:
                errors.append(f"{name}: {site} does not invoke a callback from {provider}")

    require("mind", "mind_report.evaluate_life", "eval_scores")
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
        "attempt_cached": ["cache_verified", "attempt_task_g"],
        "cache_verified": ["memory_shape", "memory_task_rows"],
        "replay_life": ["replay_complete", "live_day", "live_night", "live_finish"],
        "replay_evaluate": ["judge_practice", "judge_with_genome"],
    }
    result = {}
    for name, calls in programs.items():
        enforce_boundaries(name, calls, errors)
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
    programs, indirect = executable_paths(files, graph, native, guests, errors)
    checks = shared_paths(programs, indirect, errors)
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
    return {"stats": stats, "errors": errors, "modules": modules, "imports": graph,
            "injected_runtime": RUNTIME, "workers": workers, "guest_programs": guests,
            "call_edges": programs, "indirect_calls": indirect, "guest_clients": clients, "shared_paths": checks}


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
