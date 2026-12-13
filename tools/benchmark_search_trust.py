"""Compare native clue decisions with two fixed searches on held-out layouts.

Run python3 tools/benchmark_search_trust.py out/trustcheck. Each stream sees
each visible (start, remembered station, clue) triple once. Only evidence from
completed trials carries over. The score includes checking the remembered
station first, then any further visits, excluding setup, lifting and recovery.
Use --seeds 16 to sum 16 consecutive seeds with a fresh learner each time.
"""
import argparse
from collections import Counter
from itertools import permutations, product
import json
from pathlib import Path
import random
import subprocess
import tempfile


STATIONS = range(1, 13)
MARK = dict(zip(STATIONS, (8, 3, 11, 6, 1, 9, 4, 12, 5, 2, 10, 7)))
POLICIES = ("clue", "nearest", "adaptive")


def layouts(seed):
    # As in Body swap, the body's x coordinate is one less than its station.
    # Use the same visible geometry whether two or three crates move.
    rng = random.Random(seed)
    cases = []
    for away in STATIONS:
        hidden = [s for s in STATIONS if abs(s - (away - 1)) > 4]
        if len(hidden) >= 3:
            for home, hint in permutations(hidden, 2):
                third = rng.choice([s for s in hidden if s not in (home, hint)])
                cases.append((away, home, hint, third))
    rng.shuffle(cases)
    return cases


def native(check, folder, queries):
    # Batch just the current round across streams. No future contacts,
    # hidden destinations or regime identifiers enter a plan request.
    data = "".join(json.dumps(row, separators=(",", ":")) + "\n" for row in queries)
    output = subprocess.check_output([check], input=data, encoding="utf-8", cwd=folder, timeout=30)
    replies = [json.loads(row) for row in output.splitlines()]
    if len(replies) != len(queries) or any(row is None for row in replies):
        raise ValueError("incomplete or invalid native trust response")
    return replies


def route(away, home, first, budget):
    path = [away, home]
    if first is not None:
        path.append(first)
    while len(path) <= budget and len(path) < len(STATIONS):
        choices = set(STATIONS).difference(path)
        path.append(min(choices, key=lambda s: (abs(s - path[-1]), s)))
    return path[2:]


def search(case, cycle, budget, plan, scores):
    away, home, hint, third = case
    clue = route(away, home, hint, budget)
    near = route(away, home, None, budget)
    if plan["clue_path"] != clue or plan["near_path"] != near or plan["clue"] not in (0, 1):
        raise ValueError(f"unexpected native paths for {case}, budget {budget}")
    selected = clue if plan["clue"] else near

    # Simulate both exchanges after planning. In each case the contact
    # at home reveals the mark previously seen at the clue station.
    bays = MARK.copy()
    bays[home], bays[hint] = bays[hint], bays[home]
    if cycle:
        bays[hint], bays[third] = bays[third], bays[hint]
    wanted = MARK[home]
    feedback = None
    for policy, path in zip(POLICIES, (clue, near, selected)):
        prev = away
        strides = 0
        for visits, at in enumerate([home, *path], 1):
            strides += abs(at - prev)
            prev = at
            observed = bays[at]
            if policy == "adaptive" and feedback is None and (at == hint or observed == wanted):
                feedback = [wanted, hint, at, observed]
            if observed == wanted:
                break
        scores[policy].update(misses=int(observed != wanted), visits=visits,
                              strides=strides, cost=7 * visits + strides)
    scores["adaptive"].update(clue_first=plan["clue"], unresolved=int(feedback is None))
    return feedback


def evaluate(check, seed):
    cases = layouts(seed)
    mix = [i % 2 for i in range(len(cases))]
    random.Random(seed + 1).shuffle(mix)
    streams = {
        "swaps": [0] * len(cases),
        "cycles": [1] * len(cases),
        "blocks": [(i // 24) % 2 for i in range(len(cases))],
        "mixed": mix,
    }
    runs = list(product((12, 3), streams))
    samples = {key: [] for key in runs}
    results = {key: {policy: Counter() for policy in POLICIES} for key in runs}
    with tempfile.TemporaryDirectory() as folder:
        for index, case in enumerate(cases):
            away, home, hint, _ = case
            queries = [["plan", samples[key], home, hint, [away, home], key[0] - 1] for key in runs]
            plans = native(check, folder, queries)
            updates = {}
            for key, plan in zip(runs, plans):
                budget, setting = key
                feedback = search(case, streams[setting][index], budget, plan, results[key])
                # No record if the budget ran out before either a positive
                # identification or contact at the proposed location.
                if feedback is not None:
                    updates[key] = feedback
            queries = [["observe", samples[key], *record] for key, record in updates.items()]
            for key, history in zip(updates, native(check, folder, queries)):
                if history != (samples[key] + [updates[key]])[-8:]:
                    raise ValueError("inconsistent native observation history")
                samples[key] = history
    return [{"seed": seed, "budget": budget, "setting": setting, "searches": len(cases),
             "cycles": sum(streams[setting]), **results[budget, setting]} for budget, setting in runs]


def sweep(check, seed, seeds):
    totals = {}
    for trial in range(seed, seed + seeds):
        for row in evaluate(check, trial):
            key = row["budget"], row["setting"]
            if key not in totals:
                totals[key] = dict(row, seed=seed, seeds=seeds)
            else:
                for field in ("searches", "cycles"):
                    totals[key][field] += row[field]
                for policy in POLICIES:
                    totals[key][policy].update(row[policy])
    return totals.values()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("check", type=Path)
    parser.add_argument("--seed", type=int, default=20261212)
    parser.add_argument("--seeds", type=int, default=1)
    args = parser.parse_args()
    if args.seeds < 1:
        parser.error("--seeds must be positive")
    for row in sweep(args.check.resolve(), args.seed, args.seeds):
        print(json.dumps(row))
