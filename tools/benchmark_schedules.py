"""Measure transfer to job ordering on fresh, isolated profiles.

python3 tools/benchmark_schedules.py out/chat --rounds 4
"""
import argparse
from collections import Counter
from itertools import permutations, product
from pathlib import Path
import random
import re
import secrets
import tempfile

from benchmark_costs import invoke


def install(folder, rng, name, depth, novel=False):
    jobs = ("cut", "dry", "pack") if depth > 1 else ("start", "idle", "stop")
    times = dict(zip(jobs, rng.sample(range(3, 32), 3)))
    switch = rng.randint(4, 19)
    delay = rng.randint(2, 6)
    extra = rng.randint(2, 8)

    lag = 3 if novel else 2
    match_lag = 1 if novel else 2

    def duration(order):
        total = sum(times[j] for j in order)
        total += switch * sum(a != b for a, b in zip(order, order[1:]))
        if depth >= 2:
            total += delay * sum(times[j] for j in order[:-lag])
        if depth >= 3:
            total += extra * sum(a == b for a, b in zip(order, order[match_lag:]))
        return total

    if depth == 1:
        (folder / f"{name}.bench").write_text("reset a\na 0 start a idle a stop a\n")
        table = folder / f"{name}.meter"
        rows = ["joules"]
    else:
        table = folder / f"{name}.jobs"
        rows = ["minutes " + " ".join(jobs)]
    paths = [p for k in range(1, 4) for p in product(jobs, repeat=k)]
    paths += rng.sample(list(product(jobs, repeat=4)), 16)
    for path in paths:
        rows.append(f"{duration(path)} " + " ".join(path))
    table.write_text("\n".join(rows) + "\n")
    return jobs, duration


def run(exe, rng, root, novel=False):
    tables = root / "examples/native/benches"
    tables.mkdir(parents=True)
    names = ["motor", "bindery", "workshop"]
    tasks = [install(tables, rng, name, d, novel) for d, name in enumerate(names, 1)]
    profiles = []
    for depth in range(3):
        profile = root / ".pi-profile"
        profile.mkdir()
        (profile / "active").write_text("1\n")
        for name in names[:depth]:
            invoke(root, exe, turns=["Study costs for " + name])
        for name in reversed(names[depth:]):
            # Each target sees only the previously trained sources.
            invoke(root, exe, turns=["Study costs for " + name])
            if name != "motor":
                profiles.append((depth, name))
            (profile / f"cost_{name}.state").rename(root / f"{depth}-{name}.state")
        profile.rename(root / f"profile-{depth}")

    # Draw hidden queries only after freezing every target journal.
    trials = {}
    for name, (jobs, duration) in zip(names[1:], tasks[1:]):
        paths = rng.sample(list(product(jobs, repeat=5)), 10)
        trials[name] = [(p, duration(p), min(map(duration, permutations(p)))) for p in paths]
    counts = {}
    for depth, name in profiles:
        key = f"{depth} prior / {name}"
        score = counts[key] = Counter()
        profile = root / ".pi-profile"
        profile.mkdir()
        (profile / "active").write_text("1\n")
        state = profile / f"cost_{name}.state"
        (root / f"{depth}-{name}.state").rename(state)
        before = state.read_bytes()
        questions = [f"{cmd} {name} | " + " ".join(path)
                     for path, _, _ in trials[name]
                     for cmd in ("Imagine: Predict cost for", "Schedule jobs")]
        output, _ = invoke(root, exe, turns=questions)
        replies = output.splitlines()
        if before != state.read_bytes() or len(replies) != 21:
            raise AssertionError(output)
        for i, (path, expected, optimum) in enumerate(trials[name]):
            pred, plan = replies[2*i:2*i+2]
            if "need a verified meter" in pred and plan.startswith("Study costs for"):
                score["declined"] += 1
                continue
            if pred == f"Estimated cost {expected} minutes.":
                score["correct"] += 1
            else:
                score["wrong"] += 1
            match = re.fullmatch(r"Schedule (.+)\. Estimated (\d+) minutes across (\d+) orders\.", plan)
            duration = tasks[names.index(name)][1]
            if (match and sorted(match[1].split()) == sorted(path)
                    and duration(match[1].split()) == int(match[2]) == optimum
                    and int(match[3]) == len(set(permutations(path)))):
                score["optimal"] += 1
            else:
                score["bad_schedule"] += 1
        profile.rename(root / f"tested-{depth}-{name}")
    return counts


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("exe", type=Path)
    parser.add_argument("--rounds", type=int, default=4)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--novel", action="store_true", help="change both history distances")
    args = parser.parse_args()
    if args.rounds < 1:
        parser.error("rounds must be positive")
    seed = args.seed if args.seed is not None else secrets.randbits(32)
    print("seed", seed, flush=True)
    rng = random.Random(seed)
    scores = {}
    for _ in range(args.rounds):
        with tempfile.TemporaryDirectory() as temp:
            for key, value in run(args.exe.resolve(), rng, Path(temp), args.novel).items():
                scores.setdefault(key, Counter()).update(value)
    for key, value in scores.items():
        print(key, dict(value))
