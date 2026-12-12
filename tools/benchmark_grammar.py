"""Compare native searches on identical targets with and without rule induction.

python3 tools/benchmark_grammar.py out/chat out/procedurecheck --rounds 4
"""
import argparse
from collections import Counter
from itertools import product
import json
from pathlib import Path
import random
import secrets
import statistics
import tempfile

from benchmark_costs import invoke

# The first two devices imply a rewrite. The third must reproduce it.
# Vary the location of the growing run and which runs are held constant.
FAMILIES = {
    "tail": (3, lambda n: "a" + "b" * (n - 1)),
    "head": (3, lambda n: "a" * (n - 1) + "b"),
    "fixed_tail": (4, lambda n: "a" * (n - 2) + "bb"),
    "fixed_head": (4, lambda n: "aa" + "b" * (n - 2)),
    "closed": (3, lambda n: "a" + "b" * (n - 1)),
}


def install(folder, rng, name, jobs, mask):
    start = dict(zip(jobs, rng.sample(range(1, 100), 2)))
    prices = dict(zip(product(jobs, repeat=2), rng.sample(range(0, 200), 4)))

    def total(path):
        return start[path[0]] + sum(prices[edge] for edge in zip(path, path[1:]))

    paths = {(x,) for x in jobs}
    for a, b in product(jobs, repeat=2):
        paths.add(tuple(a if c == "a" else b for c in mask))
    # All other observations are closed walks, with no diagonal experiment
    # of the same length available unless the mask supplies it.
    loops = [p for p in product(jobs, repeat=6)
             if len(set(p)) > 1 and p[0] == p[-1] and p not in paths]
    paths.update(rng.sample(loops, 4))
    rows = [f"{total(p)} " + " ".join(p) for p in sorted(paths)]
    rng.shuffle(rows)
    (folder / f"{name}.jobs").write_text(
        "minutes " + " ".join(jobs) + "\n" + "\n".join(rows) + "\n")
    return paths, total, {" ".join(k): v for k, v in prices.items()}


def replay(root, check, mode, cap, truth):
    raw, elapsed = invoke(root, check, "costs", "target", mode, str(cap))
    run = json.loads(raw)
    record = run["record"]
    samples = run["samples"]
    if record["tried"] > cap or len(samples) > 12:
        raise AssertionError("target budget exceeded")
    if record["tree"] is None:
        return "declined", elapsed, False
    if (record["checks"] != [p for p, _, _ in samples[-2:]]
            or any(pred != [actual] for _, pred, actual in samples[-2:])):
        raise AssertionError("missing independent checks")
    return ("correct" if record["tree"][2] == truth else "wrong"), elapsed, bool(record["grammar"])


def trial(root, args, rng, family, depth, index, times):
    folder = root / "examples/native/benches"
    folder.mkdir(parents=True)
    profile = root / ".pi-profile"
    profile.mkdir()
    (profile / "active").write_text("1\n")
    first, pattern = FAMILIES[family]
    names = ["alpha", "beta", "gamma"]
    rng.shuffle(names)
    for i, (name, labels) in enumerate(zip(names, [("wax", "buff"), ("cut", "fold"), ("mix", "dry")])):
        install(folder, rng, name, labels, pattern(first + i))
    lessons = ["Study transitions for " + name for name in names]
    output, _ = invoke(root, args.chat, turns=lessons + ["Transition grammar"])
    # Keep every trial, including source searches that stall or choose
    # a valid third formula different from the extrapolated one.
    if "Reproduced " not in output and "No active transition rewrite" not in output:
        raise AssertionError(output)

    jobs = ("roll", "bond")
    mask = pattern(depth) if family != "closed" else "a" + "b" * (depth-2) + "a"
    exposed, total, truth = install(folder, rng, "target", jobs, mask)
    before = {p: p.read_bytes() for p in profile.glob("cost_*.state")}
    score = Counter()
    if output.count("Verified the transition program") != 3:
        score["incomplete_lessons"] += 1
    if "Reproduced " in output:
        score["active_rule"] += 1
    order = ["fixed", "transfer"]
    if index % 2:
        order.reverse()
    for mode in order:
        outcome, elapsed, derived = replay(root, args.check, mode, args.cap, truth)
        if derived:
            if mode == "fixed" or "Reproduced " not in output:
                raise AssertionError("unexpected rewrite")
            score["used_rule"] += 1
        score[mode + "_" + outcome] += 1
        times[mode].append(elapsed)
    if before != {p: p.read_bytes() for p in profile.glob("cost_*.state")}:
        raise AssertionError("diagnostic run changed the profile")

    # Normal chat always uses the production budget. Freeze its journal and
    # only then generate unseen questions, including all four directed pairs.
    invoke(root, args.chat, turns=["Study transitions for target"])
    journal = profile / "cost_target.state"
    frozen = journal.read_bytes()
    pool = [p for n in range(3, 7) for p in product(jobs, repeat=n) if p not in exposed]
    paths = list(product(jobs, repeat=2)) + rng.sample(pool, 16)
    requests = ["Imagine: Predict cost for target | " + " ".join(p) for p in paths]
    answers, _ = invoke(root, args.chat, turns=requests)
    replies = answers.splitlines()
    if journal.read_bytes() != frozen or len(replies) != len(paths)+1:
        raise AssertionError("incomplete replies or modified record")
    for p, answer in zip(paths, replies):
        if answer == f"Estimated cost {total(p)} minutes.":
            score["chat_correct"] += 1
        elif "need a verified meter program" in answer:
            score["chat_declined"] += 1
        else:
            score["chat_wrong"] += 1
    return score


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("chat", type=Path)
    parser.add_argument("check", type=Path)
    parser.add_argument("--rounds", type=int, default=4)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--cap", type=int, default=8192)
    args = parser.parse_args()
    if args.rounds < 1 or not 1 <= args.cap <= 8192:
        parser.error("positive rounds and a cap from 1 to 8192 required")
    args.chat, args.check = args.chat.resolve(), args.check.resolve()
    seed = args.seed if args.seed is not None else secrets.randbits(32)
    rng = random.Random(seed)
    print("seed", seed, "comparison cap", args.cap, flush=True)
    times = {"fixed": [], "transfer": []}
    results = Counter()
    for family in FAMILIES:
        counts = Counter()
        for i in range(args.rounds):
            for depth in (7, 8, 9):
                with tempfile.TemporaryDirectory() as tmp:
                    counts.update(trial(Path(tmp), args, rng, family, depth,
                                        len(times["fixed"]), times))
        results.update(counts)
        print(family, json.dumps(counts, sort_keys=True), flush=True)
    print("all", json.dumps(results, sort_keys=True))
    print("median process ms", {mode: round(statistics.median(t), 2) for mode, t in times.items()})


if __name__ == "__main__":
    main()
