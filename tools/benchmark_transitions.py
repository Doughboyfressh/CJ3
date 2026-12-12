"""Test synthesized measurement procedures using isolated simulated job tables.

python3 tools/benchmark_transitions.py out/chat out/procedurecheck --rounds 8
"""
import argparse
from collections import Counter
from itertools import product
import json
from pathlib import Path
import random
import secrets
import tempfile

from benchmark_costs import invoke


def install(folder, rng, name, mask, labels, tied=False):
    """The only exposed inputs are single jobs, masked probes and return trips."""
    start = dict(zip(labels, rng.sample(range(2, 38), 2)))
    if tied:
        start[labels[1]] = start[labels[0]]
    prices = dict(zip(product(labels, repeat=2), rng.sample(range(1, 85), 4)))

    def total(path):
        return start[path[0]] + sum(prices[pair] for pair in zip(path, path[1:]))

    allowed = {(job,) for job in labels}
    if mask == "dense":
        allowed.update(product(labels, repeat=5))
    else:
        for a, b in product(labels, repeat=2):
            allowed.add(tuple(a if c == "a" else b for c in mask))
    # Six-step closed walks cannot reveal the difference between the
    # two off-diagonal prices. In the negative control all walks close.
    loops = [p for p in product(labels, repeat=6) if p[0] == p[-1] and len(set(p)) == 2]
    allowed.update(rng.sample(loops, 4))
    rows = [f"{total(p)} " + " ".join(p) for p in sorted(allowed)]
    rng.shuffle(rows)
    (folder / (name + ".jobs")).write_text(
        "minutes " + " ".join(labels) + "\n" + "\n".join(rows) + "\n")
    return prices, total, allowed


def replay(root, args, mode, limit):
    raw, _ = invoke(root, args.check, "costs", "target", mode, str(limit))
    run = json.loads(raw)
    record = run["record"]
    samples = run["samples"]
    if record["tried"] > limit or len(samples) > 12:
        raise AssertionError("Exceeded the target budget")
    if record["tree"] is None:
        return None
    if record["checks"] != [p for p, _, _ in samples[-2:]]:
        raise AssertionError("Missing reserved readings")
    if any(pred != [actual] for _, pred, actual in samples[-2:]):
        raise AssertionError("Failed reserved predictions")
    return record["tree"][2]


def trial(root, args, rng, mask):
    folder = root / "examples/native/benches"
    folder.mkdir(parents=True)
    profile = root / ".pi-profile"
    profile.mkdir()
    (profile / "active").write_text("1\n")
    # The two prior tasks have their own vocabulary and independent prices.
    # Train both before the target file exists. Their training costs are
    # excluded from both per-target proposal comparisons.
    install(folder, rng, "first", "abb", ("left", "right"), tied=True)
    install(folder, rng, "second", "abbb", ("wax", "buff"))
    lessons, _ = invoke(root, args.chat, turns=["Study transitions for first",
                                               "Study transitions for second"])
    if lessons.count("Verified the transition program") != 2:
        raise AssertionError(lessons)
    jobs = ("roll", "bond")
    prices, total, exposed = install(folder, rng, "target", mask, jobs)
    before = {p: p.read_bytes() for p in profile.glob("cost_*.state")}
    result = Counter()
    for mode in ("transitions", "transfer"):
        for limit in (128, 8192):
            table = replay(root, args, mode, limit)
            outcome = "declined" if table is None else "correct" if table == {
                " ".join(pair): value for pair, value in prices.items()
            } else "wrong"
            result[f"{mode}_{limit}_{outcome}"] += 1
    if before != {p: p.read_bytes() for p in profile.glob("cost_*.state")}:
        raise AssertionError("Diagnostic runs changed the profile")

    invoke(root, args.chat, turns=["Study transitions for target"])
    journal = profile / "cost_target.state"
    frozen = journal.read_bytes()
    # Test after restart. Paths with two steps include the actual directed
    # pairs, all absent from the learner's table.
    pool = [p for n in range(3, 7) for p in product(jobs, repeat=n) if p not in exposed]
    paths = list(product(jobs, repeat=2)) + rng.sample(pool, 16)
    prompts = ["Imagine: Predict cost for target | " + " ".join(p) for p in paths]
    output, _ = invoke(root, args.chat, turns=prompts)
    answers = output.splitlines()
    if journal.read_bytes() != frozen or len(answers) != len(paths)+1:
        raise AssertionError("Prediction modified the record or returned incomplete output")
    for path, answer in zip(paths, answers):
        if answer == f"Estimated cost {total(path)} minutes.":
            result["correct"] += 1
        elif "need a verified meter program" in answer:
            result["declined"] += 1
        else:
            result["wrong"] += 1
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("chat", type=Path)
    parser.add_argument("check", type=Path)
    parser.add_argument("--rounds", type=int, default=8)
    parser.add_argument("--seed", type=int)
    args = parser.parse_args()
    if args.rounds < 1:
        parser.error("rounds must be positive")
    args.chat, args.check = args.chat.resolve(), args.check.resolve()
    seed = args.seed if args.seed is not None else secrets.randbits(32)
    rng = random.Random(seed)
    print("seed", seed, flush=True)
    for mask in ("abb", "abbb", "abbbb", "aabb", "dense", "aba"):
        score = Counter()
        for _ in range(args.rounds):
            with tempfile.TemporaryDirectory() as tmp:
                score.update(trial(Path(tmp), args, rng, mask))
        print(mask, json.dumps(score, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
