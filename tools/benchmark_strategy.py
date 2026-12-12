"""Replay native transition planning with matched elapsed-time limits.

python3 tools/benchmark_strategy.py out/chat out/procedurecheck --rounds 4
"""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import random
import secrets
import shutil
import statistics
import tempfile

from benchmark_costs import invoke
from benchmark_grammar import install

ROOT = Path(__file__).resolve().parents[1]
# Mixed-run and alternating settings, two unseen growth lengths, an exact
# reuse, a longer unfamiliar shape and an underdetermined closed walk.
MASKS = ("aabb", "aaab", "abab", "abbbbb", "abbbbbbbb", "abb", "aabbb", "abbbba")
MODES = ("transfer", "early", "adaptive")


def replay(root, exe, mode, budget, truth):
    raw, elapsed = invoke(root, exe, "strategy", "target", mode, str(budget))
    result = json.loads(raw)
    record = result["record"]
    timing = record["timing"]
    samples = result["samples"]
    if timing["expired"] != (timing["us"] >= budget) or record["tried"] > 8192 or len(samples) > 12:
        raise AssertionError("budget mismatch")
    if timing["expired"] and (record["tree"] or len(samples) > 2):
        raise AssertionError("used a late proposal")
    if mode != "adaptive" and (timing["route"] not in (mode, "closed") or timing["tuned"]):
        raise AssertionError("wrong comparison route")
    outcome = "expired" if timing["expired"] else "declined"
    if record["tree"] is not None:
        if (record["checks"] != [key for key, _, _ in samples[-2:]]
                or any(pred != [actual] for _, pred, actual in samples[-2:])):
            raise AssertionError("missing fresh checks")
        outcome = "correct" if record["tree"][2] == truth else "wrong"
    return outcome, timing, elapsed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("chat", type=Path)
    parser.add_argument("check", type=Path)
    parser.add_argument("--rounds", type=int, default=4)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--sweep", action="store_true",
                        help="all one-switch probes of lengths 2 to 9, alternating probes and closed controls")
    parser.add_argument("--ms", type=int, nargs="+", default=[50, 100])
    args = parser.parse_args()
    if args.rounds < 1 or any(ms < 1 or ms > 1000 for ms in args.ms):
        parser.error("positive rounds and 1 to 1000 ms budgets required")
    seed = args.seed if args.seed is not None else secrets.randbits(32)
    rng = random.Random(seed)
    print("seed", seed, "rounds", args.rounds, flush=True)
    totals = defaultdict(Counter)
    costs = defaultdict(list)
    process = defaultdict(list)
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        folder = root / "examples/native/benches"
        shutil.copytree(ROOT / "examples/native/benches", folder)
        profile = root / ".pi-profile"
        profile.mkdir()
        (profile / "active").write_text("1\n")
        turns = (ROOT / "examples/tune-transitions.in").read_text().splitlines()
        output, training = invoke(root, args.chat.resolve(), turns=turns[:turns.index("Tune transition search")+1])
        print("training ms", round(training, 2), *output.splitlines()[-3:-1], flush=True)
        if output.count("Verified the transition program") != 7:
            raise AssertionError("incomplete lesson set")
        before = {p.name: p.read_bytes() for p in profile.iterdir()}
        shapes = list(MASKS)
        if args.sweep:
            shapes = ["a"*k + "b"*(n-k) for n in range(2, 10) for k in range(1, n)]
            shapes += ["ab"*k for k in (2, 3, 4)]
            shapes += ["a" + "b"*k + "a" for k in (1, 3, 5, 7)]
        masks = shapes * args.rounds
        rng.shuffle(masks)
        for mask in masks:
            _, _, truth = install(folder, rng, "target", ("turn", "coat"), mask)
            for ms in args.ms:
                results = {}
                order = list(MODES)
                rng.shuffle(order)
                for mode in order:
                    outcome, timing, elapsed = replay(root, args.check.resolve(), mode, ms*1000, truth)
                    key = (ms, mode)
                    totals[key][outcome] += 1
                    results[mode] = outcome
                    if timing["tuned"]:
                        totals[key]["chose_" + timing["route"]] += 1
                    costs[key].append(timing["us"]/1000)
                    process[key].append(elapsed)
                for mode in ("transfer", "early"):
                    if results["adaptive"] == "correct" and results[mode] != "correct":
                        totals[ms, mode]["adaptive_gained"] += 1
                    if results["adaptive"] != "correct" and results[mode] == "correct":
                        totals[ms, mode]["adaptive_lost"] += 1
            if before != {p.name: p.read_bytes() for p in profile.iterdir()}:
                raise AssertionError("changed training records")
    for ms in args.ms:
        for mode in MODES:
            key = ms, mode
            print(ms, mode, json.dumps(dict(totals[key],
                  plan_mean_ms=round(statistics.mean(costs[key]), 2),
                  process_mean_ms=round(statistics.mean(process[key]), 2)), sort_keys=True))
    if any(v["wrong"] for v in totals.values()):
        raise AssertionError("wrong price table")


if __name__ == "__main__":
    main()
