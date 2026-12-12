"""Compare frozen native transition planners on the same generated meters.

python3 tools/benchmark_generations.py out/chat out/procedurecheck --ms 50 100 1000
Add --third to teach one alternating probe and test unfamiliar multi-switch
probes against both generation two and a copy given the same extra lesson.
"""
import argparse
from collections import Counter, defaultdict
import hashlib
from itertools import product
import json
from pathlib import Path
import random
import shutil
import statistics
import tempfile

from benchmark_costs import invoke
from benchmark_grammar import install

ROOT = Path(__file__).resolve().parents[1]
BENCHES = Path("examples/native/benches")
CLOSED = ["a" + "b"*k + "a" for k in (1, 3, 5, 7)]


def snapshot(root):
    profile = root / ".pi-profile"
    return {p.relative_to(profile): p.read_bytes() for p in profile.rglob("*") if p.is_file()}


def evolve(parent, chat, number):
    root = parent.parent / f"gen{number}"
    shutil.copytree(parent, root)
    output, ms = invoke(root, chat, turns=["Evolve transition search"])
    if f"Promoted transition search generation {number}." not in output:
        raise AssertionError(output)
    state = Path(".pi-profile/transition_programs.state")
    saved = (root / state).read_bytes()
    if not saved or ((parent / state).exists() and (parent / state).read_bytes() == saved):
        raise AssertionError("promotion left the saved planner unchanged")
    print(root.name, "training ms", round(ms, 2), flush=True)
    return root


def train(tmp, args):
    initial = tmp / "initial"
    shutil.copytree(ROOT / BENCHES, initial / BENCHES)
    (initial / ".pi-profile").mkdir()
    (initial / ".pi-profile/active").write_text("1\n")
    turns = (ROOT / "examples/tune-transitions.in").read_text().splitlines()
    output, ms = invoke(initial, args.chat, turns=turns[:turns.index("Tune transition search")+1])
    if output.count("Verified the transition program") != 7:
        raise AssertionError(output)
    print("initial training ms", round(ms, 2), "tuned", "Tuned transition search." in output, flush=True)
    first = evolve(initial, args.chat, 1)
    second = evolve(first, args.chat, 2)
    return {initial: 0, first: 1, second: 2}


def extend(second, args):
    # Isolate the effect of promotion from learning another teacher. The
    # lesson uses its own random stream, unrelated to the evaluation meters.
    studied = second.parent / "gen2_studied"
    shutil.copytree(second, studied)
    install(studied / BENCHES, random.Random(f"lesson:{args.seed}"),
            "pinwheel", ("forge", "hone"), "abab")
    output, ms = invoke(studied, args.chat, turns=["Study transitions for pinwheel"])
    if "Verified the transition program" not in output:
        raise AssertionError(output)
    print("extra lesson ms", round(ms, 2), flush=True)
    third = evolve(studied, args.chat, 3)
    return {second: 2, studied: 2, third: 3}


def trials(folder, args, multi):
    # Reproduce benchmark_strategy --sweep --ms 50 100, including both
    # three-way shuffles even when replaying only a single, longer budget.
    rng = random.Random(f"multi:{args.seed}" if multi else args.seed)
    if multi:
        masks = []
        for n in range(5, 10):
            pool = ["a" + "".join(middle) + "b" for middle in product("ab", repeat=n-2)]
            # Exclude one-switch and purely alternating probes from the sweep.
            masks.extend(rng.sample([m for m in pool if "ba" in m and ("aa" in m or "bb" in m)], 4))
    else:
        masks = ["a"*k + "b"*(n-k) for n in range(2, 10) for k in range(1, n)]
        masks += ["ab"*k for k in (2, 3, 4)]
    masks = (masks + CLOSED) * args.rounds
    rng.shuffle(masks)
    for mask in masks:
        labels = ("turn", "coat")
        if multi:
            labels = tuple("job" + c for c in rng.sample("abcdefghijklmnopqrstuvwxyz", 2))
        paths, total, truth = install(folder, rng, "target", labels, mask)
        orders = [list(range(3)), list(range(3))]
        for order in orders:
            rng.shuffle(order)
        readings = {" ".join(p): total(p) for p in paths}
        yield mask, (folder / "target.jobs").read_bytes(), readings, truth, orders


def replay(root, check, generation, budget, closed, readings, truth):
    raw, elapsed = invoke(root, check, "strategy", "target", "adaptive", str(budget))
    result = json.loads(raw)
    record, samples = result["record"], result["samples"]
    timing = record["timing"]
    expired = timing["expired"]
    if (not 0 <= record["tried"] <= 8192 or not 2 <= len(samples) <= 12
            or timing["us"] < 0 or expired != (timing["us"] >= budget)):
        raise AssertionError("budget mismatch")
    if closed != (timing["route"] == "closed"):
        raise AssertionError("incorrect closed-walk classification")
    keys = [key for key, _, _ in samples]
    if (len(set(keys)) != len(keys) or set(keys) != set(record["observed"])
            or any(readings[key] != actual or record["observed"][key] != actual
                   for key, _, actual in samples)):
        raise AssertionError("invalid meter readings")
    tree = record["tree"]
    if (expired or closed) and (tree is not None or len(samples) != 2):
        raise AssertionError("used a late or unidentifiable proposal")
    outcome = "expired" if expired else "declined"
    origin = record.get("generation") or 0
    if type(origin) is not int or not 0 <= origin <= generation:
        raise AssertionError("unexpected proposal generation")
    if tree is not None:
        if (tree[0] != "transition" or len(keys) < 7 or record["checks"] != keys[-2:]
                or any(pred != [actual] for _, pred, actual in samples[-2:])):
            raise AssertionError("missing fresh checks")
        outcome = "correct" if tree[2] == truth else "wrong"
    return outcome, origin, timing["us"]/1000, elapsed


def evaluate(tmp, args, profiles, multi=False):
    roots = list(profiles)
    frozen = {root: snapshot(root) for root in roots}
    scores = defaultdict(lambda: Counter(correct=0, declined=0, expired=0, wrong=0))
    plans, process = defaultdict(list), defaultdict(list)
    digest = hashlib.sha256()
    for mask, device, readings, truth, orders in trials(tmp, args, multi):
        digest.update(device)
        closed = mask[0] == mask[-1]
        for root in roots:
            (root / BENCHES / "target.jobs").write_bytes(device)
        for i, ms in enumerate(args.ms):
            solved = {}
            for index in orders[i % 2]:
                root = roots[index]
                key = ms, root
                outcome, origin, plan, elapsed = replay(
                    root, args.check, profiles[root], ms*1000, closed, readings, truth)
                if snapshot(root) != frozen[root]:
                    raise AssertionError(f"{root.name} changed training records")
                solved[root] = outcome == "correct"
                score = scores[key]
                score[outcome] += 1
                score["closed" if closed else "open"] += 1
                if solved[root]:
                    score[f"from_gen{origin}" if origin else "fallback_correct"] += 1
                    score["multi_switch_correct" if "ba" in mask else "one_switch_correct"] += 1
                plans[key].append(plan)
                process[key].append(elapsed)
            for index, root in enumerate(roots):
                for prior in roots[:index]:
                    scores[ms, root]["gained_vs_" + prior.name] += solved[root] and not solved[prior]
                    scores[ms, root]["lost_vs_" + prior.name] += solved[prior] and not solved[root]
    print("multi" if multi else "sweep", "devices sha256", digest.hexdigest())
    for ms in args.ms:
        for root in roots:
            key = ms, root
            print(ms, root.name, json.dumps(dict(scores[key],
                  plan_mean_ms=round(statistics.mean(plans[key]), 2),
                  plan_median_ms=round(statistics.median(plans[key]), 2),
                  process_mean_ms=round(statistics.mean(process[key]), 2)), sort_keys=True), flush=True)
    if any(score["wrong"] for score in scores.values()):
        raise AssertionError("wrong price table")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("chat", type=Path)
    parser.add_argument("check", type=Path)
    parser.add_argument("--rounds", type=int, default=2)
    parser.add_argument("--seed", type=int, default=1836914662)
    parser.add_argument("--ms", type=int, nargs="+", default=[50, 100])
    parser.add_argument("--third", action="store_true", help="also test a third generation on new masks")
    args = parser.parse_args()
    if args.rounds < 1 or len(set(args.ms)) != len(args.ms) or any(not 1 <= ms <= 1000 for ms in args.ms):
        parser.error("positive rounds and distinct budgets from 1 to 1000 ms required")
    args.chat, args.check = args.chat.resolve(), args.check.resolve()
    print("seed", args.seed, "rounds", args.rounds, flush=True)
    with tempfile.TemporaryDirectory() as folder:
        tmp = Path(folder)
        profiles = train(tmp, args)
        # Finish all training before creating any evaluation target.
        if args.third:
            extended = extend(tmp / "gen2", args)
        evaluate(tmp, args, profiles)
        if args.third:
            evaluate(tmp, args, extended, multi=True)


if __name__ == "__main__":
    main()
