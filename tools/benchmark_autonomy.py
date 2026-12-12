"""Compare a frozen sum/product parent with a single autonomous rota request.

python3 tools/benchmark_autonomy.py out/chat --rounds 4 --seed 1836914662

Every missing duration has a three-cell path, so the parent's first
rectangle suffices whenever its arithmetic applies. This isolates learning
a new rule from learning to reduce longer paths. The assignment-first
comparator gets the true costs and the best ordering across all labor ties.

Elapsed time sums native chat processes from fresh training through the
first schedule or refusal. It includes startup and excludes fixture setup,
scoring and replay. Recorded readings count distinct settings in retained
observation maps, not all measurement calls. Validation references store
hashes only. Their cell counts are separate. Repeated reads, discarded
studies and transient probes cannot be counted from these journals.
"""
import argparse
from collections import Counter, defaultdict
from itertools import permutations, product
import json
from pathlib import Path
import random
import secrets
import shutil
from string import ascii_lowercase
import tempfile
import time

from benchmark_costs import invoke
from benchmark_grids import MEASUREMENTS

BENCHES = Path("examples/native/benches")
FAMILIES = ("sum", "product", "offset")
CONTROLS = ("ambiguous", "unsupported", "worker_exception", "bad_setup")


def factors(rng, workers, jobs, family, fee):
    rates = dict(zip(workers, rng.sample(range(2, 25), len(workers))))
    sizes = dict(zip(jobs, rng.sample(range(2, 25), len(jobs))))
    return {(w, j): rates[w] + sizes[j] if family == "sum" else
            rates[w] * sizes[j] + (fee if family == "offset" else 0)
            for w, j in product(workers, jobs)}


def install(root, rng, family, n):
    folder = root / MEASUREMENTS
    folder.mkdir(parents=True)
    (root / BENCHES).mkdir(parents=True)
    (root / ".pi-profile").mkdir()
    (root / ".pi-profile/active").write_text("1\n")
    labels = set()

    def names(k):
        result = []
        while len(result) < k:
            name = "".join(rng.choices(ascii_lowercase, k=6))
            if name not in labels:
                labels.add(name)
                result.append(name)
        return result

    # Random filenames carry no information about the laws. A 4x4
    # lesson has nine chords, a separate 3x3 validation grid has four.
    fees = rng.sample(range(2, 31), 3)
    parents = []
    for size, fee in zip((4, 3), fees):
        for law in FAMILIES:
            name = names(1)[0]
            table = factors(rng, names(size), names(size), law, fee)
            rows = [f"{v} {w} {j}" for (w, j), v in table.items()]
            rng.shuffle(rows)
            (folder / f"{name}.grid").write_text("credits\n" + "\n".join(rows) + "\n")
            if size == 4 and law != "offset":
                parents.append(f"Learn grid search from {name}")

    # In the scored cases each new job is measured on only one worker.
    # Every feasible schedule then needs at least one unlisted value.
    workers, core, jobs = names(4), names(4), names(n)
    law = "offset" if family == "worker_exception" else family
    prices = factors(rng, workers, core + jobs, law, fees[2])
    visible = list(product(workers, core)) + [(workers[0], j) for j in jobs]
    if family == "unsupported":
        prices[workers[-1], core[-1]] += 1
    elif family == "worker_exception":
        # All core cells still fit. A second measurement of a requested
        # job directly exposes a surcharge for one particular worker.
        extra = workers[-1], jobs[0]
        prices[extra] += 100
        visible.append(extra)
    elif family == "ambiguous":
        # Identical columns support both addition and multiplication.
        # The two completions disagree on the missing worker/job cells.
        for i, w in enumerate(workers, 1):
            for j in core:
                prices[w, j] = 10*i
        for i, j in enumerate(jobs, 2):
            prices[workers[0], j] = 10*i
    rows = [f"{w} {j} {prices[w, j]}" for w, j in visible]
    rng.shuffle(rows)
    (folder / "shift.rota").write_text("minutes\n" + "\n".join(rows) + "\n")

    start, edge = {}, {}
    for worker in workers:
        for job in jobs:
            start[worker, job] = rng.randint(1, 450)
        for a, b in product(jobs, repeat=2):
            edge[worker, a, b] = rng.randint(1, 450)
        # Measure A B B instead of A B. No complete two- or three-job
        # execution order appears in the setup readings.
        paths = [(j,) for j in jobs] + [(a, b, b) for a, b in product(jobs, repeat=2)]
        paths += rng.sample(list(product(jobs, repeat=4)), 4)
        rows = []
        for path in paths:
            total = start[worker, path[0]] + sum(edge[worker, a, b] for a, b in zip(path, path[1:]))
            if family == "bad_setup" and worker == workers[0] and len(path) == 4:
                total += 1
            rows.append(f"{total} " + " ".join(path))
        rng.shuffle(rows)
        (root / BENCHES / f"prep-{worker}.jobs").write_text(
            "minutes " + " ".join(jobs) + "\n" + "\n".join(rows) + "\n")
    expected = None if family in CONTROLS else optimum(workers, jobs, prices, start, edge)
    return parents, workers, jobs, expected


def optimum(workers, jobs, prices, start, edge):
    # Enumerate each injection and order directly. A transition is
    # charged by the worker receiving the current job.
    plans = []
    for order in permutations(jobs):
        for team in permutations(workers, len(jobs)):
            labor = sum(prices[w, j] for w, j in zip(team, order))
            setup = start[team[0], order[0]]
            setup += sum(edge[w, a, b] for w, a, b in zip(team[1:], order, order[1:]))
            plans.append((labor + setup, order, team, labor))
    total, order, team, _ = min(plans)
    minimum_labor = min(p[3] for p in plans)
    sequential = min(p[0] for p in plans if p[3] == minimum_labor)
    assignment = " ".join(f"{j}={w}" for j, w in zip(order, team))
    return f"Scheduled {total} minutes. {assignment}.", total, sequential


def records(root):
    return {p.name: p.read_bytes() for p in (root / ".pi-profile").glob("*.state")}


def unpack(value):
    # Decode the native checkpoint tags used by these observation maps.
    tag, data = value
    if tag == "t":
        return bytes(data).decode()
    if tag == "m":
        return {unpack(k): unpack(v) for k, v in data}
    if tag == "l":
        return [unpack(v) for v in data]
    return data


def reading_counts(root, frozen):
    def load(name):
        return unpack(json.loads(frozen[name].splitlines()[2]))

    bank = load("grid_search.state") if "grid_search.state" in frozen else {}
    lessons = {(r["name"], key) for r in bank.get("history", []) for key in r["observed"]}
    checks = {name for e in bank.get("experiments", []) for name, _ in e["tests"]}
    if any(not name.startswith("grid/") for name in checks) or any(name == "rota/shift" for name, _ in lessons):
        raise AssertionError("reused the requested rota for learning or validation")
    references = sum(len((root / MEASUREMENTS / (name[5:] + ".grid")).read_text().splitlines()) - 1
                     for name in checks)
    target = "grid_table_rota_shift.state"
    rota = len(load(target)["record"]["observed"]) if target in frozen else 0
    setup = sum(len(load(name)["observed"]) for name in frozen if name.startswith("cost_prep-"))
    return Counter(recorded_lessons=len(lessons), recorded_rota=rota, recorded_setup=setup,
                   recorded_readings=len(lessons) + rota + setup, referenced_validation_cells=references)


def answer(output):
    lines = output.strip().splitlines()
    if len(lines) < 2 or not lines[-1].startswith("Goodbye."):
        raise AssertionError(output)
    reply = lines[-2]
    if not reply.startswith(("Scheduled ", "I cannot")) or any("Scheduled " in x for x in lines[:-2]):
        raise AssertionError(output)
    return reply


def evaluate(root, chat, parents, workers, jobs, automatic):
    query = " rota shift | " + " ".join(jobs) + " | setup prep"
    metrics = Counter()

    def timed(turns):
        output, ms = invoke(root, chat, turns=turns)
        metrics["elapsed_ms"] += ms
        metrics["processes"] += 1
        return output

    if automatic:
        reply = answer(timed(["Solve" + query]))
        frozen = records(root)
    else:
        output = timed(parents)
        saved = records(root).get("grid_search.state")
        if not saved or output.count("Promoted grid search generation 1.") != 2:
            raise AssertionError(output)
        # Both arms stop setup work at the first failed study. Three jobs
        # need 3 singles, 9 triples and 2 checks, so allow a second round.
        if "Verified rota shift" in timed(["Study rota shift"]):
            for worker in sorted(workers):
                turns = [f"Study transitions for prep-{worker}"] * (len(jobs)-1)
                if "Verified the transition program" not in timed(turns):
                    break
        frozen = records(root)
        reply = answer(timed(["Schedule" + query]))
        if frozen.get("grid_search.state") != saved or records(root) != frozen:
            raise AssertionError("baseline changed the frozen methods or readings")

    metrics.update(reading_counts(root, frozen))
    if automatic and frozen.get("grid_search.state"):
        status, _ = invoke(root, chat, turns=["Method status"])
        if "rota/shift" in status or "cannot verify" in status:
            raise AssertionError(status)
    if reply.startswith("Scheduled "):
        if not frozen.get("grid_search.state"):
            raise AssertionError("scheduled without saving a method")
        if reply != answer(invoke(root, chat, turns=["Schedule" + query])[0]):
            raise AssertionError("schedule changed after restart")
    if frozen != records(root):
        raise AssertionError("replay changed the verified program or readings")
    return reply, metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("chat", type=Path)
    parser.add_argument("--rounds", type=int, default=2, help="alternate two and three requested jobs")
    parser.add_argument("--seed", type=int)
    args = parser.parse_args()
    if args.rounds < 1:
        parser.error("positive rounds required")
    seed = args.seed if args.seed is not None else secrets.randbits(32)
    print("seed", seed, "rounds", args.rounds, flush=True)
    scores = defaultdict(Counter)
    started = time.perf_counter()
    for i in range(args.rounds):
        for family in FAMILIES + CONTROLS:
            rng = random.Random(f"{seed}:{i}:{family}")
            with tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp) / "parent"
                parents, workers, jobs, expected = install(root, rng, family, 2 + i % 2)
                shutil.copytree(root, Path(tmp) / "auto")
                arms = ("parent", "auto")
                results = {arm: evaluate(Path(tmp) / arm, args.chat.resolve(), parents, workers, jobs,
                                         arm == "auto") for arm in (arms if i % 2 == 0 else reversed(arms))}
            score = scores[family]
            score["cases"] += 1
            for arm, (reply, metrics) in results.items():
                score.update({arm + "_" + k: v for k, v in metrics.items()})
                declined = reply.startswith("I cannot")
                correct = expected is not None and reply == expected[0]
                score[arm + "_declined"] += declined
                score[arm + "_correct"] += correct
                score[arm + "_wrong"] += not (declined or correct)
            if expected is not None:
                old, new = (results[arm][0] == expected[0] for arm in arms)
                score["gained"] += new and not old
                score["lost"] += old and not new
                if new:
                    _, joint, sequential = expected
                    score["joint_minutes"] += joint
                    score["assignment_first_minutes"] += sequential
                    score["beat_assignment_first"] += joint < sequential
                    score["minutes_saved"] += sequential - joint
    print("Recorded readings are retained settings only. Validation references are separate.")
    print("Elapsed ms includes startup through first reply or refusal, excluding replay.")
    aggregate = Counter()
    for score in scores.values():
        aggregate.update(score)
    for family, score in [*scores.items(), ("all", aggregate)]:
        print(family, json.dumps({k: round(v, 2) for k, v in score.items()}, sort_keys=True))
    print("elapsed seconds", round(time.perf_counter() - started, 2))
    if any(s["auto_wrong"] or s["parent_wrong"] or s["lost"] for s in scores.values()):
        raise AssertionError("incorrect schedule, unsupported answer or lost coverage")
    if any(scores[f]["parent_correct"] != args.rounds for f in ("sum", "product")):
        raise AssertionError("baseline did not retain ordinary arithmetic")
    if scores["offset"]["gained"] != args.rounds:
        raise AssertionError("expected new coverage of independent fixed fees")


if __name__ == "__main__":
    main()
