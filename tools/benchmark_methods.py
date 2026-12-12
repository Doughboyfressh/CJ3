"""Test grid-to-rota learning and transfer back to fresh grids.

python3 tools/benchmark_methods.py out/chat --rounds 1 --seed 1836914662
"""
import argparse
from collections import Counter, defaultdict
from itertools import permutations
import json
from operator import add, mul
from pathlib import Path
import random
import secrets
import subprocess
import sys
import shutil
from string import ascii_lowercase
import tempfile
import time

from benchmark_costs import invoke
from benchmark_grids import MEASUREMENTS, device, evaluate, snapshot

FAMILIES = {"additive": add, "multiplicative": mul}
RESEARCH = "Research methods from rota/red rota/blue | grid/sun grid/moon"


def train(tmp, chat, rng, labels):
    parent = tmp / "parent"
    child = tmp / "child"
    folder = parent / MEASUREMENTS
    folder.mkdir(parents=True)
    (parent / ".pi-profile").mkdir()
    (parent / ".pi-profile/active").write_text("1\n")
    turns = []
    for law, name in zip(FAMILIES.values(), ("mill", "kiln")):
        grid, _ = device(rng, labels, law, "dense")
        (folder / f"{name}.grid").write_text(grid)
        turns.append(f"Learn grid search from {name}")
    reply, _ = invoke(parent, chat, turns=turns)
    saved = snapshot(parent).get("grid_search.state")
    if reply.count("Promoted grid search generation 1.") != 2 or not saved:
        raise AssertionError(reply)

    # The sparse lessons have seven-cell checks. The separate selection
    # grids have five-cell checks. Neither group is used for final scoring.
    for law, source, check in zip(FAMILIES.values(), ("red", "blue"), ("sun", "moon")):
        source_grid, _ = device(rng, labels, law, "six_paths_4")
        rota = ["minutes"]
        for line in source_grid.splitlines()[1:]:
            value, worker, job = line.split()
            rota.append(f"{worker} {job} {value}")
        (folder / f"{source}.rota").write_text("\n".join(rota) + "\n")
        selection, _ = device(rng, labels, law, "four_paths_3")
        (folder / f"{check}.grid").write_text(selection)
    shutil.copytree(parent, child)
    reply, _ = invoke(child, chat, turns=[RESEARCH])
    promoted = snapshot(child).get("grid_search.state")
    if not reply.startswith("Promoted 2 methods.") or not promoted or promoted == saved:
        raise AssertionError(reply)
    return parent, child


def schedule(rng, labels, law):
    def name():
        while True:
            word = "".join(rng.choices(ascii_lowercase, k=7))
            if word not in labels:
                labels.add(word)
                return word

    workers = [name() for _ in range(7)]
    jobs = [name() for _ in range(8)]
    hub, *middle, near, far = workers
    end, *links, x, y, z = jobs
    # Four three-edge paths share only their endpoints. A pendant chain
    # places the requested jobs 3, 5 and 7 cells from the middle workers.
    observed = [(hub, x), (near, x), (near, y), (far, y), (far, z)]
    for worker, task in zip(middle, links):
        observed.extend([(hub, task), (worker, task), (worker, end)])
    rng.shuffle(observed)
    requested = [x, y, z]
    rng.shuffle(requested)

    # Randomly place the three lowest rates among the middle workers.
    # Every optimum must then use three genuinely unlisted costs.
    preferred = rng.sample(middle, 3)
    others = [w for w in workers if w not in preferred]
    rng.shuffle(others)
    rate = dict(zip(preferred + others, sorted(rng.sample(range(2, 81), len(workers)))))
    size = dict(zip(jobs, rng.sample(range(2, 81), len(jobs))))

    def price(worker, job):
        return law(rate[worker], size[job])

    rows = [f"{w} {j} {price(w, j)}" for w, j in observed]
    # Exhaust all injections independently of Pi, retaining every tied
    # solution. With additive costs the same workers can trade jobs.
    totals = {team: sum(price(w, j) for w, j in zip(team, requested))
              for team in permutations(workers, len(requested))}
    best = min(totals.values())
    valid = set()
    for team, total in totals.items():
        if total != best:
            continue
        if any(pair in observed for pair in zip(team, requested)):
            raise AssertionError("an optimal cost was exposed")
        assignment = " ".join(f"{j}={w}" for w, j in zip(team, requested))
        valid.add(f"Scheduled {best} minutes. {assignment}.")
    prompt = "Schedule rota shift | " + " ".join(requested)
    return "\n".join(["minutes", *rows, ""]), prompt, valid


def evaluate_schedule(root, chat, rota, prompt, valid):
    (root / MEASUREMENTS / "shift.rota").write_text(rota)
    before = snapshot(root)
    study, _ = invoke(root, chat, turns=["Study rota shift"])
    admitted = study.startswith("Verified rota shift ")
    if not admitted and not study.startswith("I cannot"):
        raise AssertionError(study)
    frozen = snapshot(root)
    journal = "grid_table_rota_shift.state"
    if admitted and not frozen.get(journal):
        raise AssertionError("verified without a saved rota")
    if before != {k: v for k, v in frozen.items() if k != journal}:
        raise AssertionError("study changed a frozen method or another device")
    output, _ = invoke(root, chat, turns=[prompt])
    if snapshot(root) != frozen:
        raise AssertionError("scheduling changed the frozen records")
    lines = output.splitlines()
    if len(lines) != 2 or not lines[-1].startswith("Goodbye."):
        raise AssertionError(output)
    if lines[0].startswith("I cannot"):
        return "declined"
    if not lines[0].startswith("Scheduled "):
        raise AssertionError(output)
    return "correct" if admitted and lines[0] in valid else "wrong"


def fixed_control(compiler, work):
    """Build the first-triple control in a separate source tree.

    Keep the production arithmetic, fit, proof and holdouts. Restrict
    reduction search to its first instruction before seeing any fixtures.
    """
    repo = Path(__file__).resolve().parents[1]
    for name in ("src", "examples"):
        shutil.copytree(repo / name, work / name)
    path = work / "src/pi/gridprograms.pi"
    source = path.read_text()
    start = source.index("skill grid_extend(")
    end = source.index("skill grid_synthesize(", start)
    body = source[start:end]
    for full, fixed in (("for start in [0,1,2]", "for start in [0]"),
                        ("for order in grid_permutations()", "for order in [[0,1,2]]")):
        if body.count(full) != 1:
            raise AssertionError("cannot identify the production reduction search")
        body = body.replace(full, fixed)
    path.write_bytes((source[:start] + body + source[end:]).encode())
    binary = "fixed.exe" if sys.platform == "win32" else "fixed"
    subprocess.run([compiler, "examples/native/chat.pi", binary], cwd=work,
                   check=True, stdout=subprocess.DEVNULL, timeout=180)
    return work / binary


def benchmark(chat, seed, rounds):
    rng = random.Random(seed)
    labels = set()
    scores = defaultdict(Counter)
    with tempfile.TemporaryDirectory() as folder:
        tmp = Path(folder)
        profiles = train(tmp, chat, rng, labels)
        for family, law in FAMILIES.items():
            for _ in range(rounds):
                # Produce the final questions only after both programs are
                # frozen. A dense core tests retention of the parent rule.
                grid, tests = device(rng, labels, law, "dense", target=True)
                rota = schedule(rng, labels, law)
                paired = []
                for profile in profiles:
                    with tempfile.TemporaryDirectory(dir=tmp) as run:
                        root = Path(run) / "trial"
                        shutil.copytree(profile, root)
                        counts, solved = evaluate(root, chat, grid, tests)
                        outcome = evaluate_schedule(root, chat, *rota)
                    score = scores[family, profile.name]
                    score.update({"grid_" + k: v for k, v in counts.items()})
                    for status in ("correct", "declined", "wrong"):
                        score["schedule_" + status] += outcome == status
                    paired.append((solved, outcome == "correct"))
                (before, was_solved), (after, is_solved) = paired
                gains = scores[family, "paired"]
                gains["grid_gained"] += len(after - before)
                gains["grid_lost"] += len(before - after)
                gains["schedule_gained"] += is_solved and not was_solved
                gains["schedule_lost"] += was_solved and not is_solved
    for (family, stage), counts in scores.items():
        print(family, stage, json.dumps(counts, sort_keys=True), flush=True)
    if any(c["grid_wrong"] or c["grid_controls_wrong"] or c["schedule_wrong"] for c in scores.values()):
        raise AssertionError("incorrect estimate, disconnected prediction or nonoptimal schedule")
    for family in FAMILIES:
        if scores[family, "parent"]["grid_path_3_correct"] != rounds:
            raise AssertionError(f"{family} parent failed the original rectangle task")
        gains = scores[family, "paired"]
        if (gains["grid_lost"] or gains["schedule_lost"]
                or not gains["grid_gained"] or not gains["schedule_gained"]):
            raise AssertionError(f"{family} failed to improve on both tasks without losses")
    return scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("chat", type=Path)
    parser.add_argument("--rounds", type=int, default=1)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--fixed-control", type=Path, metavar="COMPILER",
                        help="also run a native first-triple control on identical cases")
    args = parser.parse_args()
    if args.rounds < 1:
        parser.error("positive rounds required")
    seed = args.seed if args.seed is not None else secrets.randbits(32)
    print("seed", seed, "rounds", args.rounds, flush=True)
    with tempfile.TemporaryDirectory() as tmp:
        fixed = fixed_control(args.fixed_control.resolve(), Path(tmp)) if args.fixed_control else None
        for name, binary in (("search", args.chat.resolve()), ("first triple", fixed)):
            if binary is None:
                continue
            print(name, flush=True)
            start = time.perf_counter()
            scores = benchmark(binary, seed, args.rounds)
            print("elapsed seconds", round(time.perf_counter() - start, 2))
            if name == "search":
                original = scores
            else:
                print("same accuracy counts by family and stage", original == scores)


if __name__ == "__main__":
    main()
