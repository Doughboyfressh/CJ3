"""Compare frozen native grid procedures on identical, independently priced devices.

python3 tools/benchmark_grids.py out/chat --rounds 4 --seed 1836914662
"""
import argparse
from collections import Counter, defaultdict
from itertools import count, product
import json
from operator import add, mul
from pathlib import Path
import random
import secrets
import shutil
from string import ascii_lowercase
import tempfile

from benchmark_costs import invoke

MEASUREMENTS = Path("examples/native/measurements")
SHAPES = {
    "dense": None,
    "six_paths_3": (6, 3),
    "four_paths_3": (4, 3),
    "six_paths_4": (6, 4),
    "four_paths_4": (4, 4),
}
LESSONS = (("mill", "dense"), ("kiln", "six_paths_3"))
DISTANCES = (3, 5, 7, 9)


def graph(rng, shape, target):
    # Positive IDs are rows, negative IDs columns. A path gets fresh
    # interior vertices, so a pendant path has no shorter alternative.
    rows, columns = count(1), count(-1, -1)
    edges = []

    def path(start, length, end=None):
        for step in range(length):
            nxt = end if end is not None and step == length-1 else next(columns if start > 0 else rows)
            edges.append((start, nxt) if start > 0 else (nxt, start))
            start = nxt
        return start

    spec = SHAPES[shape]
    if spec is None:
        edges.extend(product([next(rows) for _ in range(4)], [next(columns) for _ in range(4)]))
    else:
        width, length = spec
        start, end = next(rows), next(columns if length % 2 else rows)
        for _ in range(width):
            path(start, length, end)
    queries = []
    if target:
        anchors = rng.sample(sorted({r for r, _ in edges}), len(DISTANCES))
        for r, distance in zip(anchors, DISTANCES):
            queries.append((r, path(r, distance), distance))
        # Both endpoints of a control have readings, in separate components.
        row, column = next(rows), next(columns)
        edges.append((row, column))
        queries.extend([(anchors[0], column, None), (row, queries[0][1], None)])
        rng.shuffle(queries)
    return edges, queries


def device(rng, labels, law, shape, target=False):
    edges, queries = graph(rng, shape, target)
    vertices = sorted({x for edge in edges for x in edge})
    factors = dict(zip(vertices, rng.sample(range(2, 81), len(vertices))))
    names = {}
    for vertex in vertices:
        name = "".join(rng.choices(ascii_lowercase, k=7))
        while name in labels:
            name = "".join(rng.choices(ascii_lowercase, k=7))
        labels.add(name)
        names[vertex] = name
    unit = rng.choice(("seconds", "minutes", "credits", "meters"))

    def truth(row, column):
        return law(factors[row], factors[column])

    readings = [f"{truth(r, c)} {names[r]} {names[c]}" for r, c in edges]
    rng.shuffle(readings)
    # The scorer calculates answers directly from the hidden factors.
    # Neither the query cells nor their answers are written into the grid.
    tests = []
    for r, c, distance in queries:
        if (r, c) in edges:
            raise AssertionError("query exposed")
        expected = None if distance is None else f"Estimated {truth(r, c)} {unit}."
        tests.append((f"Predict grid target | {names[r]} {names[c]}", distance, expected))
    return "\n".join([unit, *readings, ""]), tests


def snapshot(root):
    return {p.name: p.read_bytes() for p in (root / ".pi-profile").glob("grid*.state")}


def train(tmp, chat, rng, labels, law):
    initial = tmp / "gen0"
    (initial / MEASUREMENTS).mkdir(parents=True)
    (initial / ".pi-profile").mkdir()
    (initial / ".pi-profile/active").write_text("1\n")
    for name, shape in LESSONS:
        grid, _ = device(rng, labels, law, shape)
        (initial / MEASUREMENTS / f"{name}.grid").write_text(grid)
    profiles = [initial]
    for generation, (name, _) in enumerate(LESSONS, 1):
        root = tmp / f"gen{generation}"
        shutil.copytree(profiles[-1], root)
        before = snapshot(root).get("grid_search.state")
        reply, _ = invoke(root, chat, turns=[f"Learn grid search from {name}"])
        after = snapshot(root).get("grid_search.state")
        if (f"Promoted grid search generation {generation}." not in reply
                or not after or after == before):
            raise AssertionError(reply)
        profiles.append(root)
    return profiles


def evaluate(root, chat, grid, tests):
    (root / MEASUREMENTS / "target.grid").write_text(grid)
    before = snapshot(root)
    study, _ = invoke(root, chat, turns=["Study grid target"])
    admitted = "Verified grid target" in study
    if not admitted and "I cannot" not in study:
        raise AssertionError(study)
    frozen = snapshot(root)
    journal = "grid_table_target.state"
    if admitted and not frozen.get(journal):
        raise AssertionError("verified without a saved target")
    if before != {key: value for key, value in frozen.items() if key != journal}:
        raise AssertionError("study changed the trained procedure")

    # Restart before asking. A failed study must explicitly abstain too.
    output, _ = invoke(root, chat, turns=[query for query, _, _ in tests])
    replies = output.splitlines()
    if len(replies) != len(tests)+1 or not replies[-1].startswith("Goodbye."):
        raise AssertionError(output)
    if frozen != snapshot(root):
        raise AssertionError("predictions changed the learned program or saved study")
    counts = Counter(study_verified=int(admitted), study_declined=int(not admitted),
                     correct=0, wrong=0, declined=0, controls_declined=0, controls_wrong=0)
    solved = set()
    for reply, (_, distance, expected) in zip(replies, tests):
        declined = reply.startswith("I cannot")
        if not declined and not reply.startswith("Estimated "):
            raise AssertionError(reply)
        if distance is None:
            counts["controls_declined" if declined else "controls_wrong"] += 1
        elif declined:
            counts["declined"] += 1
        elif admitted and reply == expected:
            counts["correct"] += 1
            counts[f"path_{distance}_correct"] += 1
            solved.add(distance)
        else:
            counts["wrong"] += 1
    return counts, solved


def benchmark(chat, family, law, seed, rounds):
    rng = random.Random(f"{seed}:{family}")
    scores = defaultdict(Counter)
    labels = set()
    with tempfile.TemporaryDirectory() as folder:
        tmp = Path(folder)
        profiles = train(tmp, chat, rng, labels, law)
        for shape in SHAPES:
            group = "matched" if shape in dict(LESSONS).values() else "changed"
            for _ in range(rounds):
                grid, tests = device(rng, labels, law, shape, target=True)
                prior = []
                for generation, profile in enumerate(profiles):
                    # Each target starts with only the original training state.
                    with tempfile.TemporaryDirectory(dir=tmp) as trial:
                        root = Path(trial) / "run"
                        shutil.copytree(profile, root)
                        counts, solved = evaluate(root, chat, grid, tests)
                    for i, previous in enumerate(prior):
                        counts[f"gained_vs_gen{i}"] = len(solved - previous)
                        counts[f"lost_vs_gen{i}"] = len(previous - solved)
                    prior.append(solved)
                    for key in (shape, group, "all"):
                        scores[key, generation].update(counts)
    for (key, generation), counts in scores.items():
        print(family, key, f"gen{generation}", json.dumps(counts, sort_keys=True), flush=True)
    return any(counts["wrong"] or counts["controls_wrong"] for counts in scores.values())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("chat", type=Path)
    parser.add_argument("--rounds", type=int, default=4)
    parser.add_argument("--seed", type=int)
    args = parser.parse_args()
    if args.rounds < 1:
        parser.error("positive rounds required")
    seed = args.seed if args.seed is not None else secrets.randbits(32)
    print("seed", seed, "rounds", args.rounds, flush=True)
    wrong = False
    for family, law in (("additive", add), ("multiplicative", mul)):
        wrong |= benchmark(args.chat.resolve(), family, law, seed, args.rounds)
    if wrong:
        raise AssertionError("incorrect grid prediction or answer on disconnected controls")


if __name__ == "__main__":
    main()
