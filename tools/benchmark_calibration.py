"""Benchmark native two-reading calibration and a static-pair upper bound.

python3 tools/benchmark_calibration.py out/cal-chat --rounds 2 --seed 1836914662

The oracle picks a pair in hindsight for each visible tree. It must use
that pair in every indistinguishable world. The analytic sequential rule
knows the algebra and can use the first measured value to choose the second.
Both references are independent of Pi. Counts audit accepted study journals.
"""
import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
from fractions import Fraction
from itertools import combinations, product
import json
from pathlib import Path
import random
import secrets
import shutil
from string import ascii_lowercase
import tempfile
import time

from benchmark_autonomy import unpack
from benchmark_costs import invoke
from benchmark_grids import MEASUREMENTS, snapshot


@dataclass
class World:
    readings: dict
    paths: dict  # chord or unlisted query -> three visible tree keys
    query: str
    answer: int | None
    fee: int

    def install(self, root, name):
        rows = [f"{v} {key}" for key, v in self.readings.items()]
        (root / MEASUREMENTS / f"{name}.grid").write_text("credits\n" + "\n".join(rows) + "\n")

    def chords(self):
        return sorted(self.paths.keys() - {self.query})

    def visible(self):
        tree = {k: v for k, v in self.readings.items() if k not in self.paths}
        return list(self.readings), self.paths, self.query, tree


def names(rng, n):
    labels = set()
    while len(labels) < n:
        labels.add("".join(rng.choices(ascii_lowercase, k=7)))
    return sorted(labels)


def dense(rng, kind, fee, training=False):
    rows, cols = names(rng, 4), names(rng, 5)
    rates = rng.sample(range(2, 23), 4)
    sizes = rng.sample((29, 31, 37, 41, 43, 47, 53, 59), 5)
    if kind == "repeat":
        sizes[2] = sizes[1]
    elif kind == "degenerate":
        sizes[1] = sizes[0]
    elif kind == "ambiguous":
        # Fees k and k+1 give integral completions which disagree on the
        # hidden row. All visible core columns are identical.
        rates, sizes = [1, 2, 3, 4], [2, 2, 2, 2, 4]

    def key(i, j):
        return rows[i] + " " + cols[j]

    cells = list(product(range(4), range(4)))
    if not training:
        cells.append((0, 4))
    rng.shuffle(cells)
    readings = {key(i, j): fee + rates[i]*sizes[j] for i, j in cells}
    if kind == "inconsistent":
        readings[key(3, 3)] += 1
    # The extra column makes row zero the unique root. Column zero
    # reaches every other row first in lexical order.
    paths = {key(i, j): (key(i, 0), key(0, 0), key(0, j)) for i, j in cells if i and j}
    if not training:
        paths[key(1, 4)] = (key(1, 0), key(0, 0), key(0, 4))
    truth = None if kind in ("inconsistent", "ambiguous") else fee + rates[1]*sizes[4]
    return World(readings, paths, key(1, 4), truth, fee)


# Common outer readings x and z, three middle readings, one extra column
# and three feasible origins. Each pair of informative rectangles has the
# same four values in one of the worlds. The fourth rectangle is degenerate.
TRIPLETS = (
    (2, 44, (8, 14, 26), 53, (-1, -10, -46)),
    (2, 98, (18, 42, 50), 178, (-14, -22, -238)),
    (2, 152, (32, 47, 92), 192, (-16, -88, -268)),
    (2, 170, (44, 65, 86), 212, (-40, -82, -250)),
)


def triplet(rng, template):
    x, z, mids, extra, origins = template
    scale = rng.randint(2, 60)
    shift = rng.randint(1, 1000) + scale*abs(min(origins))
    hub, *rows = names(rng, 5)
    cols = names(rng, 9)
    branches = list(zip(mids, [x]*3))
    rng.shuffle(branches)
    branches.append((mids[0], mids[0]))
    q = branches.index((mids[0], x))
    query = rows[q] + " " + cols[-1]
    paths = {row + " " + cols[i+4]: (row + " " + cols[i], hub + " " + cols[i], hub + " " + cols[i+4])
             for i, row in enumerate(rows)}
    paths[query] = (rows[q] + " " + cols[q], hub + " " + cols[q], hub + " " + cols[-1])
    worlds = []
    for k in origins:
        values = {hub + " " + cols[-1]: extra}
        for i, (mid, outer) in enumerate(branches):
            values[hub + " " + cols[i]] = mid
            values[hub + " " + cols[i+4]] = z
            values[rows[i] + " " + cols[i]] = outer
            rate = Fraction(outer-k, mid-k)
            values[rows[i] + " " + cols[i+4]] = k + rate*(z-k)
            if i == q:
                values[query] = k + rate*(extra-k)
        if any(v != int(v) for v in values.values()):
            raise AssertionError("nonintegral world")
        truth = shift + scale*int(values.pop(query))
        if not worlds:
            order = list(values)
            rng.shuffle(order)
        readings = {key: shift + scale*int(values[key]) for key in order}
        worlds.append(World(readings, paths, query, truth, shift + scale*k))
    rng.shuffle(worlds)
    return worlds


def forecast(world, pair):
    # Only the tree and the chosen cells determine the origin. Check
    # every remaining chord without refitting. Use exact rationals.
    rectangles, origins = set(), set()
    for key in pair:
        a, b, c = (world.readings[k] for k in world.paths[key])
        d = world.readings[key]
        if a+c == b+d:
            return None
        rectangles.add(tuple(sorted((a, b, c, d))))
        origins.add(Fraction(a*c - b*d, a+c - b-d))
    if len(rectangles) != 2 or len(origins) != 1:
        return None
    fee = origins.pop()
    tree = world.visible()[-1]
    if fee.denominator != 1 or not fee or fee >= min(tree.values()):
        return None
    predictions = {}
    for key, path in world.paths.items():
        if key in pair:
            continue
        a, b, c = (tree[k] - fee for k in path)
        predictions[key] = fee + a*c/b
    answer = predictions.pop(world.query)
    if any(value != world.readings[key] for key, value in predictions.items()):
        return None
    return answer


def sequential(world):
    # Pick a nondegenerate path from the tree, then use just its measured
    # fourth value to predict which other rectangles would be redundant.
    # No retries on contradictions and at most two calibration readings.
    tree = world.visible()[-1]
    first = None
    for key in world.chords():
        a, b, c = (tree[k] for k in world.paths[key])
        if a == b or b == c:
            continue
        if first is None:
            d = world.readings[key]
            if a+c == b+d:
                return None
            k = Fraction(a*c - b*d, a+c - b-d)
            if k.denominator != 1 or not k or k >= min(tree.values()):
                return None
            first = key
            seen = sorted((a, b, c, d))
            continue
        predicted = k + (a-k)*(c-k)/(b-k)
        if predicted.denominator != 1:
            return None
        if sorted((a, b, c, predicted)) != seen:
            return forecast(world, [first, key])
    return None


def static_bound(worlds):
    first = worlds[0]
    if any(w.visible() != first.visible() for w in worlds):
        raise AssertionError("static comparison requires identical public evidence")
    wins = []
    for pair in combinations(first.chords(), 2):
        predictions = [forecast(w, pair) for w in worlds]
        if any(y is not None and y != w.answer for y, w in zip(predictions, worlds)):
            raise AssertionError("reference forecast disagreed with the hidden factors")
        wins.append(sum(y is not None for y in predictions))
    return max(wins), wins.count(max(wins))


def train(tmp, rng, chat):
    parent, learned = tmp / "parent", tmp / "learned"
    (parent / MEASUREMENTS).mkdir(parents=True)
    (parent / ".pi-profile").mkdir()
    (parent / ".pi-profile/active").write_text("1\n")
    for kind, name, fee in (("dense", "lesson", 11), ("repeat", "check", 23)):
        dense(rng, kind, fee, training=True).install(parent, name)
    output, _ = invoke(parent, chat, turns=["Learn grid search from lesson"])
    if "Promoted grid search generation 1." not in output:
        raise AssertionError(output)
    shutil.copytree(parent, learned)
    output, _ = invoke(learned, chat, turns=["Evolve calibration from grid/check"])
    if "Promoted calibration" not in output:
        raise AssertionError(output)
    saved = snapshot(learned)
    status, _ = invoke(learned, chat, turns=["Calibration status"])
    if ("grid_calibration.state" not in saved or not status.startswith("Learned calibration")
            or snapshot(learned) != saved or "grid_calibration.state" in snapshot(parent)):
        raise AssertionError(status)
    return parent, learned


def replay(root, chat, world, learned):
    world.install(root, "target")
    before = snapshot(root)
    study, _ = invoke(root, chat, turns=["Study grid target"])
    frozen = snapshot(root)
    journal = "grid_table_target.state"
    if before != {k: v for k, v in frozen.items() if k != journal}:
        raise AssertionError("study changed the frozen procedure")
    # A separate invocation must reconstruct a certified result or decline.
    output, _ = invoke(root, chat, turns=["Predict grid target | " + world.query])
    if frozen != snapshot(root):
        raise AssertionError("prediction changed the saved evidence")
    if journal not in frozen:
        if not study.startswith("I cannot") or not output.startswith("I cannot"):
            raise AssertionError((study, output))
        return None
    if not study.startswith("Verified grid target"):
        raise AssertionError(study)
    record = unpack(json.loads(frozen[journal].splitlines()[2]))["record"]
    first = world.chords()[:2]
    pair = record.get("calibration", None if learned else first)
    if not isinstance(pair, list) or len(pair) != 2 or len(set(pair)) != 2 or (not learned and pair != first):
        raise AssertionError("invalid calibration pair")
    checks = record["checks"]
    remaining = set(world.chords()) - set(pair)
    if (not set(pair) <= set(world.chords()) or len(remaining) < 2 or len(checks) != len(remaining)
            or dict(checks) != {k: world.readings[k] for k in remaining}
            or record["observed"] != world.readings or record["offset"] != world.fee):
        raise AssertionError("wrong offset, missing holdouts or incorrect recorded readings")
    if (world.answer is None or forecast(world, pair) != world.answer
            or output.splitlines()[0] != f"Estimated {world.answer} credits."):
        raise AssertionError((world.answer, output))
    return pair


def groups(rng):
    for kind in ("dense", "repeat", "degenerate", "ambiguous", "inconsistent"):
        for _ in range(2 if kind in ("ambiguous", "inconsistent") else 4):
            yield kind, [dense(rng, kind, rng.randint(31, 90))]
    for template in TRIPLETS:
        yield "triplet", triplet(rng, template)


def run(tmp, rng, chat, totals):
    profiles = train(tmp, rng, chat)
    for kind, worlds in groups(rng):
        score = totals[kind]
        best, ties = static_bound(worlds)
        score["groups"] += 1
        score["static_correct"] += best
        score["static_tied_groups"] += ties > 1
        choices = []
        for world in worlds:
            score["worlds"] += 1
            score["controls"] += world.answer is None
            analytic = sequential(world)
            if analytic is not None and analytic != world.answer:
                raise AssertionError("analytic sequential rule returned a wrong answer")
            score["analytic_correct"] += analytic is not None
            score["analytic_declined"] += analytic is None
            results = []
            for profile in profiles:
                with tempfile.TemporaryDirectory(dir=tmp) as trial:
                    root = Path(trial) / "run"
                    shutil.copytree(profile, root)
                    start = time.perf_counter()
                    pair = replay(root, chat, world, profile == profiles[1])
                    score[profile.name + "_ms"] += (time.perf_counter() - start)*1000
                results.append(pair)
                score[profile.name + "_correct"] += pair is not None
                score[profile.name + "_declined"] += pair is None
                if pair:
                    score[profile.name + "_calibrations"] += len(pair)
                    score[profile.name + "_checks"] += len(world.chords()) - len(pair)
            parent, learned = results
            score["gained"] += parent is None and learned is not None
            score["lost"] += parent is not None and learned is None
            if learned:
                choices.append(learned)
        if kind == "triplet":
            if best != 2 or ties != 3 or len({w.answer for w in worlds}) != 3:
                raise AssertionError("invalid static bound on triplet")
            if len({p[0] for p in choices}) > 1:
                raise AssertionError("first choice depended on a hidden outcome")
            score["changed_second"] += len({p[1] for p in choices}) > 1


def demo(chat):
    repo = Path(__file__).resolve().parents[1]
    with tempfile.TemporaryDirectory() as work:
        root = Path(work)
        shutil.copytree(repo / "examples/calibration", root / MEASUREMENTS)
        (root / ".pi-profile").mkdir()
        (root / ".pi-profile/active").write_text("1\n")
        turns = (repo / "examples/calibration.in").read_text().splitlines()
        reply, _ = invoke(root, chat, turns=turns)
        print(reply, end="")
        expected = [f"Estimated {price} credits." for price in (17, 32, 42)]
        if [s for s in reply.splitlines() if s.startswith("Estimated ")] != expected:
            raise AssertionError("the demo did not reproduce the three hidden prices")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("chat", type=Path)
    parser.add_argument("--rounds", type=int, default=2)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--demo", action="store_true", help="run the interactive example in a temporary profile")
    args = parser.parse_args()
    if args.demo:
        return demo(args.chat.resolve())
    if args.rounds < 1:
        parser.error("positive rounds required")
    seed = args.seed if args.seed is not None else secrets.randbits(32)
    print("seed", seed, "rounds", args.rounds, flush=True)
    totals = defaultdict(Counter)
    start = time.perf_counter()
    for i in range(args.rounds):
        with tempfile.TemporaryDirectory() as tmp:
            run(Path(tmp), random.Random(f"{seed}:{i}"), args.chat.resolve(), totals)
    overall = Counter()
    for score in totals.values():
        overall.update(score)
    for name, score in [*totals.items(), ("all", overall)]:
        print(name, json.dumps({k: round(v, 2) for k, v in score.items()}, sort_keys=True))
    print("elapsed seconds", round(time.perf_counter() - start, 2))
    tri = totals["triplet"]
    if (overall["lost"] or tri["changed_second"] != tri["groups"]
            or tri["learned_correct"] != tri["worlds"] or overall["learned_correct"] <= overall["static_correct"]
            or overall["learned_correct"] != overall["worlds"] - overall["controls"]
            or overall["analytic_correct"] != overall["learned_correct"]):
        raise AssertionError("expected retention and an adaptive advantage")


if __name__ == "__main__":
    main()
