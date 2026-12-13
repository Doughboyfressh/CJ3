"""Replay the 40 development histories and 70 further held-out histories.

The route file stores station, movements, magnitude, matched flag and the
positions of the three cases in the frozen trial. These cases are public
regressions. They do not represent 120 independent samples.
"""
from collections import Counter
from itertools import product
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

if __package__:
    from .test_sense_transfer import probe, replay, start_state
else:
    from test_sense_transfer import probe, replay, start_state


CHECK = Path(sys.argv.pop(1)).resolve() if __name__ == "__main__" and len(sys.argv) > 1 else None
SHA256 = "1346a359b9464dd36a4091a5a6b1d8bf4ab50885e5debe28649eb33ecc8fc3fa"
BASELINES = {"fixed": [2, 26, -1, 1, 2, 0, 0], "cautious": [3, 27, -1, 1, 2, 0, 0]}
# Correct, wrong, unknown, physical actions, rests, probes, charged cost.
EXPECTED = {"fit": (84, 36, 0, 768, 240, 192, 624),
            "challenge": (112, 8, 0, 723, 321, 201, 723),
            "previous": (120, 0, 0, 920, 360, 200, 760),
            "deep": (120, 0, 0, 840, 440, 200, 840),
            "fixed": (119, 1, 0, 804, 402, 201, 804),
            "cautious": (120, 0, 0, 1000, 600, 200, 1000)}


HOLDOUT = {"fit": (1772, 328, 0, 13728, 4200, 3432, 11064),
           "challenge": (2016, 84, 0, 12600, 5600, 3500, 12600),
           "previous": (2100, 0, 0, 16100, 6300, 3500, 13300),
           "deep": (2100, 0, 0, 14700, 7700, 3500, 14700),
           "fixed": (2100, 0, 0, 14000, 7000, 3500, 14000),
           "cautious": (2100, 0, 0, 17500, 10500, 3500, 17500)}


def cases():
    rows = [None] * 120
    for line in Path(__file__).with_name("sense_routes.jsonl").read_text().splitlines():
        at, route, delta, matched, positions = json.loads(line)
        for kind, index in enumerate(positions):
            rows[index] = [at, route, kind, delta, matched]
    encoded = "".join(json.dumps(row, separators=(",", ":")) + "\n" for row in rows)
    if hashlib.sha256(encoded.encode()).hexdigest() != SHA256:
        raise ValueError("Changed stress trial")
    return rows


def boundary_route(preparation, repeats):
    # Reaching again (BAG) costs one more fatigue unit than regripping
    # twice (GDG). Each final reach/retract pair adds another two.
    return "RAGUHUHXUHXUHUHD" + preparation + "XUHDBLR" + "AB" * repeats + "AG"


def query(requests):
    lines = "".join(json.dumps(row) + "\n" for row in requests)
    with tempfile.TemporaryDirectory() as root:
        output = subprocess.check_output([CHECK], input=lines, text=True, cwd=root, timeout=90)
    rows = list(map(json.loads, output.splitlines()))
    if len(rows) != len(requests):
        raise AssertionError("Incomplete native stress trial")
    return rows


@unittest.skipUnless(CHECK, "supply native sensecheck executable")
class SenseStress(unittest.TestCase):
    def test_frozen_routes(self):
        rows = cases()
        self.assertEqual(len({start_state(*r)[0] for r in rows if r[2] == 0}), 40)
        self.score(rows, EXPECTED)

    def test_fresh_histories(self):
        # Check that even the cost of a heavier failed lift cannot land
        # on a state seen during training, challenge or development.
        old = {(r[0], r[1]) for r in cases()}
        old.update([(1, "AGUHUH"), (2, "RAGUHUH"), (3, "RRAXGUHUH")])
        old.update((1, "AGUHUHD" + "BA" * n + "G") for n in range(12))
        old.add((2, boundary_route("BAG", 15)))
        known = {start_state(a, p, 2, d, 0)[0] for a, p in old for d in range(6)}
        data = Path(__file__).with_name("sense_holdout.jsonl").read_bytes()
        self.assertEqual(hashlib.sha256(data).hexdigest(),
                         "53178ba8459b77078331810854c4f7f14cb0adc94b1051ed33ad78c11d527288")
        history = [json.loads(line) for line in data.splitlines()]
        self.assertEqual(len({tuple(r[2:]) for r in history}), 70)
        rows = []
        for at, route, e, t, f in history:
            self.assertEqual(start_state(at, route, 0, 1, 0)[0], (e, t, f))
            for d, m, k in product(range(1, 6), range(2), range(3)):
                rows.append([at, route, k, d, m])
        self.assertEqual(len(rows), 2100)
        states = {start_state(*r) for r in rows}
        self.assertEqual(len(states), 1118)
        self.assertFalse(known.intersection(s[0] for s in states))
        self.score(rows, HOLDOUT)

    def test_counterexample_at_the_fatigue_boundary(self):
        # Only the 95-unit route was given to the deeper challenge.
        # The previous tree rests three times, lifts a known six, then
        # retries immediately. Fatigue before that retry equals
        # max(0, initial - 90) + 22, exceeding 25 at initial fatigue 94.
        previous = [27, -1, 0, 1, 1, 2, 0]
        revised = query([["deep"]])[0]["model"]
        self.assertEqual(revised, [3, 25, -1, 1, 2, 0, 0])
        rows = []
        for fatigue in range(90, 95):
            route = boundary_route("BAG" if fatigue % 2 else "GDG", (fatigue - 64) // 2)
            self.assertEqual(start_state(2, route, 0, 1, 0)[0][2], fatigue)
            for d, m, k in product(range(1, 6), range(2), range(3)):
                rows.append([2, route, k, d, m])
        old = query([["route", previous, *r] for r in rows])
        new = query([["route", revised, *r] for r in rows])
        for case, before, after in zip(rows, old, new):
            start = start_state(*case)
            # Grade on independent copies. A preceding lift changes the
            # outcome of the second measurement in the failing schedule.
            recovered = (probe(start, 3)[1], probe(start, 27)[1])
            target = {(1, 1): 0, (0, 0): 1, (0, 1): 2}[recovered]
            self.assertEqual(target, case[2])
            for model, run in ((previous, before), (revised, after)):
                self.assertEqual((run["ops"], run["bits"], run["prediction"]),
                                 replay(model, start), case)
            if target == 0 and start[0][2] == 94:
                self.assertEqual(before["bits"], [1, 0])
                self.assertEqual(before["prediction"], 2)
            else:
                self.assertEqual(before["prediction"], target, case)
            self.assertEqual(after["prediction"], target, case)

    def test_reject_illegal_or_incomplete_histories(self):
        model = BASELINES["cautious"]
        bad = [None, "", 1, "AGUH", "AUGUHUH", "AGUHU", "AGUHUHZ",
               "AGUHUHD", "AGUHUHXXX", "AGUHUH" + "DG" * 30]
        self.assertEqual(query([["route", model, 1, p, 0, 1, 0] for p in bad]), [None] * len(bad))

    def score(self, rows, expected):
        stages = ["fit", "challenge", "deep"]
        reports = query([[s] for s in stages])
        models = {name: report["model"] for name, report in zip(stages, reports)}
        models["previous"] = reports[-1]["revisions"][-1]["model"]
        self.assertEqual(models["fit"], [26, -1, 0, 1, 1, 2, 0])
        self.assertEqual(models["challenge"], [2, 25, -1, 1, 2, 0, 0])
        starts = [start_state(*r) for r in rows]
        # Each grade uses two independent, fully recovered copies.
        outcomes = {(1, 1): 0, (0, 0): 1, (0, 1): 2}
        targets = [outcomes[probe(s, 3)[1], probe(s, 27)[1]] for s in starts]
        self.assertEqual(targets, [r[2] for r in rows])
        for name, model in {**models, **BASELINES}.items():
            runs = query([["route", model, *r] for r in rows])
            totals = Counter()
            for case, start, run, target in zip(rows, starts, runs, targets):
                ops, bits, prediction = replay(model, start)
                rests = sum(op % 4 for op in ops)
                cost = 2 * len(ops) + rests
                # A change of object after success adds lower and release.
                actions = cost + (2 if len(bits) == 2 and bits[0] else 0)
                self.assertIsInstance(run, dict, case)
                self.assertEqual(set(run), {"ops", "bits", "steps", "cost", "prediction"})
                self.assertEqual((run["ops"], run["bits"], run["cost"], run["prediction"]),
                                 (ops, bits, cost, prediction), (name, case))
                self.assertIs(type(run["steps"]), int)
                self.assertGreater(run["steps"], 0)
                totals.update(correct=prediction == target, wrong=prediction not in (-1, target),
                              unknown=prediction == -1, actions=actions, rests=rests,
                              probes=len(bits), cost=cost)
            print(f"Sense stress {name} on {len(rows)} cases {dict(totals)}", flush=True)
            self.assertEqual(tuple(totals[key] for key in (
                "correct", "wrong", "unknown", "actions", "rests", "probes", "cost")),
                expected[name], name)


if __name__ == "__main__":
    unittest.main()
