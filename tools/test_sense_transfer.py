"""Replay the physical experiment and grade transfer of the frozen tree.

The 198 held-out routes include duplicate physical states. Report both
route-weighted scores and scores counting each post-failure state once.
The second tree is a targeted correction after observing the first scores.
Its replay of the same 198 routes is a regression test, not a blind trial.
Training, walking and the common three lifts precede the timed probes.
"""
from collections import Counter
from itertools import product
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

if __package__:
    from .test_body_fatigue import observe_attempt
    from .test_sense_learning import exhaustive
else:
    from test_body_fatigue import observe_attempt
    from test_sense_learning import exhaustive


CHECK = Path(sys.argv.pop(1)).resolve() if __name__ == "__main__" and len(sys.argv) > 1 else None
TRAIN = list(product([1], range(3), [1, 3], range(2)))
CHALLENGE = [(at, kind, delta, matched)
             for at, delta, matched, kind in product((2, 3), (1, 3), range(2), range(3))]
HELD_OUT = list(product(range(2, 13), range(3), [2, 4, 5], range(2)))
BASELINES = {
    # A failed retry alone leaves the body and the crate indistinguishable.
    "retry": [3, -1, -1, -1, -1, 0, 0],
    "rested_pair": [3, 27, 27, 1, 2, -1, 0],
    # A stronger comparator stops on an early success and rests twice.
    "short_pair": [2, 26, -1, 1, 2, 0, 0],
}


def query(requests):
    lines = "".join(json.dumps(q, separators=(",", ":")) + "\n" for q in requests)
    with tempfile.TemporaryDirectory() as folder:
        data = subprocess.check_output([CHECK], cwd=folder, input=lines, text=True, timeout=90)
        if list(Path(folder).iterdir()):
            raise AssertionError("Sense checks wrote to the temporary profile")
    results = list(map(json.loads, data.splitlines()))
    if len(results) != len(requests):
        raise AssertionError(f"Expected {len(requests)} replies, got {len(results)}")
    return results


def fixture(at, kind, delta, matched):
    # at-1 strides and one reach. One rest restores every station at 3 or
    # beyond. All three attempts use the same grip, with zero-cost lowers.
    if at >= 3:
        energy, heat, fatigue = 100, 20, 0
    else:
        energy, heat, fatigue = 100 - 2 * at, 20 + at, 2 * at
    energy, heat, fatigue = energy - 1, heat + 1, fatigue + 1
    strength = 6 - delta if kind == 1 else 6
    original = 6 + delta if kind == 2 else 6
    for effort in (6, 6, 6 if matched else original):
        cost = 2 + 2 * effort
        energy -= cost
        heat += (cost + 2) // 3
        fatigue += cost + effort
    return (energy, heat, fatigue), strength, original


def start_state(at, route, kind, delta, matched):
    # R/L stride, A reach, B retract, G grip, D release, U lift, H lower,
    # X rest. The driver separately checks pose, movement and lift legality.
    energy, heat, fatigue = 100, 20, 0
    for step in route:
        if step == "X":
            energy = min(100, energy + 30)
            heat = max(20, heat - 12)
            fatigue = max(0, fatigue - 30)
        elif step not in "BDH":
            cost = {"R": 2, "L": 2, "A": 2, "G": 1, "U": 14}[step]
            energy -= cost
            heat += (cost + 2) // 3
            fatigue += cost + (6 if step == "U" else 0)
    strength = 6 - delta if kind == 1 else 6
    original = 6 + delta if kind == 2 else 6
    # The failed lift starts with a grip. A matched trial retains the same
    # aftermath as a six-unit failure, regardless of the actual new mass.
    load = 6 if matched else original
    cost = 2 + 2 * load
    state = energy - cost, min(50, heat + (cost + 2) // 3), min(100, fatigue + cost + load)
    return state, strength, original


def probe(start, op):
    (energy, heat, fatigue), strength, original = start
    reference, rests = divmod(op, 4)
    state = (min(100, energy + 30 * rests), max(20, heat - 12 * rests),
             max(0, fatigue - 30 * rests))
    state, event = observe_attempt(state, reference or original, strength)
    return (state, strength, original), int(event == "lifted")


def measure(start):
    trials = [probe(start, op) for op in range(28)]
    firsts = [bit for _, bit in trials]
    seconds = [[probe(after, op)[1] for op in range(28)] for after, _ in trials]
    # Each target reading starts from the original state, unlike probes
    # in the two-step experiment where the first changes the second.
    target = {(1, 1): 0, (0, 0): 1, (0, 1): 2}[firsts[3], firsts[27]]
    return [target, firsts, seconds]


def replay(model, start):
    first = model[0]
    after, x = probe(start, first)
    second = model[1 + x]
    ops, bits = [first], [x]
    y = 0
    if second >= 0:
        _, y = probe(after, second)
        ops.append(second)
        bits.append(y)
    return ops, bits, model[3 + 2 * x + y]


@unittest.skipUnless(CHECK, "supply the native sensecheck executable")
class SenseTransfer(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.initial, cls.corrected = query([["fit"], ["challenge"]])

    def test_independent_physics_and_training(self):
        # Check all 28 first actions and all 784 continuations per state.
        cases = list({fixture(*case): case for case in TRAIN + CHALLENGE + HELD_OUT}.values())
        rows = query([["measure", *case] for case in cases])
        for case, row in zip(cases, rows):
            self.assertEqual(row, measure(fixture(*case)), case)
        expected = exhaustive([measure(fixture(*case)) for case in TRAIN])
        self.assertEqual({k: self.initial[k] for k in expected}, expected)

    def test_one_counterexample_and_revalidation(self):
        before, after = self.initial["model"], self.corrected["model"]
        starts = [fixture(*case) for case in CHALLENGE]
        missed = next(s for s in starts if replay(before, s)[2] != measure(s)[0])
        self.assertEqual(missed, fixture(2, 0, 1, 0))
        ops, bits, prediction = replay(before, missed)
        witness, = self.corrected["revisions"]
        self.assertEqual((witness["ops"], witness["bits"], witness["prediction"],
                          witness["observed"]), (ops, bits, prediction, measure(missed)[0]))
        self.assertEqual((self.corrected["added"], self.corrected["checked"]), (1, len(starts)))
        rows = [measure(fixture(*case)) for case in TRAIN] + [measure(missed)]
        expected = exhaustive(rows)
        self.assertEqual({k: self.corrected[k] for k in expected}, expected)
        runs = query([["run", after, *case] for case in TRAIN + CHALLENGE])
        for case, run in zip(TRAIN + CHALLENGE, runs):
            self.assertEqual(run["prediction"], measure(fixture(*case))[0], case)

    def test_deep_counterexample_replay(self):
        deep, = query([["deep"]])
        starts = [fixture(*c) for c in CHALLENGE]
        routes = [(1, "AGUHUHD" + "BA" * n + "G", (1, 3, 5)) for n in range(12)]
        routes.append((2, "RAGUHUHXUHXUHUHDBAGXUHDBLR" + "AB" * 15 + "AG", range(1, 6)))
        for at, route, sizes in routes:
            for delta, matched, kind in product(sizes, range(2), range(3)):
                starts.append(start_state(at, route, kind, delta, matched))
        labels = {(1, 1): 0, (0, 0): 1, (0, 1): 2}
        targets = [labels[probe(s, 3)[1], probe(s, 27)[1]] for s in starts]
        self.assertEqual((deep["checked"], deep["added"]), (len(starts), 4))
        self.assertEqual([r["case"] for r in deep["revisions"]], [1, 39, 93, 241])
        self.assertEqual(deep["revisions"][:1], self.corrected["revisions"])

        # Locate each first disagreement from the independent physics. Only
        # then add its measurements and search all plans again from scratch.
        rows = [measure(fixture(*case)) for case in TRAIN]
        for witness in deep["revisions"]:
            model = exhaustive(rows)["model"]
            i = next(i for i, s in enumerate(starts) if replay(model, s)[2] != targets[i])
            ops, bits, prediction = replay(model, starts[i])
            stages = [(-1, -1), (bits[0], -1), (bits[0], bits[-1] if len(bits) == 2 else 0)]
            steps = sum(r[1] for r in query([["cpu", model, x, y] for x, y in stages]))
            self.assertEqual(witness, dict(case=i+1, model=model, ops=ops, bits=bits,
                                           cost=sum(2 + op % 4 for op in ops), steps=steps,
                                           prediction=prediction, observed=targets[i]))
            rows.append(measure(starts[i]))
        expected = exhaustive(rows)
        self.assertEqual({k: deep[k] for k in expected}, expected)
        self.assertEqual([replay(expected["model"], s)[2] for s in starts], targets)

    def test_transfer(self):
        models = {"learned": self.initial["model"],
                  "targeted_correction": self.corrected["model"], **BASELINES}
        states = {fixture(*case) for case in HELD_OUT}
        targets = {s: measure(s)[0] for s in states}
        self.assertEqual((len(HELD_OUT), len(states)), (198, 20))
        for name, model in models.items():
            runs = query([["run", model, *case] for case in HELD_OUT])
            all_cases, unique = Counter(), {}
            steps_by_bits = {}
            errors = []
            for case, run in zip(HELD_OUT, runs):
                start = fixture(*case)
                ops, bits, prediction = replay(model, start)
                cost = sum(2 + op % 4 for op in ops)
                # No world labels or diagnostics may cross this interface.
                self.assertEqual(set(run), {"ops", "bits", "prediction", "cost", "steps"})
                self.assertEqual((run["ops"], run["bits"], run["prediction"], run["cost"]),
                                 (ops, bits, prediction, cost), (name, case))
                self.assertIs(type(run["steps"]), int)
                self.assertGreater(run["steps"], 0)
                self.assertEqual(steps_by_bits.setdefault(tuple(bits), run["steps"]), run["steps"])
                # Changing objects after success costs a lower and release.
                actions = cost + (2 if len(bits) == 2 and bits[0] else 0)
                correct = prediction == targets[start]
                if not correct:
                    errors.append(case)
                trial = Counter(correct=int(correct), unknown=int(prediction < 0),
                                cost=cost, probes=len(bits), actions=actions)
                all_cases.update(trial)
                unique[start] = trial
            distinct = Counter()
            for counts in unique.values():
                distinct.update(counts)
            print(f"Sense {name} across 198 runs {dict(all_cases)} "
                  f"and 20 distinct starts {dict(distinct)}", flush=True)
            if name == "learned":
                # At station two the original can still be too tiring after
                # a successful reference lift. Keep this negative result.
                self.assertEqual(errors, list(product([2], [0], [2, 4, 5], range(2))))
                self.assertEqual(distinct["correct"], 19)
            elif name == "targeted_correction":
                # One rest before the reference is insufficient after the
                # heaviest failed retry. The old error moved to a new state.
                self.assertEqual(errors, [(2, 2, 5, 0)])
                self.assertEqual(distinct["correct"], 19)
            elif name == "retry":
                self.assertEqual((all_cases["correct"], all_cases["unknown"]), (66, 132))
            else:
                self.assertEqual(errors, [])

    def test_invalid_worlds(self):
        bad = [[0, 0, 1, 0], [13, 0, 1, 0], [1, -1, 1, 0], [1, 3, 1, 0],
               [1, 1, 0, 0], [1, 1, 6, 0], [1, 1, 1, 2], ["1", 0, 2, 0]]
        for prefix in (["measure"], ["run", BASELINES["retry"]]):
            self.assertEqual(query([prefix + args for args in bad]), [None] * len(bad))


if __name__ == "__main__":
    unittest.main()
