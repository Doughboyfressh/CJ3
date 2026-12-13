"""Replay native diagnosis and the next lift on the same simulated body.

Each frozen program faces 180 scenarios crossed with five cargo requests.
These are paired regressions, including repeated post-failure states.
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
    from .test_sense_transfer import fixture, probe
else:
    from test_sense_transfer import fixture, probe


CHECK = Path(sys.argv.pop(1)).resolve() if __name__ == "__main__" and len(sys.argv) > 1 else None
MODELS = {
    "initial": [26, -1, 0, 1, 1, 2, 0],
    "challenge": [2, 25, -1, 1, 2, 0, 0],
    "previous": [27, -1, 0, 1, 1, 2, 0],
    "deep": [3, 25, -1, 1, 2, 0, 0],
    "fixed": [2, 26, -1, 1, 2, 0, 0],
    # A single six-unit reference can separate weakness from both causes
    # that call for the larger cargo. It cannot distinguish those causes.
    "reference_only": [26, -1, -1, 1, 1, 0, 0],
    "rested_reference": [27, -1, -1, 1, 1, 0, 0],
}
# Correct diagnoses, requested loads lifted, cargo units, diagnostic actions,
# total world ticks, guest instructions. Every selected load succeeds here.
EXPECTED = {
    "initial": (875, 600, 2700, 6000, 23050, 14675),
    "challenge": (895, 595, 2685, 5400, 23090, 14695),
    "previous": (900, 600, 2700, 6900, 24000, 14700),
    "deep": (900, 600, 2700, 6300, 24000, 14700),
    "fixed": (900, 600, 2700, 6000, 23700, 14700),
    "reference_only": (600, 600, 2700, 3600, 21300, 14400),
    "rested_reference": (600, 600, 2700, 4500, 22200, 14400),
}
# Episodes checked, corrected diagnoses, changed choices, check actions, total ticks.
VERIFIED = {
    "initial": (625, 25, 0, 6300, 30000),
    "challenge": (600, 5, 5, 6590, 29690),
    "previous": (0, 0, 0, 0, 24000),
    "deep": (0, 0, 0, 0, 24000),
    "fixed": (600, 0, 0, 6600, 30300),
    "reference_only": (300, 0, 0, 3000, 24300),
    "rested_reference": (0, 0, 0, 0, 22200),
}
LABELS = {(1, 1): 0, (0, 0): 1, (0, 1): 2}
SCENARIOS = list(product(range(1, 13), range(3), range(1, 6)))
TASKS = [[*case, size] for case in SCENARIOS for size in range(2, 7)]


def query(rows):
    lines = "".join(json.dumps(row) + "\n" for row in rows)
    with tempfile.TemporaryDirectory() as root:
        out = subprocess.check_output([CHECK], input=lines, text=True, cwd=root, timeout=90)
        if list(Path(root).iterdir()):
            raise AssertionError("Episode checker wrote to the temporary profile")
    runs = list(map(json.loads, out.splitlines()))
    if len(runs) != len(rows):
        raise AssertionError(f"Expected {len(rows)} replies, got {len(runs)}")
    return runs


def replay(model, at, kind, delta, requested, mode=None):
    state = fixture(at, kind, delta, 0)
    # Walk, reach, optional rest, grip, lift/lower twice, then fail.
    elapsed = at + int(at >= 3) + 6
    ops = [model[0]]
    state, x = probe(state, ops[0])
    bits = [x]
    actions = 2 + ops[0] % 4
    second = model[1 + x]
    y = 0
    if second >= 0:
        # A raised object must be lowered and released before the next grip.
        actions += 2 * x + 2 + second % 4
        state, y = probe(state, second)
        ops.append(second)
        bits.append(y)
    prediction = model[3 + 2 * x + y]
    # Guest dispatch for first probe, follow-up or stop, then the leaf.
    steps = 3 + 6 + 7 + y
    report = dict(ops=ops, bits=bits, prediction=prediction, steps=steps, actions=actions)
    tick = elapsed + actions
    raised = bits[-1]
    if mode == "verify" and prediction != 0 and all(op % 4 != 3 for op in ops):
        # Both checks are paid for on the continuing body. The second check
        # inherits the first one's effort and any need to lower and release.
        state, first = probe(state, 3)
        state, second = probe(state, 27)
        cost = 2 * raised + 5 + 2 * first + 5
        report.update(checks=[first, second], check_actions=cost, observed=LABELS[first, second])
        tick += cost
        raised = second
    choice = requested if report.get("observed", prediction) in (0, 2) else 1
    _, lifted = probe(state, 4 * choice + 3)
    report.update(tick=tick + 2 * raised + 3 + 2, choice=choice, lifted=lifted)
    return report


@unittest.skipUnless(CHECK, "supply the native episodecheck executable")
class EpisodeTransfer(unittest.TestCase):
    def verified(self, rows):
        runs = query(rows)
        for row, run in zip(rows, runs):
            # Exact public fields and integer types, including 0/1 vs booleans.
            expected = replay(*row)
            self.assertEqual(json.dumps(run, sort_keys=True), json.dumps(expected, sort_keys=True), row)
        return runs

    def test_frozen_programs_on_the_same_tasks(self):
        starts = {case: fixture(*case, 0) for case in SCENARIOS}
        self.assertEqual(len(set(starts.values())), 33)
        # Grade independent rested copies before the first intervention.
        for case, start in starts.items():
            pair = probe(start, 3)[1], probe(start, 27)[1]
            self.assertEqual(LABELS[pair], case[1])
        choices = {}
        for name, model in MODELS.items():
            rows = [[model, *task] for task in TASKS]
            runs = self.verified(rows)
            choices[name] = [run["choice"] for run in runs]
            totals, decisions = Counter(), {}
            for row, run in zip(rows, runs):
                _, _, kind, _, size = row
                # Changing the hidden cause or station cannot change a decision
                # made from the same readings and requested cargo.
                key = tuple(run["bits"]), size
                decision = run["ops"], run["steps"], run["prediction"], run["choice"]
                self.assertEqual(decisions.setdefault(key, decision), decision, row)
                self.assertEqual(run["lifted"], 1, row)
                totals.update(correct=run["prediction"] == kind, requested=run["choice"] == size,
                              cargo=run["choice"], actions=run["actions"], ticks=run["tick"],
                              steps=run["steps"])
            self.assertEqual(tuple(totals[k] for k in (
                "correct", "requested", "cargo", "actions", "ticks", "steps")), EXPECTED[name])
            print(f"Episode {name} on {len(rows)} tasks {dict(totals)}", flush=True)
        for name in ("initial", "previous", "fixed", "reference_only", "rested_reference"):
            self.assertEqual(choices[name], choices["deep"])
        differences = [task for task, early, late in zip(TASKS, choices["challenge"], choices["deep"])
                       if early != late]
        self.assertEqual(differences, [[2, 2, 5, size] for size in range(2, 7)])

    def test_verification_cost_and_effect(self):
        for name, model in MODELS.items():
            rows = [[model, *task, "verify"] for task in TASKS]
            totals = Counter()
            for (_, kind, _, size), run in zip(TASKS, self.verified(rows)):
                prediction = run["prediction"]
                if "checks" in run:
                    self.assertEqual(run["observed"], kind)
                    totals.update(checked=1, corrected=prediction != kind,
                                  check_actions=run["check_actions"])
                original = size if prediction in (0, 2) else 1
                self.assertEqual(run["choice"], 1 if kind == 1 else size)
                self.assertEqual(run["lifted"], 1)
                totals.update(changed=original != run["choice"], ticks=run["tick"])
            self.assertEqual(tuple(totals[k] for k in (
                "checked", "corrected", "changed", "check_actions", "ticks")), VERIFIED[name])
            print(f"Episode {name} with verification {dict(totals)}", flush=True)

    def test_same_readings_different_prediction_changes_the_lift(self):
        # Keep every probe fixed. Replace the weakness leaf with a mistaken
        # heavier-crate prediction. The final lift must now sometimes fail.
        deep = MODELS["deep"]
        mistaken = deep.copy()
        mistaken[3] = 2
        for size in range(2, 7):
            rows = [[model, 2, 1, delta, size] for delta in range(1, 6)
                    for model in (deep, mistaken)]
            runs = self.verified(rows)
            for good, bad in zip(runs[::2], runs[1::2]):
                for key in ("ops", "bits", "steps", "actions", "tick"):
                    self.assertEqual(good[key], bad[key])
                self.assertEqual((good["choice"], good["lifted"], bad["choice"]), (1, 1, size))
            self.assertEqual([r["lifted"] for r in runs[1::2]],
                             [int(size <= 6 - d) for d in range(1, 6)])

    def test_same_failed_retry_cannot_reveal_the_cause(self):
        # The two hidden changes give an identical failed retry. A deliberately
        # overconfident rule picks six in both cases, with different outcomes.
        for label, choices, lifted in [(2, [6, 6], [0, 1]), (-1, [1, 1], [1, 1])]:
            model = [3, -1, -1, label, label, 0, 0]
            runs = self.verified([[model, 1, kind, 3, 6] for kind in (1, 2)])
            self.assertEqual([r["bits"] for r in runs], [[0], [0]])
            self.assertEqual([r["choice"] for r in runs], choices)
            self.assertEqual([r["lifted"] for r in runs], lifted)

    def test_invalid_requests(self):
        model = MODELS["deep"]
        bad = [None, [], [model, 1, 0, 1], [model, 1, 0, 1, 6, 0],
               [model[:-1], 1, 0, 1, 6], [[28, *model[1:]], 1, 0, 1, 6]]
        for i, values in enumerate(((0, 13), (-1, 3), (0, 6), (1, 7)), 1):
            for value in (*values, "2", 2.5, None):
                row = [model, 1, 0, 1, 6]
                row[i] = value
                bad.append(row)
        self.assertEqual(query(bad), [None] * len(bad))


if __name__ == "__main__":
    unittest.main()
