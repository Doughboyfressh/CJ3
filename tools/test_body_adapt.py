"""Audit a silent strength change using native trials and an independent grader."""
from functools import lru_cache
from itertools import product
import json
from pathlib import Path
import random
import subprocess
import sys
import tempfile
import unittest


CHECK = Path(sys.argv.pop(1)).resolve() if __name__ == "__main__" and len(sys.argv) > 1 else None
LOADS = range(1, 13)
SEEDS = (129113, 936252)


def split(possible, load):
    return (tuple(s for s in possible if s < load),
            tuple(s for s in possible if s >= load))


def cost(possible, load):
    # Sum the path costs over equally likely strengths. Every candidate
    # pays one trial, with one additional charge on the overload branch.
    failed, lifted = split(possible, load)
    return len(possible) + len(failed) + optimum(failed) + optimum(lifted)


@lru_cache(None)
def optimum(possible):
    if len(possible) == 1:
        return 0
    return min(cost(possible, load) for load in possible[1:])


def midpoint(lo, hi, strength):
    while lo < hi:
        load = (lo + hi + 1) // 2
        yield load > strength
        if load > strength:
            hi = load - 1
        else:
            lo = load


@unittest.skipUnless(CHECK, "supply the native bodyadaptcheck executable")
class BodyAdapt(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.runs = {}
        for seed in SEEDS:
            cases = list(product(LOADS, LOADS, [seed]))
            random.Random(seed).shuffle(cases)
            requests = "".join(json.dumps(case, separators=(",", ":")) + "\n" for case in cases)
            with tempfile.TemporaryDirectory() as root:
                data = subprocess.check_output([CHECK], input=requests, text=True, cwd=root, timeout=180)
            results = data.splitlines()
            if len(results) != len(cases):
                raise AssertionError(f"expected {len(cases)} experiments, received {len(results)}")
            cls.runs.update(zip(cases, map(json.loads, results)))

    def episode(self, trial, strength):
        for key in ("at", "load", "steps", "fresh"):
            self.assertIs(type(trial[key]), int)
        self.assertIn(trial["at"], LOADS)
        self.assertIn(trial["load"], LOADS)
        self.assertEqual(trial["fresh"], 1)
        self.assertGreaterEqual(trial["steps"], trial["at"] + 2)
        self.assertLessEqual(trial["steps"], 24 * 32)
        self.assertEqual(trial["outcome"], "lifted" if trial["load"] <= strength else "overload")

    def test_checks_confirmation_and_cost_of_each_search_decision(self):
        for (old, new, seed), run in self.runs.items():
            with self.subTest(old=old, new=new, seed=seed):
                self.assertIs(type(run["old"]), int)
                self.assertEqual(run["old"], old)
                trials = run["trials"]
                self.assertLessEqual(len(trials), 7)
                for trial in trials:
                    self.episode(trial, new)
                # Check the successful boundary, then the first failure if
                # the boundary still holds. A change needs a separate retest.
                checks = [old]
                if new >= old and old < max(LOADS):
                    checks.append(old + 1)
                for i, load in enumerate(checks):
                    self.assertEqual((trials[i]["phase"], trials[i]["load"]), ("check", load))
                    self.assertIs(type(trials[i]["expected"]), int)
                    self.assertEqual(trials[i]["expected"], int(load <= old))
                if old == new:
                    self.assertEqual(len(trials), len(checks))
                    continue
                confirm = trials[len(checks)]
                self.assertEqual((confirm["phase"], confirm["load"]), ("confirm", checks[-1]))
                self.assertIsNone(confirm["expected"])
                self.assertNotEqual(confirm["at"], trials[len(checks) - 1]["at"])
                possible = tuple(range(old) if new < old else range(old + 1, 13))
                for trial in trials[len(checks) + 1:]:
                    self.assertEqual(trial["phase"], "search")
                    self.assertIsNone(trial["expected"])
                    self.assertIn(trial["load"], possible[1:])
                    self.assertEqual(cost(possible, trial["load"]), optimum(possible))
                    possible = split(possible, trial["load"])[trial["outcome"] == "lifted"]
                self.assertEqual(possible, (new,))

    def test_same_observations_produce_same_decisions(self):
        actions, stations, work = {}, {}, {}
        for (old, new, seed), run in self.runs.items():
            with self.subTest(old=old, new=new, seed=seed):
                evidence = ()
                for trial in run["trials"]:
                    decision = trial["phase"], trial["load"], trial["expected"]
                    self.assertEqual(actions.setdefault((old, evidence), decision), decision)
                    key = old, seed, evidence
                    self.assertEqual(stations.setdefault(key, trial["at"]), trial["at"])
                    evidence += ((trial["load"], trial["outcome"]),)
                for trial in run["trials"] + run["tests"]:
                    self.assertEqual(work.setdefault(trial["at"], trial["steps"]), trial["steps"])
        self.assertTrue(any(stations[old, SEEDS[0], ()] != stations[old, SEEDS[1], ()] for old in LOADS))

    def test_predictions_on_fresh_stations_against_frozen_limit(self):
        frozen = false_changes = total = 0
        for (old, new, seed), run in self.runs.items():
            with self.subTest(old=old, new=new, seed=seed):
                self.assertIs(type(run["updated"]), int)
                self.assertEqual(run["updated"], new)
                false_changes += old == new and old != run["updated"]
                training = {(t["load"], t["at"]) for t in run["trials"]}
                self.assertEqual(len(run["predictions"]), len(LOADS))
                self.assertEqual(len(run["tests"]), len(LOADS))
                for load, test, prediction in zip(LOADS, run["tests"], run["predictions"]):
                    self.episode(test, new)
                    self.assertEqual(test["load"], load)
                    self.assertEqual(test["phase"], "test")
                    self.assertEqual(test["expected"], prediction)
                    self.assertNotIn((load, test["at"]), training)
                    lifted = test["outcome"] == "lifted"
                    self.assertIs(type(prediction), int)
                    self.assertEqual(prediction, int(lifted))
                    frozen += (load <= old) != lifted
                    total += 1
        self.assertGreater(frozen, 0)
        self.assertEqual(false_changes, 0)
        print(f"Body adaptation across {len(self.runs)} runs, {total} predictions, "
              f"{frozen} frozen errors, {false_changes} false changes", flush=True)

    def test_recovery_cost_against_midpoint_after_same_confirmation(self):
        search, baseline, recovery = [], [], []
        for (old, new, seed), run in self.runs.items():
            if old == new or seed != SEEDS[0]:
                continue
            recovery.append(len(run["trials"]))
            search.extend(t["outcome"] == "overload" for t in run["trials"] if t["phase"] == "search")
            lo, hi = (0, old - 1) if new < old else (old + 1, 12)
            baseline.extend(midpoint(lo, hi, new))
        print(f"Body recovery for {len(recovery)} changes took {sum(recovery)} trials, "
              f"at most {max(recovery)} per change. Search alone took {len(search)} trials "
              f"and {sum(search)} overloads vs midpoint {len(baseline)} and {sum(baseline)}.", flush=True)
        self.assertLessEqual(len(search) + sum(search), len(baseline) + sum(baseline))


if __name__ == "__main__":
    unittest.main()
