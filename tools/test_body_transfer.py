"""Grade native calibration and transfer. Run with the bodycheck executable."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


CHECK = Path(sys.argv.pop(1)).resolve() if __name__ == "__main__" else None
LOADS = range(1, 13)


@unittest.skipUnless(CHECK, "supply the native bodycheck executable")
class BodyTransfer(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.runs = {}
        for strength in LOADS:
            # Each process starts without a profile or access to earlier trials.
            with tempfile.TemporaryDirectory() as root:
                data = subprocess.check_output([CHECK, str(strength)], cwd=root,
                                               stdin=subprocess.DEVNULL, timeout=30)
                cls.runs[strength] = json.loads(data)

    def episode(self, attempt, strength):
        for field in ("load", "at", "steps"):
            self.assertIs(type(attempt[field]), int)
        self.assertIn(attempt["load"], LOADS)
        self.assertIn(attempt["at"], LOADS)
        # A fresh attempt needs at least at-1 strides plus reach, grip and
        # lift. The watchdog allows at most 24 actions of 32 vCPU steps.
        self.assertGreaterEqual(attempt["steps"], attempt["at"] + 2)
        self.assertLessEqual(attempt["steps"], 24 * 32)
        self.assertEqual(attempt["result"], "lifted" if attempt["load"] <= strength else "overload")
        return attempt["load"], attempt["at"]

    def test_calibration_uses_only_prior_outcomes(self):
        decisions = {}
        for strength, run in self.runs.items():
            with self.subTest(strength=strength):
                # Enumerate every model compatible with the observed results,
                # independently of the learner's representation and probe rule.
                possible = set(range(13))
                history = ()
                self.assertLessEqual(len(run["episodes"]), 4)
                for attempt in run["episodes"]:
                    load, at = self.episode(attempt, strength)
                    choice = decisions.setdefault(history, (load, at))
                    self.assertEqual(choice, (load, at), "decision varies before feedback differs")
                    self.assertEqual(attempt["before"], [min(possible), max(possible)])
                    success = attempt["result"] == "lifted"
                    remaining = {s for s in possible if (load <= s) == success}
                    self.assertLess(len(remaining), len(possible), "redundant calibration")
                    self.assertIn(strength, remaining)
                    self.assertEqual(attempt["after"], [min(remaining), max(remaining)])
                    history += ((load, at, success),)
                    possible = remaining
                self.assertEqual(possible, {strength})

    def test_motion_work_before_feedback_is_independent_of_hidden_parameters(self):
        # Fresh worlds at the same station present the same signals up to
        # the lift, the last action in a trial. Work must agree too.
        steps = {}
        for run in self.runs.values():
            for trial in run["episodes"] + run["tests"]:
                expected = steps.setdefault(trial["at"], trial["steps"])
                self.assertEqual(trial["steps"], expected)

    def test_predictions_transfer_to_new_worlds(self):
        total = unseen = 0
        for strength, run in self.runs.items():
            with self.subTest(strength=strength):
                training = {(a["load"], a["at"]) for a in run["episodes"]}
                tried = {load for load, _ in training}
                predictions = run["predictions"]
                self.assertTrue(all(type(p) is int for p in predictions))
                self.assertEqual(predictions, [int(load <= strength) for load in LOADS])
                checked = set()
                for attempt in run["tests"]:
                    load, at = self.episode(attempt, strength)
                    self.assertNotIn((load, at), training | checked)
                    self.assertEqual(predictions[load - 1], int(attempt["result"] == "lifted"))
                    checked.add((load, at))
                self.assertEqual({load for load, _ in checked}, set(LOADS))
                unseen += len(set(LOADS) - tried)
                # Include both visually guided starts and starts beyond visual range.
                self.assertEqual({at <= 4 for _, at in checked}, {False, True})
                total += len(checked)
        print(f"Body transfer across {len(self.runs)} strengths and {total} new worlds "
              f"including {unseen} untried loads within their respective bodies", flush=True)

    def test_calibration_cost_against_ascending_search(self):
        # Both strategies begin with capacities 0..12 possible. Ascending
        # trials stop at the first failure or a successful maximum lift.
        costs = [(min(s + 1, max(LOADS)), len(run["episodes"])) for s, run in self.runs.items()]
        baseline, active = map(sum, zip(*costs))
        self.assertLess(active, baseline)
        print(f"Calibration attempts across all strengths, ascending {baseline}, active {active}. "
              f"Active wins on {sum(a < b for b, a in costs)} of {len(costs)} strengths.", flush=True)


if __name__ == "__main__":
    unittest.main()
