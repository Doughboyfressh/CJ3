"""Grade causal fatigue recovery without simulator fatigue labels.

The native driver accepts one JSON row per line::

    [mode, old_limit, hidden_limit, change_job, jobs, recovery_records]

``mode`` is ``selective``, ``naive`` or ``always``.  Jobs are numbered from
one and the hidden limit changes immediately before ``change_job``; 99 means
no in-window change.  Each job is a shipment total that may require several
cargo lifts.  Recovery records are rest counts observed in earlier episodes.
A report contains ``final`` and a learner-visible ``trace``.  Trace rows have
only::

    {"job": n, "action": "rest", "estimate": n}
    {"job": n, "action": "lift", "load": n,
     "purpose": "cargo" | "confirm" | "search",
     "outcome": "lifted" | "failed", "estimate": n}

The grader reconstructs the physiology and delivery ledger from the actions;
it does not trust aggregate counters from the implementation.  In particular,
the trace must not expose the simulator's strength, freshness, energy, heat,
fatigue, capacity or detailed failure event to the learner.
"""
from collections import defaultdict
import json
from pathlib import Path
import random
import subprocess
import sys
import tempfile
import unittest


CHECK = Path(sys.argv.pop(1)).resolve() if __name__ == "__main__" and len(sys.argv) > 1 else None
POLICIES = ("selective", "naive", "always")
FORBIDDEN = {
    "actual", "capacity", "change", "energy", "event", "fatigue", "fresh",
    "hidden", "new", "strength", "temperature",
}


def cases():
    """Cover every limit and loss, then add schedules not used by the examples."""
    rows = []
    for old in range(1, 13):
        rows.append((old, old, 99, [min(48, 3 * old)] * 12, [2], "stable"))
        zigzag = [min(48, old * (2 + i % 3)) for i in range(12)]
        rows.append((old, old, 99, zigzag, [2, 1, 2], "stable"))

    # Every ordered loss is exercised at a previously unseen boundary.  The
    # first post-change old-limit cargo makes every loss observable.
    rng = random.Random(986231)
    for old in range(2, 13):
        for new in range(1, old):
            change = rng.choice((2, 4, 7, 10))
            # Match a stable case exactly.  Until an outcome diverges, the
            # policy must therefore emit the same actions in both worlds.
            rows.append((old, new, change, [min(48, 3 * old)] * 12,
                         [2], "loss"))

    # Hold out both the order and the job boundary from the systematic set.
    for _ in range(24):
        old = rng.randint(3, 12)
        new = rng.randint(1, old - 1)
        change = rng.choice((3, 5, 6, 8, 9, 11))
        jobs = [rng.randint(old, 48) for _ in range(12)]
        rows.append((old, new, change, jobs, [1, 2, 2], "loss"))
    return rows


def request(policy, case):
    old, new, change, jobs, records, _ = case
    return [policy, old, new, change, jobs, records]


def observe_attempt(state, load, strength):
    """Replay one fixed-station grip and lift through body_step's equations."""
    energy, heat, fatigue = state
    if energy < 1 or heat >= 45 or fatigue >= 80:
        return state, "failed"
    energy -= 1
    fatigue = min(100, fatigue + 1)
    heat = min(50, heat + 1)

    cost = 2 + 2 * load
    if cost > energy or heat >= 45 or fatigue >= 80:
        return (energy, heat, fatigue), "failed"
    tired = max(0, fatigue - 25)
    depleted = max(0, 50 - energy)
    hot = 5 * max(0, heat - 35)
    capacity = max(0, strength - (max(tired, depleted, hot) + 9) // 10)
    energy -= cost
    heat = min(50, heat + (cost + 2) // 3)
    fatigue = min(100, fatigue + cost + load)
    return (energy, heat, fatigue), "lifted" if load <= capacity else "failed"


def replay(test, req, report):
    """Return independently derived metrics after checking every observation."""
    mode, old, new, change, jobs, records = req
    test.assertIsInstance(report, dict)
    test.assertEqual(report.get("mode"), mode)
    test.assertEqual(report.get("policy"), {"rests": max(records), "samples": len(records)})
    updated = report.get("updated", report.get("final"))
    test.assertIs(type(updated), int)
    test.assertIn(updated, range(1, 13))
    trace = report.get("trace")
    test.assertIsInstance(trace, list)
    test.assertTrue(trace)

    state = (98, 21, 2)  # initial reach at the fixed station
    delivered = defaultdict(int)
    attempts = rests = revisions = 0
    prior_estimate = old
    observations = []
    decisions = []
    prior_job = 1
    for row in trace:
        test.assertIsInstance(row, dict)
        test.assertFalse(FORBIDDEN.intersection(row), row)
        test.assertEqual(set(row) - {"job", "action", "load", "purpose",
                                     "outcome", "estimate"}, set(), row)
        job = row.get("job")
        test.assertIs(type(job), int)
        test.assertIn(job, range(1, len(jobs) + 1))
        test.assertGreaterEqual(job, prior_job)
        prior_job = job
        test.assertIs(type(row.get("estimate")), int)
        test.assertIn(row["estimate"], range(1, 13))
        if row["estimate"] != prior_estimate:
            revisions += 1
            prior_estimate = row["estimate"]

        decision = [row.get("action"), row.get("load"), row.get("purpose")]
        decisions.append((tuple(observations), tuple(decision), row["estimate"]))
        if row.get("action") == "rest":
            test.assertEqual(set(row), {"job", "action", "estimate"})
            energy, heat, fatigue = state
            state = (min(100, energy + 30), max(20, heat - 12), max(0, fatigue - 30))
            observations.append(("rest",))
            rests += 1
            continue

        test.assertEqual(row.get("action"), "lift")
        test.assertEqual(set(row), {"job", "action", "load", "purpose",
                                    "outcome", "estimate"})
        test.assertIn(row["purpose"], ("cargo", "confirm", "search"))
        test.assertIs(type(row["load"]), int)
        test.assertIn(row["load"], range(1, 13))
        strength = old if job < change else new
        state, outcome = observe_attempt(state, row["load"], strength)
        test.assertEqual(row["outcome"], outcome, (req, row, state))
        if row["purpose"] in ("cargo", "confirm"):
            if outcome == "lifted":
                delivered[job] += row["load"]
                test.assertLessEqual(delivered[job], jobs[job - 1], (req, row))
        observations.append(("lift", row["load"], row["purpose"], outcome))
        attempts += 1

    test.assertEqual([delivered[i] for i in range(1, len(jobs) + 1)], jobs, req)
    test.assertEqual(updated, prior_estimate)
    for field, value in (("attempts", attempts), ("rests", rests),
                         ("revisions", revisions), ("completions", len(jobs)),
                         ("delivered", sum(jobs))):
        if field in report:
            test.assertEqual(report[field], value, (field, req))
    return {
        "attempts": attempts,
        "rests": rests,
        "revisions": revisions,
        "completed": len(jobs),
        "decisions": decisions,
    }


@unittest.skipUnless(CHECK, "supply the native bodyfatiguecheck executable")
class BodyFatigue(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cases = cases()
        cls.requests = [request(policy, case) for case in cls.cases for policy in POLICIES]
        lines = "".join(json.dumps(row, separators=(",", ":")) + "\n"
                        for row in cls.requests)
        with tempfile.TemporaryDirectory() as root:
            data = subprocess.check_output([CHECK], cwd=root, input=lines, text=True, timeout=180)
            if list(Path(root).iterdir()):
                raise AssertionError("fatigue experiment wrote to its isolated profile")
        reports = list(map(json.loads, data.splitlines()))
        if len(reports) != len(cls.requests):
            raise AssertionError(f"expected {len(cls.requests)} replies, got {len(reports)}")
        cls.reports = reports

    def evaluated(self):
        return [(req, report, replay(self, req, report))
                for req, report in zip(self.requests, self.reports)]

    def test_selective_recovers_without_false_or_missed_revisions(self):
        for req, report, result in self.evaluated():
            if req[0] != "selective":
                continue
            old, new = req[1:3]
            with self.subTest(old=old, new=new, change=req[3], loads=req[4]):
                self.assertEqual(report.get("updated", report.get("final")), new)
                if old == new:
                    self.assertEqual(result["revisions"], 0)
                else:
                    self.assertGreaterEqual(result["revisions"], 1)

    def test_selective_beats_the_simple_baselines_on_their_failure_modes(self):
        totals = {policy: defaultdict(int) for policy in POLICIES}
        for req, report, result in self.evaluated():
            policy, old, new = req[:3]
            group = "stable" if old == new else "loss"
            totals[policy][f"{group}_rests"] += result["rests"]
            totals[policy][f"{group}_attempts"] += result["attempts"]
            totals[policy][f"{group}_wrong"] += report.get("updated", report.get("final")) != new
            totals[policy][f"{group}_revisions"] += result["revisions"]
        print("Body fatigue causal comparison " + json.dumps(totals, sort_keys=True), flush=True)
        self.assertEqual(totals["selective"]["stable_wrong"], 0)
        self.assertEqual(totals["selective"]["loss_wrong"], 0)
        self.assertLess(totals["selective"]["stable_revisions"],
                        totals["naive"]["stable_revisions"])
        self.assertLess(totals["selective"]["stable_rests"],
                        totals["always"]["stable_rests"])

    def test_same_observable_prefix_always_has_the_same_next_decision(self):
        choices = {}
        compared = 0
        for req, report, result in self.evaluated():
            policy, old, _, _, jobs, records = req
            for evidence, action, estimate in result["decisions"]:
                key = policy, old, tuple(jobs), tuple(records), evidence
                decision = action, estimate
                if key in choices:
                    compared += 1
                    self.assertEqual(choices[key], decision, key)
                else:
                    choices[key] = decision
        self.assertGreater(compared, 100)

    def test_rejects_malformed_requests(self):
        invalid = [None, [], ["selective", 6, 6, 99, [6] * 12],
                   ["oracle", 6, 6, 99, [6] * 12, [2]],
                   ["selective", 0, 6, 99, [6] * 12, [2]],
                   ["selective", 6, 13, 99, [6] * 12, [2]],
                   ["selective", 6, 6, 0, [6] * 12, [2]],
                   ["selective", 6, 6, 99, [], [2]],
                   ["selective", 6, 6, 99, [6] * 17, [2]],
                   ["selective", 6, 6, 99, [6] * 11 + [49], [2]],
                   ["selective", 6, 6, 99, [6] * 12, []],
                   ["selective", 6, 6, 99, [6] * 12, [0]],
                   ["selective", 6, 6, 99, [6] * 12, [4]]]
        lines = "".join(json.dumps(row) + "\n" for row in invalid)
        with tempfile.TemporaryDirectory() as root:
            data = subprocess.check_output([CHECK], cwd=root, input=lines, text=True, timeout=30)
        self.assertEqual(list(map(json.loads, data.splitlines())), [None] * len(invalid))


if __name__ == "__main__":
    unittest.main()
