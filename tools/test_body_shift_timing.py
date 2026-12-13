"""Check when a strength test can pay its way by moving real cargo.

The timing driver gets only past work, the old limit and the eight jobs.
Use separate native adaptation traces to price each possible test outcome.
"""
from fractions import Fraction
import json
from math import ceil, prod
from pathlib import Path
import random
import subprocess
import sys
import tempfile
import unittest

if __package__:
    from .test_body_timing import SLOTS, gain, job, lifts
else:
    from test_body_timing import SLOTS, gain, job, lifts


CHECK = Path(sys.argv.pop(1)).resolve() if __name__ == "__main__" and len(sys.argv) > 1 else None
ADAPT = Path(sys.argv.pop(1)).resolve() if CHECK and len(sys.argv) > 1 else None
LIMITS = range(1, 12)


def query(executable, rows, *args):
    lines = "".join(json.dumps(row, separators=(",", ":")) + "\n" for row in rows)
    with tempfile.TemporaryDirectory() as root:
        data = subprocess.check_output([executable, *args], input=lines, cwd=root,
                                       text=True, timeout=180)
        if list(Path(root).iterdir()):
            raise AssertionError("Timing experiment wrote to its temporary profile")
    results = list(map(json.loads, data.splitlines()))
    if len(results) != len(rows):
        raise AssertionError(f"Expected {len(rows)} replies, got {len(results)}")
    return results


def cargo_cost(trials, new, remaining):
    # Skip the redundant retest of the known safe load. Count every other
    # attempt, even a successful calibration lift too large for this order.
    for trial in trials[1:]:
        if trial["outcome"] == "lifted" and trial["load"] <= remaining:
            remaining -= trial["load"]
    return len(trials) - 1 + lifts(new, remaining)


def practice_rate(records):
    # A negative result rules out earlier changes only. Accumulate exact
    # likelihoods so long, conflicting histories retain all their evidence.
    weights = {}
    for k in range(33):
        p = Fraction(k, 32)
        weights[p] = prod(p * r / 8 if r > 0 else 1 - p * abs(r) / 8 for r in records)
    mean = sum(p * w for p, w in weights.items()) / sum(weights.values())
    return int(1000 * mean + Fraction(1, 2))


def cargo_rule(history, old, audits, rate=1000, following=0):
    # Compare with never checking. The current job includes the check itself,
    # while subsequent jobs use the new limit on the entire shipment.
    count = 12 - old
    # Rounding the unconditional cost up induces a slightly lower effective
    # probability of a gain. The legacy cargo policy uses probability one.
    scale = 8 * count
    frequency = Fraction(scale, ceil(Fraction(scale * 1000, rate)))
    future_gain = Fraction(sum(gain(old, t) for t in history), count * len(history))
    current = {}
    for total in range(old + 1, 49):
        cost = sum(cargo_cost(audits[old, new], new, total) for new in range(old + 1, 13))
        current[total] = lifts(old, total) - Fraction(cost, count)

    def savings(i, total):
        if total <= old:
            return Fraction(0)
        p = frequency * Fraction(i + 1, 8)
        # Before the gain the first probe fails and costs exactly one attempt.
        # A return shift adds expected savings, never extra check slots.
        return p * (current[total] + (7 - i + following) * future_gain) - (1 - p)

    future = [Fraction(0)] * 9
    for i in reversed(SLOTS):
        future[i] = sum(max(savings(i, t), future[i + 1]) for t in history) / len(history)

    def choose(jobs):
        for i, total in enumerate(jobs):
            benefit = savings(i, total)
            if benefit > 0 and benefit >= future[i + 1]:
                return i
        return 8
    return choose


def score(requests, changes, slots, audits, cargo):
    # Count attempts in chronological order. A premature check spends the
    # only opportunity, so later work still uses the original estimate.
    excess = detected = 0
    for (_, old, jobs), (change, new), slot in zip(requests, changes, slots):
        estimate = old
        for i, total in enumerate(jobs):
            actual = old if i < change else new
            attempts = lifts(estimate, total)
            if i == slot:
                trials = audits[old, actual]
                detected += actual > old
                estimate = actual
                attempts = (cargo_cost(trials, actual, total) if cargo
                            else len(trials) + lifts(actual, total))
            excess += attempts - lifts(actual, total)
    return excess, detected


@unittest.skipUnless(CHECK and ADAPT, "supply bodytimingcheck and bodyadaptcheck")
class BodyShiftTiming(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        pairs = [(old, new) for old in LIMITS for new in range(old, 13)]
        runs = query(ADAPT, [(old, new, 5) for old, new in pairs])
        cls.audits = {(run["old"], run["updated"]): run["trials"] for run in runs}
        for old, new in pairs:
            trials = cls.audits[old, new]
            if [t["load"] for t in trials[:2]] != [old, old + 1]:
                raise AssertionError("Expected a two-sided boundary check")
            if old == new and len(trials) != 2:
                raise AssertionError("Unexpected cost for an unchanged body")

    def decisions(self, requests, mode):
        slots = query(CHECK, requests, mode)
        for slot in slots:
            self.assertIs(type(slot), int)
            self.assertIn(slot, range(9))
        return slots

    def test_cargo_against_separate_checks(self):
        for workload in ("uniform", "small"):
            # Match the original net-policy evaluation schedules exactly.
            train = random.Random(858319)
            history = tuple(job(train, workload) for _ in range(96))
            rules = {old: cargo_rule(history, old, self.audits) for old in LIMITS}
            rng = random.Random(493117)
            requests, changes = [], []
            for _ in range(3072):
                old = rng.randint(1, 11)
                new = rng.randint(old + 1, 12)
                changes.append((rng.choice(SLOTS), new))
                requests.append((history, old, [job(rng, workload) for _ in SLOTS]))
            cargo = self.decisions(requests, "cargo")
            for slot, (_, old, jobs) in zip(cargo, requests):
                self.assertEqual(slot, rules[old](jobs), (workload, old, jobs))
            separate = self.decisions(requests, "net")
            cost, found = score(requests, changes, cargo, self.audits, True)
            prior, previous = score(requests, changes, separate, self.audits, False)
            print(f"Body shift over {len(requests)} {workload} streams, "
                  f"cargo {cost} excess attempts and {found} gains detected, "
                  f"separate checks {prior} excess attempts and {previous} gains detected",
                  flush=True)
            self.assertLess(cost, prior)
            self.assertGreater(found, previous)

    def test_boundaries_and_ties(self):
        # From 11 to 12, a twelve-unit shipment pays for both trials but
        # saves nothing on its own. With repeated jobs, slots 3 and 4 tie.
        requests = [([12], 11, [12] * 8),
                    ([12], 11, [11] * 7 + [12]),
                    ([48] * 96, 1, [1] * 8),
                    ([1], 1, [48] + [1] * 7),
                    ([48] * 96, 1, [48] + [1] * 7),
                    ([48] * 96, 1, [48] * 8)]
        expected = [cargo_rule(h, old, self.audits)(jobs) for h, old, jobs in requests]
        self.assertEqual(expected[:4], [3, 8, 8, 0])
        self.assertEqual(self.decisions(requests, "cargo"), expected)

    def test_future_job_sizes_cannot_move_a_committed_check(self):
        rng = random.Random(618205)
        pairs = []
        for n in (3, 7, 29):
            history = [job(rng, "uniform") for _ in range(n)]
            for old in LIMITS:
                jobs = [job(rng, "uniform") for _ in SLOTS]
                slot = cargo_rule(history, old, self.audits)(jobs)
                if slot < 7:
                    changed = jobs[:slot + 1] + [49 - t for t in jobs[slot + 1:]]
                    pairs.extend([((history, old, sizes), slot) for sizes in (jobs, changed)])
        self.assertTrue(pairs)
        self.assertEqual(self.decisions([row for row, _ in pairs], "cargo"),
                         [slot for _, slot in pairs])

    def test_reject_invalid_inputs_even_after_an_early_decision(self):
        invalid = [-1, 0, 49, "3", 1.5, [], None]
        cases = [([t], 1, [48] * 8) for t in invalid]
        cases += [([1], 1, [48] * 7 + [t]) for t in invalid]
        cases += [([1], old, [48] * 8) for old in (0, 12, "1", 1.5, [], None)]
        cases += [([], 1, [48] * 8), ([1] * 97, 1, [48] * 8), ([1], 1, [48] * 7)]
        self.assertEqual(query(CHECK, cases, "cargo"), [None] * len(cases))

    def test_practice_distinguishes_early_and_late_negative_results(self):
        records = [[-1], [-8], [1], [8], [-4], [-5], [-8] * 48 + [8] * 48,
                   [8] * 48 + [-8] * 48]
        # At 420 per mille the rounded cost reduces the effective chance
        # to 8/20. The best check then breaks even, so Pi should abstain.
        rows = [([12], 11, [12] * 8, r) for r in records]
        self.assertEqual(query(CHECK, rows, "practice"),
                         [[488, 3], [323, 8], [677, 3], [677, 3], [441, 3],
                          [420, 8], [500, 3], [500, 3]])

    def test_learned_timing_matches_exact_probabilities(self):
        rng = random.Random(47129)
        rows = [([48] * 96, 1, [48] * 8, [r] * 96) for r in (-8, 8)]
        for n in (1, 7, 29, 96):
            for old in LIMITS:
                history = [job(rng, "uniform") for _ in range(n)]
                jobs = [job(rng, "uniform") for _ in SLOTS]
                times = [rng.randint(1, 8) for _ in range(n)]
                for chance in (0, 0.3, 1):
                    evidence = [j if rng.random() < chance * j / 8 else -j for j in times]
                    rows.append((history, old, jobs, evidence))
        results = query(CHECK, rows, "practice")
        self.assertEqual(results[:2], [[2, 8], [998, 3]])
        for result, (history, old, jobs, records) in zip(results, rows):
            rate = practice_rate(records)
            slot = cargo_rule(history, old, self.audits, rate)(jobs)
            self.assertEqual(result, [rate, slot], (old, records, jobs))

    def test_reject_malformed_practice_records(self):
        invalid = [None, "1", 2, [], [1] * 97, [0], [-9], [9], [-1, 0], [8] * 95 + [-9],
                   ["1"], [1.5], [None], [[1]]]
        row = ([48], 1, [48] * 8)
        cases = [(*row, records) for records in invalid] + [row, (*row, [1], [2])]
        self.assertEqual(query(CHECK, cases, "practice"), [None] * len(cases))
        self.assertEqual(query(CHECK, cases, "return"), [None] * len(cases))

    def test_return_assignments_after_independent_practice(self):
        from benchmark_body_practice import schedule

        # Replicate the benchmark's draws only. Reconstruct the training
        # readings, posterior and decisions independently of native chat.
        rows, expected = [], []
        for percentage in (5, 45, 85):
            for old in range(2, 12):
                seed = 774839 + old * 3
                work, train, test = (random.Random(seed + k) for k in range(3))
                history = [work.randint(1, 48) for _ in range(48)]
                assign = cargo_rule(history, old, self.audits)
                records = []
                for _ in range(96):
                    _, _, when, new, _, jobs = schedule(train, old, percentage, history)
                    slot = assign(jobs)
                    if slot < 8:
                        # Earlier loss cancels execution, not assignment.
                        j = slot + 1
                        records.append(j if new > old and when <= j else -j)
                self.assertTrue(records)
                rate = practice_rate(records)
                decide = cargo_rule(history, old, self.audits, rate, following=8)
                for _ in range(96):
                    jobs = schedule(test, old, percentage, history)[-1]
                    rows.append((history, old, jobs, records))
                    expected.append([rate, decide(jobs)])
        self.assertEqual(len(rows), 2880)
        for row, actual, target in zip(rows, query(CHECK, rows, "return"), expected):
            self.assertEqual(actual, target, row)

    def test_return_last_job_and_extreme_check_costs(self):
        # At maximum history length and the lowest lifting limit, the two
        # smallest rates straddle the break-even point for heavy orders.
        rows = [([48] * 48, 1, [48] * 8, records)
                for records in ([-8] * 96, [-8] * 80, [8] * 96)]
        rows += [([12], 11, [11] * 7 + [12], [-5]),
                 ([12], 11, [11] * 8, [8]),
                 ([1], 11, [11] * 7 + [12], [-5])]
        expected = []
        for history, old, jobs, records in rows:
            rate = practice_rate(records)
            decide = cargo_rule(history, old, self.audits, rate, following=8)
            expected.append([rate, decide(jobs)])
        self.assertEqual(expected, [[2, 8], [3, 7], [998, 7], [420, 7], [677, 8], [420, 8]])
        self.assertEqual(query(CHECK, rows, "return"), expected)

    def test_return_rejects_invalid_or_future_work(self):
        cases = [(h, 1, [48] * 8, [1]) for h in ([], [1] * 49, [0], [49], [1.5])]
        cases += [([1], old, [48] * 8, [1]) for old in (0, 12, "1", 1.5)]
        # No second-shift orders, even if all of them are valid.
        cases += [([1], 1, jobs, [1]) for jobs in ([48] * 7, [48] * 16, [48] * 7 + [0])]
        self.assertEqual(query(CHECK, cases, "return"), [None] * len(cases))


if __name__ == "__main__":
    unittest.main()
