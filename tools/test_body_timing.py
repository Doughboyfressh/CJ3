"""Check native timing decisions and score a single audit per eight jobs.

The timing-only experiment measures extra production lifts after a silent
increase. The second experiment also charges for all audit attempts, using
measured native trial counts and allowing the policy to skip a check.
"""
from fractions import Fraction
from functools import lru_cache
import json
from pathlib import Path
import random
import subprocess
import sys
import tempfile
import unittest


CHECK = Path(sys.argv.pop(1)).resolve() if __name__ == "__main__" and len(sys.argv) > 1 else None
ADAPT = Path(sys.argv.pop(1)).resolve() if CHECK and len(sys.argv) > 1 else None
SLOTS = range(8)
UNIFORM = tuple(range(1, 49))


def lifts(limit, total):
    return (total + limit - 1) // limit


@lru_cache(None)
def gain(limit, total):
    return sum(lifts(limit, total) - lifts(higher, total) for higher in range(limit + 1, 13))


@lru_cache(None)
def stopping_rule(history, limit):
    # Independently compare the value of checking now with that of waiting.
    # Use exact fractions. The probabilities of the change date and magnitude
    # have constant denominators that cancel out between the alternatives.
    gains = [gain(limit, total) for total in history]
    avg = Fraction(sum(gains), len(gains))
    future = [Fraction(0)] * 9

    def now(i, savings):
        return (i + 1) * (savings + (7 - i) * avg)

    for i in reversed(SLOTS):
        future[i] = sum(max(now(i, savings), future[i + 1]) for savings in gains) / len(gains)
    return lambda jobs: next(i for i, total in enumerate(jobs)
                             if now(i, gain(limit, total)) >= future[i + 1])


def net_rule(history, limit, costs):
    # Work in actual expected lift attempts using exact rational arithmetic.
    count = 12 - limit
    gains = [Fraction(gain(limit, t), count) for t in history]
    avg = sum(gains) / len(history)
    later = [Fraction(0)] * 9
    changed = Fraction(sum(costs[limit, t] for t in range(limit + 1, 13)), count)
    def savings(i, benefit):
        p = Fraction(i + 1, 8)
        return p * (benefit + (7 - i) * avg - changed) - (1 - p) * costs[limit, limit]
    for i in reversed(SLOTS):
        later[i] = sum(max(savings(i, g), later[i + 1]) for g in gains) / len(gains)
    def choose(jobs):
        for i, total in enumerate(jobs):
            score = savings(i, Fraction(gain(limit, total), count))
            if score > 0 and score >= later[i + 1]:
                return i
        return 8
    return choose


def job(rng, workload):
    if workload == "uniform":
        return rng.randint(1, 48)
    return rng.choice([1, 2, 3, 4, 5, 6, rng.randint(20, 48)])


@unittest.skipUnless(CHECK, "supply the native bodytimingcheck executable")
class BodyTiming(unittest.TestCase):
    def query(self, requests, *args):
        lines = "".join(json.dumps(q, separators=(",", ":")) + "\n" for q in requests)
        with tempfile.TemporaryDirectory() as root:
            data = subprocess.check_output([CHECK, *args], input=lines, cwd=root, text=True, timeout=180)
            self.assertEqual(list(Path(root).iterdir()), [])
        choices = list(map(json.loads, data.splitlines()))
        self.assertEqual(len(choices), len(requests))
        return choices

    def decisions(self, requests):
        choices = self.query(requests)
        for (history, limit, jobs), choice in zip(requests, choices):
            self.assertIs(type(choice), int)
            self.assertEqual(choice, stopping_rule(history, limit)(jobs), (history, limit, jobs))
        return choices

    def test_hidden_growth_on_held_out_workloads(self):
        for workload in ("uniform", "small"):
            training = random.Random(701269)
            history = tuple(job(training, workload) for _ in range(96))
            rng = random.Random(761891)
            requests, losses = [], []
            for _ in range(3072):
                old = rng.randint(1, 11)
                new = rng.randint(old + 1, 12)
                change = rng.choice(SLOTS)
                jobs = [job(rng, workload) for _ in SLOTS]
                requests.append((history, old, jobs))
                # No future change information is provided to either policy.
                # A check before the change spends the only available check.
                excess = [lifts(old, t) - lifts(new, t) for t in jobs]
                losses.append([sum(excess[change:i]) if i >= change else sum(excess[change:])
                               for i in SLOTS] + [sum(excess[change:])])
            learned = self.decisions(requests)
            prior = self.decisions([(UNIFORM, old, jobs) for _, old, jobs in requests])
            actual = sum(row[i] for row, i in zip(losses, learned))
            uniform = sum(row[i] for row, i in zip(losses, prior))
            *fixed, never = map(sum, zip(*losses))
            print(f"Body timing over {len(requests)} {workload} streams, excess lifts from "
                  f"history {actual}, uniform prior {uniform}, fixed slots {fixed}, no check {never}",
                  flush=True)
            self.assertLess(actual, min(fixed))
            self.assertLess(min(fixed), never)
            if workload == "small":
                self.assertLess(actual, uniform)

    @unittest.skipUnless(ADAPT, "supply native adaptation trials")
    def test_optional_check_charged_for_real_recalibration(self):
        pairs = [(s, t) for s in range(1, 12) for t in range(s, 13)]
        lines = "".join(json.dumps([s, t, 5]) + "\n" for s, t in pairs)
        with tempfile.TemporaryDirectory() as root:
            data = subprocess.check_output([ADAPT], cwd=root, input=lines, text=True, timeout=90)
        audits = [json.loads(line) for line in data.splitlines()]
        self.assertEqual([(r["old"], r["updated"]) for r in audits], pairs)
        costs = {pair: len(r["trials"]) for pair, r in zip(pairs, audits)}
        for workload in ("uniform", "small"):
            # New schedules for the cost-aware model.
            train = random.Random(858319)
            history = tuple(job(train, workload) for _ in range(96))
            rules = {s: net_rule(history, s, costs) for s in range(1, 12)}
            rng = random.Random(493117)
            requests, losses, charges = [], [], []
            for _ in range(3072):
                old = rng.randint(1, 11)
                new = rng.randint(old + 1, 12)
                change = rng.choice(SLOTS)
                jobs = [job(rng, workload) for _ in SLOTS]
                requests.append((history, old, jobs))
                excess = [lifts(old, t) - lifts(new, t) for t in jobs]
                losses.append([sum(excess[change:i]) if i >= change else sum(excess[change:])
                               for i in SLOTS] + [sum(excess[change:])])
                charges.append([costs[old, new] if i >= change else costs[old, old]
                                for i in SLOTS] + [0])
            choices = self.query(requests, "net")
            self.assertEqual(choices, [rules[s](jobs) for _, s, jobs in requests])
            gross = [stopping_rule(h, s)(jobs) for h, s, jobs in requests]
            def score(slots):
                return sum(row[i] + fee[i] for row, fee, i in zip(losses, charges, slots))
            fixed = [score([slot] * len(choices)) for slot in SLOTS]
            never = score([8] * len(choices))
            charged = score(choices)
            probes = sum(fee[i] for fee, i in zip(charges, choices))
            print(f"Body net over {len(requests)} {workload} streams, {charged - probes} excess "
                  f"shipment lifts + {probes} check attempts = {charged}, {choices.count(8)} skipped "
                  f"checks, compulsory {score(gross)}, fixed {fixed}, never {never}", flush=True)
            self.assertLess(charged, min(never, min(fixed), score(gross)))

    def test_suffix_cannot_change_an_earlier_decision(self):
        rng = random.Random(354813)
        requests = []
        for n in (1, 7, 29, 96):
            for workload in ("uniform", "small"):
                history = tuple(job(rng, workload) for _ in range(n))
                for limit in range(1, 12):
                    requests.append((history, limit, [job(rng, workload) for _ in SLOTS]))
        choices = self.decisions(requests)
        changes = [(h, limit, jobs[:i + 1] + [49 - t for t in jobs[i + 1:]])
                   for (h, limit, jobs), i in zip(requests, choices)]
        self.assertEqual(self.decisions(changes), choices)
        self.assertEqual(self.decisions([((1,), 1, [1] * 8), ((48,) * 96, 1, [48] * 8)]), [0, 3])

    def test_invalid_histories_limits_and_jobs(self):
        cases = [None, [], [[1], 1], [[1], 1, [6] * 8, 0]]
        cases += [(h, 6, [6] * 8) for h in (None, "6", [], [1] * 97, [0], [49], ["1"], [1.5])]
        cases += [([6], n, [6] * 8) for n in (0, 12, "1", 1.5, None)]
        cases += [([1], 6, jobs) for jobs in (None, [], [1] * 7, [1] * 9, [0] * 8,
                                               [1] * 7 + [49], [1] * 7 + ["1"], [1] * 7 + [1.5])]
        self.assertEqual(self.query(cases), [None] * len(cases))


if __name__ == "__main__":
    unittest.main()
