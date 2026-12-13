"""Check every guest decision and replay orders under a uniform strength prior.

Only the five public inputs go to the native driver. Python accounts for
rested outcomes and one price per check. The comparison measures cargo value,
without simulating motion, fatigue, or elapsed time.
"""
from itertools import product
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


CHECK = Path(sys.argv.pop(1)).resolve() if __name__ == "__main__" and len(sys.argv) > 1 else None


def query(rows):
    lines = "".join(json.dumps(row, separators=(",", ":")) + "\n" for row in rows)
    with tempfile.TemporaryDirectory() as root:
        out = subprocess.check_output([CHECK], cwd=root, input=lines, text=True, timeout=90)
        if list(Path(root).iterdir()):
            raise AssertionError("Work policy wrote to the temporary profile")
    replies = list(map(json.loads, out.splitlines()))
    if len(replies) != len(rows):
        raise AssertionError(f"Expected {len(rows)} replies, got {len(replies)}")
    return replies


def oracle(low, high, request, remaining, price):
    """Try every weight. Value the resulting guarantee for all remaining jobs."""
    safe = min(low, request)
    strengths = range(low, high + 1)
    skip = len(strengths) * remaining * safe
    best, weight = None, 0
    for trial in range(low + 1, min(high, request) + 1):
        value = sum(remaining * (trial if s >= trial else safe) - price for s in strengths)
        if best is None or value > best:  # ascending order keeps the smaller weight
            best, weight = value, trial
    return safe, weight if best is not None and best > skip else 0, best == skip


def deliver(policy, row, strength, mode):
    """Use at most one check per job, then deliver at the guaranteed load."""
    low, high, request, remaining, price = row
    cargo = checks = 0
    for left in range(remaining, 0, -1):
        if mode != "never":
            # A zero price forces the same best threshold whenever informative.
            fee = 0 if mode == "always" else price
            trial = policy[low, high, request, left, fee][1]
            if trial:
                checks += 1
                if strength >= trial:
                    low = trial
                else:
                    high = trial - 1
        load = policy[low, high, request, left, price][0]
        if not low <= strength <= high or not 1 <= load <= min(strength, request):
            raise AssertionError((row, strength, mode, load))
        cargo += load
    return cargo, checks, cargo - price * checks


@unittest.skipUnless(CHECK, "supply the native workcheck executable")
class WorkPolicy(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.policy = {}
        for low in range(1, 7):
            rows = list(product([low], range(low, 7), range(2, 7), range(1, 13), range(100)))
            for row, reply in zip(rows, query(rows)):
                if (not isinstance(reply, dict) or set(reply) != {"choice", "probe", "steps"}
                        or any(type(v) is not int for v in reply.values()) or reply["steps"] != 19):
                    raise AssertionError((row, reply))
                cls.policy[row] = reply["choice"], reply["probe"]

    def test_all_decisions(self):
        probes = ties = 0
        for row, result in self.policy.items():
            safe, trial, tie = oracle(*row)
            self.assertEqual(result, (safe, trial), row)
            probes += trial != 0
            ties += tie
        self.assertEqual((len(self.policy), probes, ties), (126000, 3670, 305))

    def test_strict_price_boundary_and_tied_weights(self):
        # Strengths 1..5 give weights 3 and 4 equal value. With five jobs
        # the extra guarantee is worth exactly six cargo units on average.
        self.assertEqual(self.policy[1, 5, 6, 5, 5], (1, 3))
        self.assertEqual(self.policy[1, 5, 6, 5, 6], (1, 0))
        self.assertEqual(self.policy[1, 5, 6, 5, 7], (1, 0))
        self.assertEqual(self.policy[1, 5, 2, 5, 0], (1, 2))
        self.assertEqual(self.policy[4, 6, 3, 5, 0], (3, 0))
        self.assertEqual(self.policy[2, 2, 6, 5, 0], (2, 0))

    def test_order_value(self):
        # Compare all arms on the same orders. Exclude known strengths and
        # already guaranteed requests, where no threshold is informative.
        totals = {}
        orders = [row[:4] for row in self.policy if row[4] == 0 and row[0] < min(row[1], row[2])]
        cases = [(row, s) for row in orders for s in range(row[0], row[1] + 1)]
        self.assertEqual((len(orders), len(cases)), (660, 2340))
        for price in range(100):
            scores = {}
            for mode in ("never", "always", "adaptive"):
                runs = (deliver(self.policy, (*row, price), s, mode) for row, s in cases)
                scores[mode] = tuple(map(sum, zip(*runs)))
            totals[price] = scores
            if price in (0, 1, 4, 9, 17, 18, 99):
                print(f"Price {price} over {len(cases)} orders (cargo, checks, net) {scores}", flush=True)
        self.assertEqual(totals[0]["adaptive"], totals[0]["always"])
        self.assertEqual(totals[4], {"never": (26754, 0, 26754), "always": (44521, 3536, 30377),
                                     "adaptive": (40487, 1787, 33339)})
        for price in range(1, 18):
            for fixed in ("always", "never"):
                self.assertGreater(totals[price]["adaptive"][2], totals[price][fixed][2], price)
        for price in range(18, 100):
            self.assertEqual(totals[price]["adaptive"], totals[price]["never"])

    def test_paid_check_can_lose_on_an_individual_order(self):
        row = (1, 5, 6, 5, 5)
        self.assertEqual(deliver(self.policy, row, 1, "never"), (5, 0, 5))
        self.assertEqual(deliver(self.policy, row, 1, "adaptive"), (5, 1, 0))
        self.assertEqual(deliver(self.policy, row, 3, "adaptive"), (15, 1, 10))

    def test_invalid_inputs_and_recovery(self):
        good = [1, 5, 6, 5, 5]
        invalid = [None, {}, [], good[:-1], good + [1], [4, 3, 6, 5, 0]]
        for i, bounds in enumerate(((0, 7), (0, 7), (1, 7), (0, 13), (-1, 100))):
            for value in (*bounds, None, "2", 2.5, True, False, [], {}):
                row = good.copy()
                row[i] = value
                invalid.append(row)
        expected = {"choice": 1, "probe": 3, "steps": 19}
        self.assertEqual(query([good, *invalid, good]), [expected, *([None] * len(invalid)), expected])


if __name__ == "__main__":
    unittest.main()
