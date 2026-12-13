"""Compare native search choices with independent, budgeted route simulations."""
from itertools import permutations, product
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


CHECK = Path(sys.argv.pop(1)).resolve() if __name__ == "__main__" and len(sys.argv) > 1 else None
STATIONS = range(1, 13)
STEPS = 4
HIT = [7, 12, 12, 7]
WRONG_CRATE = [7, 12, 12, 3]
ELSEWHERE = [7, 12, 4, 7]


def query(rows):
    data = "".join(json.dumps(row, separators=(",", ":")) + "\n" for row in rows)
    with tempfile.TemporaryDirectory() as root:
        out = subprocess.check_output([CHECK], input=data, cwd=root, text=True, timeout=90)
        if list(Path(root).iterdir()):
            raise AssertionError("Trust checks wrote to the temporary profile")
    replies = list(map(json.loads, out.splitlines()))
    if len(replies) != len(rows):
        raise AssertionError(f"Expected {len(rows)} replies, got {len(replies)}")
    return replies


def oracle(samples, at, hint, checked, budget):
    """Simulate both routes once for each possible target, stopping on contact."""
    candidates = set(STATIONS) - set(checked)
    hits = sum(wanted == mark and clue == stop for wanted, clue, stop, mark in samples)
    other = 2 * (len(samples) - hits) + 1
    clue = (2 * hits + 1) * (len(candidates) - 1) or 1

    def route(first):
        here, remaining, path = at, candidates.copy(), []
        while remaining and len(path) < budget:
            if first and not path:
                here = hint
            else:
                here = min(remaining, key=lambda s: (abs(here - s), s))
            path.append(here)
            remaining.remove(here)
        return path

    def score(path):
        misses = cost = 0
        for target in candidates:
            weight = clue if target == hint else other
            last = at
            for stop in path:
                cost += weight * (7 + abs(stop - last))
                if stop == target:
                    break
                last = stop
            else:
                misses += weight
        return misses, cost

    direct, nearby = route(True), route(False)
    cm, cc = score(direct)
    nm, nc = score(nearby)
    return dict(hits=hits, total=len(samples), hint=hint, budget=budget,
                clue=int(not samples or (cm, cc) <= (nm, nc)), steps=STEPS if samples else 0,
                clue_path=direct, near_path=nearby,
                clue_misses=cm, near_misses=nm, clue_cost=cc, near_cost=nc)


@unittest.skipUnless(CHECK, "supply the native trustcheck executable")
class TrustTransfer(unittest.TestCase):
    def test_guest_prioritizes_success_then_cost(self):
        values = (0, 1, 2, 999_999, 1_000_000)
        rows = [["guest", *arg] for arg in product(values, repeat=4)]
        for row, actual in zip(rows, query(rows)):
            _, cm, nm, cc, nc = row
            expected = int((cm, cc) <= (nm, nc))
            self.assertEqual(actual, {"clue": expected, "steps": STEPS}, row)

    def check_plans(self, rows):
        for row, reply in zip(rows, query(rows)):
            self.assertEqual(reply, oracle(*row[1:]), row)

    def test_observation_requires_a_decisive_contact(self):
        # Check all combinations, including finding the target without
        # visiting the proposed station. Unresolved clues cannot evict a row.
        history = [HIT, ELSEWHERE, WRONG_CRATE, ELSEWHERE] * 2
        for wanted in STATIONS:
            rows = [["observe", history, wanted, *rest] for rest in product(STATIONS, repeat=3)]
            for row, actual in zip(rows, query(rows)):
                _, _, _, clue, at, mark = row
                resolved = at == clue or mark == wanted
                expected = history[1:] + [row[2:]] if resolved else history
                self.assertEqual(actual, expected, row)

    def test_all_outcome_histories(self):
        # Training marks and stations differ from the current clue.
        rows = []
        for size in range(9):
            for bits in product((0, 1), repeat=size):
                history = [HIT if bit else (WRONG_CRATE if i % 2 else ELSEWHERE)
                           for i, bit in enumerate(bits)]
                rows.append(["plan", history, 7, 5, [1, 7], 10])
        self.assertEqual(len(rows), 511)
        self.check_plans(rows)

    def test_transfer_to_all_ordered_station_triples(self):
        placements = list(permutations(STATIONS, 3))
        for history, budget in (([], 12), ([ELSEWHERE] * 8, 10), ([HIT] * 8, 10),
                                ([ELSEWHERE, WRONG_CRATE], 1), ([HIT, ELSEWHERE, WRONG_CRATE], 5)):
            rows = [["plan", history, at, clue, [away, at], budget] for away, at, clue in placements]
            self.check_plans(rows)

    def test_sparse_remaining_stations_and_reversed_check_order(self):
        # Every nonempty subset of the eleven other stations could remain.
        rows = []
        for mask in range(1, 1 << 11):
            checked = [1] + [s for s in range(2, 13) if not mask & (1 << (s - 2))]
            hint = max(set(STATIONS) - set(checked))
            rows.append(["plan", [ELSEWHERE, HIT, WRONG_CRATE], 1, hint, checked[::-1], 1 + mask % 12])
        self.check_plans(rows)

    def test_budget_changes_the_decision_before_the_outcome(self):
        prefix = ["plan", [WRONG_CRATE, ELSEWHERE], 7, 5, [1, 7]]
        short, long = query([prefix + [1], prefix + [10]])
        # One remaining visit favors checking 5 even though 6 is cheaper.
        self.assertEqual((short["clue"], short["clue_misses"], short["near_misses"]), (1, 45, 49))
        self.assertGreater(short["clue_cost"], short["near_cost"])
        self.assertEqual((long["clue_misses"], long["near_misses"]), (0, 0))
        self.assertEqual((long["clue"], long["clue_cost"], long["near_cost"]), (0, 2401, 2389))
        self.assertEqual((short["clue_path"][0], long["near_path"][0]), (5, 6))

    def test_new_contacts_can_reverse_the_learned_choice(self):
        samples = []
        decisions = []
        for reading in [WRONG_CRATE] * 8 + [HIT] * 8:
            samples, = query([["observe", samples, *reading]])
            result, = query([["plan", samples, 7, 5, [1, 7], 10]])
            self.assertEqual(result, oracle(samples, 7, 5, [1, 7], 10))
            decisions.append(result["clue"])
        self.assertEqual(decisions, [1] + [0] * 8 + [1] * 7)
        self.assertEqual(samples, [HIT] * 8)

    def test_invalid_histories_and_plan_inputs(self):
        sample = ["observe", [], *HIT]
        plan = ["plan", [], 7, 5, [1, 7], 10]
        invalid = []
        for bad in (None, {}, 1, [None], [HIT[:-1]], [HIT + [1]], [HIT] * 9, [[7, 5, 4, 8]]):
            invalid.extend([[op, bad, *tail] for op, _, *tail in [sample, plan]])
        for bad in (None, 1, [], [1], [1, 7, 7], [1, 5, 7], list(STATIONS)):
            invalid.append([*plan[:4], bad, 10])
        for bad in (0, 13, None, "1", 1.5, True, False, [], {}):
            for i in range(2, 6):
                damaged = sample.copy()
                damaged[i] = bad
                invalid.append(damaged)
                invalid.append(["plan", [damaged[2:]], *plan[2:]])
                broken = plan.copy()
                broken[i] = bad if i != 4 else [7, bad]
                invalid.append(broken)
        self.assertEqual(query([*invalid, plan]), [*([None] * len(invalid)), oracle(*plan[1:])])

    def test_invalid_guest_inputs_and_recovery(self):
        good = ["guest", 0, 0, 1, 1]
        invalid = [None, {}, [], good[:-1], good + [1]]
        for i in range(1, 5):
            for bad in (-1, 1_000_001, None, "1", 1.5, True, False, [], {}):
                row = good.copy()
                row[i] = bad
                invalid.append(row)
        expected = {"clue": 1, "steps": STEPS}
        self.assertEqual(query([good, *invalid, good]), [expected, *([None] * len(invalid)), expected])


if __name__ == "__main__":
    unittest.main()
