"""Check the native experiment designer and the compiled Softwell decisions.

The oracle enumerates all 28 * 29 * 29 complete programs, including those
that stop on one branch. The synthetic tables have no simulator semantics.
"""
from itertools import product
import json
from pathlib import Path
import random
import subprocess
import sys
import tempfile
import unittest


CHECK = Path(sys.argv.pop(1)).resolve() if __name__ == "__main__" and len(sys.argv) > 1 else None
OPS = range(28)
CHOICES = range(-1, 28)
STAGES = [(-1, -1), (0, -1), (1, -1), (0, 0), (0, 1), (1, 0), (1, 1)]


def query(requests):
    data = "".join(json.dumps(q, separators=(",", ":")) + "\n" for q in requests)
    with tempfile.TemporaryDirectory() as root:
        out = subprocess.check_output([CHECK], cwd=root, input=data, text=True, timeout=90)
    replies = list(map(json.loads, out.splitlines()))
    if len(replies) != len(requests):
        raise AssertionError(f"Expected {len(requests)} replies, got {len(replies)}")
    return replies


def exhaustive(rows):
    # Rank complete trees by mistakes or abstentions, cost, probe count,
    # then instruction order. All worlds reaching one leaf must agree.
    best = None
    for first, left, right in product(OPS, CHOICES, CHOICES):
        leaves = [set() for _ in range(4)]
        visits = [0] * 4
        probes = len(rows)
        cost = len(rows) * (2 + first % 4)
        for target, bits, table in rows:
            x = bits[first]
            action = right if x else left
            if action == -1:
                leaf = 2 * x
                leaves[leaf + 1].add(target)
            else:
                probes += 1
                cost += 2 + action % 4
                leaf = 2 * x + table[first][action]
            visits[leaf] += 1
            leaves[leaf].add(target)
        resolved = sum(n for n, labels in zip(visits, leaves) if len(labels) == 1)
        rank = (-resolved, cost, probes, first, left, right)
        if best is None or rank < best:
            best = rank
            predictions = [next(iter(s)) if len(s) == 1 else -1 for s in leaves]
            result = dict(model=[first, left, right, *predictions],
                          resolved=resolved, cost=cost, probes=probes)
    return result


def blank(target):
    return [target, [0] * 28, [[0] * 28 for _ in OPS]]


def fork(labels):
    # Both branches need a second observation, but no single follow-up
    # solves both. Later rows depend on *which* action came first.
    rows = []
    for (x, y), target in zip(product((0, 1), repeat=2), labels):
        row = blank(target)
        row[1][24] = x
        row[2][24][27 if x else 4] = y
        rows.append(row)
    return rows


@unittest.skipUnless(CHECK, "supply the native sense checker")
class SenseLearning(unittest.TestCase):
    def check_trees(self, cases):
        reports = query([["learn", rows] for rows in cases])
        for i, (rows, report) in enumerate(zip(cases, reports)):
            self.assertEqual(report, exhaustive(rows), i)
        self.check_cpu([r["model"] for r in reports])
        return reports

    def check_cpu(self, models):
        # Ask for every intermediate decision, including empty leaves.
        requests = [["cpu", model, x, y] for model in models for x, y in STAGES]
        expected = [v for model in models for v in model]
        for request, reply, value in zip(requests, query(requests), expected):
            self.assertIsInstance(reply, list, request)
            self.assertEqual(len(reply), 2)
            decision, steps = reply
            self.assertEqual(decision, value, request)
            self.assertIs(type(steps), int)
            self.assertGreater(steps, 0, request)

    def test_different_second_probes_and_relabeling(self):
        a = fork([0, 1, 2, 0])
        b = fork([2, 0, 1, 2])
        first, renamed, permuted, shorter = self.check_trees([a, b, b[::-1], a[:3]])
        self.assertEqual(first, dict(model=[24, 4, 27, 0, 1, 2, 0],
                                     resolved=4, probes=8, cost=22))
        self.assertEqual(renamed["model"], [24, 4, 27, 2, 0, 1, 2])
        self.assertEqual(permuted, renamed)
        self.assertEqual(shorter["model"], [24, 4, -1, 0, 1, 2, 2])

    def test_abstain_on_conflicting_or_unseen_outcomes(self):
        # A majority vote would report a false positive in the first group.
        rows = [blank(t) for t in (1, 1, 2, 0)]
        rows[-1][1][1] = 1
        mixed, identical, single = self.check_trees([rows, rows[:3], [blank(2)]])
        self.assertEqual(mixed["model"], [1, -1, -1, -1, -1, 0, 0])
        self.assertEqual(mixed["resolved"], 1)
        self.assertEqual(identical["resolved"], 0)
        self.assertEqual(identical["model"], [0, -1, -1, -1, -1, -1, -1])
        self.assertEqual(single["model"], [0, -1, -1, 2, 2, -1, -1])

    def test_cost_then_probe_count_then_action_order(self):
        cases = []
        for direct in (3, 2, 0):
            a, b = blank(0), blank(1)
            b[1][direct] = b[1][direct + 4] = 1
            b[2][0][0] = 1
            cases.append([a, b])
        cheaper, tied, earliest = self.check_trees(cases)
        self.assertEqual(cheaper["model"], [0, 0, -1, 0, 1, -1, -1])
        self.assertEqual(tied["model"][:3], [2, -1, -1])
        self.assertEqual(earliest["model"][:3], [0, -1, -1])

    def test_random_tables_and_compiled_decisions(self):
        rng = random.Random(190754)
        cases = []
        for n in (4, 6, 9, 11, 14):
            cases.append([[i % 3, rng.choices((0, 1), k=28),
                           [rng.choices((0, 1), k=28) for _ in OPS]] for i in range(n)])
        self.check_trees(cases)

    def test_maximum_rows_and_malformed_observations(self):
        row = blank(1)
        bad = [None, [], [row[:2]], [[*row, 0]], [row, None]]
        for value in (-1, 3, "1", 1.5, None):
            bad.append([[value, *row[1:]]])
        for value in (None, [0] * 27, [0] * 29, [0] * 27 + [2], [0] * 27 + ["0"]):
            bad.extend([[[1, value, row[2]]], [[1, row[1], [*row[2][:-1], value]]]])
        bad.extend([[[1, row[1], table]] for table in (None, row[2][:-1], row[2] + [row[1]])])
        cases = [[row] * 64, [row] * 65, *bad]
        results = query([["learn", rows] for rows in cases])
        self.assertEqual(results[0], dict(model=[0, -1, -1, 1, 1, -1, -1],
                                         cost=128, probes=64, resolved=64))
        self.assertEqual(results[1:], [None] * (len(cases) - 1))

    def test_preemption_before_halt_never_returns_a_stale_answer(self):
        model = [27, 0, 26, 2, 0, 1, -1]
        requests = []
        expected = []
        # HALT needs a fetch slot but does not retire an instruction.
        for (x, y), answer, steps in zip(STAGES, model, (3, 6, 6, 7, 8, 7, 8)):
            for budget in (9, steps, steps + 1, 10, 0, "9", None):
                requests.append(["budget", model, x, y, budget])
                expected.append([answer, steps] if budget in (9, steps + 1) else None)
        self.assertEqual(query(requests), expected)

    def test_cpu_rejects_malformed_models_and_partial_inputs(self):
        model = [27, 0, 26, 2, 0, 1, -1]
        self.check_cpu([model])
        bad = [None, model[:-1], model + [0], {}]
        for i in range(7):
            for value in ("0", 1.5, None, -1 if i == 0 else -2, 28 if i < 3 else 3):
                bad.append([*model[:i], value, *model[i + 1:]])
        requests = [["cpu", m, -1, -1] for m in bad]
        requests.extend(["cpu", model, x, y] for x, y in
                        [(-1, 0), (-2, -1), (1, -2), (0, 2), (2, 0), (0, None), ("0", 0)])
        self.assertEqual(query(requests), [None] * len(requests))


if __name__ == "__main__":
    unittest.main()
