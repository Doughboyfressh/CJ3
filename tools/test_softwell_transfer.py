"""Check fresh Softwell plans against both the reference and an exact oracle.

Run python3 -B tools/test_softwell_transfer.py CHAT CHECK
"""
import hashlib
import json
from pathlib import Path
from random import Random
import sys
import tempfile
import unittest

from benchmark_costs import invoke
from benchmark_probes import ceiling, replay, snapshot
from softwell_batch import parse_plan, private_profile, train, validate_problem


def examples():
    """Replay each structured example with every available budget."""
    worlds = range(12)
    yield [[0] * 8 for _ in worlds], list(worlds)
    yield [[i, 1_000_000 - i] for i in worlds], [1_000_000] * 12
    yield [[1_000_000 - i, i, i] for i in reversed(worlds)], list(worlds)

    # Repeated columns and relabelled partitions. No pair resolves parity.
    bits = [[i % 2, i // 2 % 2, i // 4] for i in range(8)]
    parity = [a ^ b ^ c for a, b, c in bits]
    yield [[a, a, 1 - a, b, 1_000_000 * b, c, c, 0] for a, b, c in bits], parity
    yield bits + bits[:4], parity + [1 - value for value in parity[:4]]

    # Locate a tile by measuring distances from fixed points on a 4 x 3 grid.
    tiles = [(i % 4, i // 4) for i in worlds]
    for anchors in (tiles[:5], tiles[::2]):
        yield [[abs(x - u) + abs(y - v) for u, v in anchors] for x, y in tiles], [
            (x < 2) + 2 * (y == 1) for x, y in tiles]

    # Predict the next chime of a clock with unknown period and phase.
    clocks = [(period, phase) for period in (3, 4, 5) for phase in range(period)]
    yield [[int(t % p == phase) for t in range(8)] for p, phase in clocks], [
        (phase - 8) % p for p, phase in clocks]


def problems():
    rng = Random(407153)
    for n in range(1, 13):
        for width in range(1, 9):
            sizes = [rng.choice((2, 2, 3, 4, 7)) for _ in range(width)]
            rows = [[rng.randrange(k) for k in sizes] for _ in range(n)]
            targets = [rng.randrange(5) for _ in range(n)]
            yield dict(rows=rows, targets=targets, budget=1 + (n + width) % 3)
    for rows, targets in examples():
        for budget in range(1, 4):
            yield dict(rows=rows, targets=targets, budget=budget)


class SoftwellTransfer(unittest.TestCase):
    def test_fresh_cases(self):
        files, _ = train(CHAT)
        cases = list(problems())
        for case in cases:
            validate_problem(case)
        turns = [json.dumps(c, sort_keys=True, separators=(",", ":")) for c in cases]
        self.assertEqual(len(set(turns)), len(cases))
        digest = hashlib.sha256(("\n".join(turns) + "\n").encode()).hexdigest()
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            before = private_profile(root, files)
            results = []
            for mode in ("plan", "softwell"):
                output, _ = invoke(root, CHECK, mode, turns=turns)
                self.assertEqual(snapshot(root), before)
                lines = output.splitlines()
                self.assertEqual(len(lines), len(cases))
                results.append([parse_plan(c, line) for c, line in zip(cases, lines)])

        for i, (case, reference, optimized) in enumerate(zip(cases, *results)):
            with self.subTest(index=i):
                self.assertEqual(reference["tree"], optimized["tree"])
                self.assertLessEqual(optimized["work"], reference["work"])
                resolved, questions = replay(**case, tree=optimized["tree"])
                self.assertEqual((len(resolved), -questions), ceiling(**case))
        original, improved = (sum(plan["work"] for plan in batch) for batch in results)
        self.assertLess(improved, original)
        print(f"Softwell transfer {len(cases)} cases SHA256 {digest} work {original} -> {improved}")


if __name__ == "__main__":
    CHAT, CHECK = [Path(sys.argv.pop(1)).resolve() for _ in range(2)]
    unittest.main()
