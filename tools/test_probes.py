"""Replay native probe policies in disposable profiles against an exact oracle."""
import hashlib
import json
from pathlib import Path
import random
import struct
import sys
import tempfile
import unittest

from benchmark_autonomy import unpack
from benchmark_costs import invoke
from benchmark_probes import ceiling, plans, snapshot


CHAT, CHECK = [Path(sys.argv.pop(1)).resolve() for _ in range(2)]
# Column 0 separates the most disagreeing pairs. It leaves the first three
# rows impossible to resolve with one probe. Starting with column 2 works.
WITNESS = dict(rows=[[0, 0, 0], [0, 0, 1], [0, 1, 0], [1, 0, 0], [1, 0, 1]],
               targets=[0, 1, 1, 0, 0], budget=2)


class ProbeSearch(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root = Path(work.name)
        profile = self.root / ".pi-profile"
        profile.mkdir()
        (profile / "active").write_text("1\n")
        self.policy = profile / "probe_search.state"

    def ask(self, line):
        return invoke(self.root, CHAT, "ask", line)[0].strip()

    def train(self):
        self.assertIn("Promoted probe search", self.ask("Research probes"))
        self.assertTrue(self.policy.is_file())

    def test_diagnose_repair_and_rollback(self):
        before = snapshot(self.root)
        self.assertIn("baseline", self.ask("Probe status"))
        self.assertIn("unresolved", self.ask("Audit probes"))
        self.assertEqual(snapshot(self.root), before)
        task = [("witness", WITNESS)]
        parent = plans(self.root, CHECK, task)
        self.assertEqual(len(parent[0][0]), 3)
        self.train()
        self.assertIn("Promoted probe search", self.ask("Probe status"))
        solved, cost, work = plans(self.root, CHECK, task)[0]
        self.assertEqual((solved, cost), (set(range(5)), 10))
        self.assertGreater(work, 0)
        self.assertIn("baseline", self.ask("Rollback probe search"))
        self.assertFalse(self.policy.exists())
        self.assertEqual(plans(self.root, CHECK, task), parent)

    def test_every_branch_including_unsolvable_worlds(self):
        self.train()
        cases = [dict(rows=[[1000000]], targets=[1000000], budget=1),
                 dict(rows=[[0], [0], [1], [1]], targets=[0, 1, 0, 1], budget=3),
                 dict(rows=[[0], [0], [1]], targets=[1, 2, 2], budget=1)]
        rng = random.Random(47125)
        for budget in (1, 2, 3):
            for n in range(2, 13):
                width = min(n, 8)
                rows = [[rng.randrange(2 + j % 3) for j in range(width)] for _ in range(n)]
                targets = [rng.randrange(4) for _ in rows]
                cases.append(dict(rows=rows, targets=targets, budget=budget))
        results = plans(self.root, CHECK, list(enumerate(cases)))
        for case, (resolved, cost, _) in zip(cases, results):
            with self.subTest(case=case):
                self.assertEqual((len(resolved), -cost), ceiling(**case))

    def test_reject_invalid_problem_shapes_and_bounds(self):
        task = dict(rows=[[0]], targets=[0], budget=1)
        bad = [None, {}, dict(task, rows=[], targets=[]), dict(task, targets=[]),
               dict(task, rows=[[1], [2, 3]], targets=[1, 2]),
               dict(task, rows=[[1]] * 13, targets=[1] * 13),
               dict(task, rows=[[1] * 9]), dict(task, rows=[[]])]
        for value in (-1, 1000001, True, 0.5, "1"):
            bad.extend([dict(task, rows=[[value]]), dict(task, targets=[value])])
        bad.extend(dict(task, budget=b) for b in (0, 4, True))
        lines = [json.dumps(t) for t in bad + [task]]
        output, _ = invoke(self.root, CHECK, "plan", turns=lines)
        records = output.splitlines()
        self.assertEqual(records[:-1], ["null"] * len(bad))
        self.assertEqual(json.loads(records[-1])["tree"], [])

    def test_reject_corrupt_and_rehashed_programs(self):
        self.train()
        original = self.policy.read_bytes()
        # Recompute the digest so a changed program reaches semantic replay.
        record = json.loads(original.splitlines()[2])
        body = next(v for k, v in record[1] if unpack(k) == "body")
        self.assertTrue(unpack(body))
        body[:] = ["l", []]
        raw = json.dumps(record, separators=(",", ":"))
        digest = list(struct.unpack(">8I", hashlib.sha256(raw.encode()).digest()))
        for damaged in (original + b" ", f"pi-state-1\n{digest}\n{raw}".encode()):
            self.policy.write_bytes(damaged)
            self.assertIn("invalid", self.ask("Probe status"))
            out, _ = invoke(self.root, CHECK, "plan", turns=[json.dumps(WITNESS)])
            self.assertEqual(out.strip(), "null")
            self.assertEqual(self.policy.read_bytes(), damaged)


if __name__ == "__main__":
    unittest.main()
