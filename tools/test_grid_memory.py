"""Replay independent additive and multiplicative procedures in a single profile.

python3 tools/test_grid_memory.py out/chat
"""
import hashlib
import json
from operator import add, mul
from pathlib import Path
import random
import struct
import sys
import tempfile
import unittest

from benchmark_costs import invoke
from benchmark_grids import MEASUREMENTS, device, snapshot

CHAT = Path(sys.argv.pop(1)).resolve()
SUM, PRODUCT, SUM_STEP, PRODUCT_STEP = "birch", "cedar", "maple", "spruce"
ORDER = (SUM, PRODUCT, SUM_STEP, PRODUCT_STEP)


def packed(raw):
    return json.loads(raw.splitlines()[2])


def field(record, name):
    return next(v for k, v in record[1] if bytes(k[1]) == name.encode())


def v1_map(**fields):
    return ["m", [[["t", list(k.encode())], v] for k, v in fields.items()]]


def v1_record(record):
    names = ("name", "stamp", "program", "checks", "tried", "observed")
    return v1_map(**{k: field(record, k) for k in names})


def save(path, data):
    # Recompute a valid native envelope so rejection requires semantic replay.
    raw = json.dumps(data, separators=(",", ":"))
    digest = list(struct.unpack(">8I", hashlib.sha256(raw.encode()).digest()))
    path.write_bytes(f"pi-state-1\n{digest}\n{raw}".encode())


class GridMemory(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root = Path(work.name)
        self.profile = self.root / ".pi-profile"
        self.profile.mkdir()
        (self.profile / "active").write_text("1\n")
        self.history = self.profile / "grid_search.state"
        self.tables = self.root / MEASUREMENTS
        self.tables.mkdir(parents=True)
        self.queries = {}
        rng = random.Random(53017)
        labels = set()
        for name in ORDER:
            law = add if name in (SUM, SUM_STEP) else mul
            step = name in (SUM_STEP, PRODUCT_STEP)
            lesson, _ = device(rng, labels, law, "six_paths_3" if step else "dense")
            target, tests = device(rng, labels, law, "four_paths_4" if step else "dense", target=True)
            (self.tables / f"{name}.grid").write_text(lesson)
            (self.tables / f"new-{name}.grid").write_text(target)
            # The answers come from the generator's independent row and column
            # factors. Neither the target file nor the lessons contain the query.
            query, _, answer = next(t for t in tests if t[1] == (9 if step else 3))
            self.queries[name] = query.replace("target", f"new-{name}", 1), answer

    def ask(self, line):
        # Each turn launches a new process reading the same profile.
        return invoke(self.root, CHAT, "ask", line)[0].strip()

    def teach(self, name):
        self.assertIn("Promoted grid search", self.ask("Learn grid search from " + name))
        self.assertIn("Verified grid new-" + name, self.ask("Study grid new-" + name))
        return self.history.read_bytes()

    def predictions(self, *available):
        before = snapshot(self.root)
        for name, (query, answer) in self.queries.items():
            result = self.ask(query)
            if name in available:
                self.assertEqual(result, answer, query)
            else:
                self.assertIn("cannot", result, query)
                self.assertNotIn("Estimated ", result)
        self.assertEqual(snapshot(self.root), before)

    def test_interleaved_promotions_and_lifo_rollback(self):
        versions = [self.teach(name) for name in ORDER]
        self.predictions(*ORDER)
        for remaining in reversed(range(len(ORDER))):
            self.ask("Rollback grid search")
            if remaining:
                self.assertEqual(self.history.read_bytes(), versions[remaining - 1])
            self.predictions(*ORDER[:remaining])

    def test_legacy_single_family_studies_survive_a_second_family(self):
        # Construct the original single-family envelopes explicitly. Do not
        # assume old studies have any newer family or experiment metadata.
        self.teach(SUM)
        self.teach(SUM_STEP)
        records = field(packed(self.history.read_bytes()), "history")[1]
        save(self.history, v1_map(version=["v", 1], history=["l", list(map(v1_record, records))]))
        for generation, name in enumerate((SUM, SUM_STEP), 1):
            path = self.profile / f"grid_table_new-{name}.state"
            record = v1_record(field(packed(path.read_bytes()), "record"))
            save(path, v1_map(version=["v", 1], generation=["v", generation], record=record))
        older = snapshot(self.root)
        self.predictions(SUM, SUM_STEP)
        self.teach(PRODUCT)
        self.teach(PRODUCT_STEP)
        for name, raw in older.items():
            if name != self.history.name:
                self.assertEqual((self.profile / name).read_bytes(), raw)
        self.predictions(*ORDER)

    def test_stale_source_only_disables_dependent_predictions(self):
        for name in ORDER:
            self.teach(name)
        source = self.tables / f"{SUM}.grid"
        original = source.read_bytes()
        source.unlink()
        self.predictions(PRODUCT, PRODUCT_STEP)
        # The healthy family can also verify new studies without the other source.
        fresh, tests = device(random.Random(365), set(), mul, "four_paths_4", target=True)
        (self.tables / "target.grid").write_text(fresh)
        self.assertIn("Verified grid target", self.ask("Study grid target"))
        query, _, expected = next(t for t in tests if t[1] == 7)
        self.assertEqual(self.ask(query), expected)
        source.write_bytes(original)
        step = self.tables / f"{PRODUCT_STEP}.grid"
        original = step.read_bytes()
        step.write_bytes(b"other\n" + original.split(b"\n", 1)[1])
        self.predictions(SUM, SUM_STEP, PRODUCT)
        step.write_bytes(original)
        self.predictions(*ORDER)

    def test_two_valid_laws_cannot_settle_a_disputed_cell(self):
        self.teach(PRODUCT)
        self.teach(SUM)
        # The checks agree under both laws, but c w would be 50 or 80.
        (self.tables / "tie.grid").write_text(
            "credits\n10 a x\n10 a y\n10 a z\n15 b x\n15 b y\n15 b z\n20 a w\n40 c x\n")
        before = snapshot(self.root)
        self.assertIn("cannot choose", self.ask("Study grid tie"))
        self.assertIn("cannot", self.ask("Predict grid tie | c w"))
        self.assertEqual(snapshot(self.root), before)

    def test_reordered_and_corrupted_records_require_a_verified_parent(self):
        for name in ORDER:
            self.teach(name)
        original = self.history.read_bytes()
        # Whole independent families can change places. A step cannot
        # precede its own parent, even when a different parent is available.
        for order, available in [
            ([1, 3, 0, 2], ORDER),
            ([1, 2, 0, 3], (SUM, PRODUCT, PRODUCT_STEP)),
            ([0, 1, 0, 3], (SUM, PRODUCT, PRODUCT_STEP)),
        ]:
            with self.subTest(order=order):
                state = packed(original)
                records = field(state, "history")
                records[1] = [records[1][i] for i in order]
                save(self.history, state)
                if available != ORDER:
                    self.assertIn("cannot verify", self.ask("Grid procedure"))
                self.predictions(*available)

        state = packed(original)
        records = field(state, "history")[1]
        field(records[0], "checks")[1] = field(records[1], "checks")[1]
        save(self.history, state)
        self.predictions(PRODUCT, PRODUCT_STEP)

        # A verified program from another family is not evidence for this step.
        state = packed(original)
        records = field(state, "history")[1]
        field(records[2], "program")[1] = field(records[3], "program")[1]
        save(self.history, state)
        self.predictions(SUM, PRODUCT, PRODUCT_STEP)

        self.history.write_bytes(original)
        path = self.profile / f"grid_table_new-{SUM_STEP}.state"
        study = packed(path.read_bytes())
        field(study, "generation")[1] = 1
        save(path, study)
        self.predictions(SUM, PRODUCT, PRODUCT_STEP)


if __name__ == "__main__":
    unittest.main()
