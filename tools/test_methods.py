"""Test autonomous native experiments, admission, evidence replay and rollback."""
import json
from pathlib import Path
import shutil
import sys
import tempfile
import unittest

from benchmark_costs import invoke
from benchmark_grids import MEASUREMENTS, snapshot

ROOT = Path(__file__).resolve().parents[1]
CHAT, CHECK = [Path(sys.argv.pop(1)).resolve() for _ in range(2)]
LEARN = "Learn grid search from panels"
TRANSFER = "Research methods from rota/workshop | grid/boards"
ASK = "Predict grid boards | slim ecru"
SCHEDULE = "Schedule rota dispatch | wrap stack load"
OPTIMUM = "Scheduled 58 minutes. wrap=cal stack=ben load=dee."


class Experiments(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root = Path(work.name)
        self.tables = self.root / MEASUREMENTS
        self.tables.mkdir(parents=True)
        for name in ("studio.grid", "lofts.grid", "rentals.grid", "panels.grid",
                     "workshop.rota", "boards.grid", "dispatch.rota"):
            shutil.copyfile(ROOT / MEASUREMENTS / name, self.tables / name)
        (self.root / ".pi-profile").mkdir()
        (self.root / ".pi-profile/active").write_text("1\n")

    def chat(self, *lines):
        return invoke(self.root, CHAT, turns=lines)[0].removesuffix("Goodbye. I know 0 facts.\n")

    def check(self, name, limit):
        return json.loads(invoke(self.root, CHECK, "grid", name, str(limit))[0])

    def test_automatic_curriculum_finds_both_families_and_restarts(self):
        self.assertIn("Promoted 4 methods.", self.chat("Research methods"))
        self.assertEqual(set(snapshot(self.root)), {"grid_search.state"})
        before = snapshot(self.root)
        status = self.chat("Method status")
        self.assertIn("Two rules are active.", status)
        self.assertIn("grid/boards using rota/workshop", status)
        self.assertIn("grid/rentals using grid/lofts", status)
        self.assertIn("Search unchanged", self.chat("Research methods"))
        self.assertEqual(snapshot(self.root), before)
        self.chat("Study grid boards", "Study grid rentals", "Study rota dispatch")
        self.assertEqual(self.chat(ASK), "Estimated 44 cm2.\n")
        self.assertEqual(self.chat("Predict grid rentals | maple friday"), "Estimated 67 credits.\n")
        self.assertEqual(self.chat(SCHEDULE), OPTIMUM+"\n")

    def test_new_source_improves_both_tasks_but_study_still_required(self):
        self.chat(LEARN)
        before = snapshot(self.root)
        self.assertIn("5-cell path", self.chat("Study rota dispatch"))
        self.assertIn("cannot", self.chat("Study grid boards"))
        self.assertIn("Promoted 1 method.", self.chat(TRANSFER))
        self.assertIn("cannot", self.chat(ASK))
        self.assertIn("cannot", self.chat(SCHEDULE))
        self.chat("Study grid boards", "Study rota dispatch")
        self.assertIn(OPTIMUM, self.chat(SCHEDULE, "Why?"))
        self.assertIn("Estimated 44", self.chat(ASK))
        self.chat("Rollback grid search")
        self.assertEqual(snapshot(self.root)["grid_search.state"], before["grid_search.state"])
        self.assertNotIn("workshop", self.chat("Method status"))
        self.assertIn("cannot", self.chat(SCHEDULE))
        self.assertIn("cannot", self.chat(ASK))

    def test_reservations_and_budget_are_fixed_on_seven_cell_lesson(self):
        self.chat(LEARN)
        before = snapshot(self.root)
        plan = self.check("rota/workshop", 18)
        self.assertEqual(plan["width"], 7)
        self.assertEqual(plan["record"]["tried"], 18)
        self.assertIsNone(self.check("rota/workshop", 17)["record"])
        source = self.tables / "workshop.rota"
        raw = source.read_text()
        for key, actual in plan["record"]["checks"]:
            source.write_text(raw.replace(f"{key} {actual}\n", f"{key} {actual+1}\n"))
            failed = self.check("rota/workshop", 18)
            self.assertIsNone(failed["record"])
            for name in ("policy", "tree", "fit", "tests"):
                self.assertEqual(failed[name], plan[name])
            self.assertIn(f"predicted {actual} and measured {actual+1}", self.chat(TRANSFER))
            self.assertEqual(snapshot(self.root), before)

    def test_only_genuine_additional_coverage_counts(self):
        self.chat(LEARN)
        before = snapshot(self.root)
        dense = (self.tables / "panels.grid").read_text().replace("narrow", "long")
        (self.tables / "dense.grid").write_text(dense)
        self.assertIn("No independent gain", self.chat(TRANSFER.replace("boards", "dense")))
        source = (self.tables / "workshop.rota").read_text().splitlines()[1:]
        readings = [f"{v} {a} {b}" for a, b, v in map(str.split, reversed(source))]
        (self.tables / "copied.grid").write_text("grams\n"+"\n".join(readings)+"\n")
        self.assertIn("teaching table", self.chat(TRANSFER.replace("boards", "copied")))
        for bad in ("rota/workshop", "grid/panels", "grid/../studio",
                    "grid/rota/workshop", "grid/boards grid/boards"):
            self.assertNotIn("Promoted", self.chat(TRANSFER.replace("grid/boards", bad)))
        self.assertEqual(snapshot(self.root), before)

    def test_rejection_discards_the_whole_proposal_and_does_not_retry(self):
        # Even the two root proposals stay private when a transfer check fails.
        target = self.tables / "boards.grid"
        target.write_text(target.read_text().replace("99 large ecru", "100 large ecru"))
        self.assertIn("Search unchanged", self.chat("Research methods"))
        self.assertEqual(snapshot(self.root), {})
        self.assertIn("No learned", self.chat("Method status"))

    def test_previous_targets_are_rechecked_and_never_used_as_lessons(self):
        first = "Research methods from rota/workshop grid/panels | grid/boards"
        second = "Research methods from grid/lofts grid/studio | grid/rentals"
        self.assertIn("Promoted 2 methods.", self.chat(first))
        before = snapshot(self.root)
        self.assertIn("separate", self.chat("Research methods from grid/boards | grid/rentals"))
        target = self.tables / "boards.grid"
        # Evidence hashes include line endings. Keep the original bytes
        # so restoring an LF fixture on Windows also restores its digest.
        original = target.read_bytes()
        target.write_bytes(original.replace(b"cm2", b"cm"))
        self.assertIn("cannot verify earlier", self.chat("Method status"))
        self.assertIn("Search unchanged", self.chat(second))
        self.assertIn("Search unchanged", self.chat("Learn grid search from studio"))
        self.assertEqual(snapshot(self.root), before)
        target.write_bytes(original)
        self.assertIn("Promoted 2 methods.", self.chat(second))
        status = self.chat("Method status")
        self.assertIn("Now verified grid/rentals", status)
        self.assertIn("Now verified grid/boards", status)
        self.chat("Rollback grid search", "Rollback grid search")
        self.assertEqual(snapshot(self.root), before)

    def test_block_a_promotion_that_would_make_old_evidence_ambiguous(self):
        # The readings on this target are compatible with both arithmetic
        # families. Selecting it after learning both would be ambiguous.
        (self.tables / "tie.grid").write_text(
            "units\n10 a x\n10 a y\n10 a z\n15 b x\n15 b y\n15 b z\n20 a w\n40 c x\n")
        self.assertIn("Promoted 1 method.", self.chat("Research methods from grid/studio | grid/tie"))
        before = snapshot(self.root)
        self.assertIn("cannot retain earlier", self.chat(LEARN))
        self.assertIn("cannot retain earlier", self.chat("Research methods from grid/panels rota/workshop | grid/boards"))
        self.assertEqual(snapshot(self.root), before)

    def test_synthesize_from_nine_cells_and_apply_on_five(self):
        rows = ["minutes"]
        # Five disjoint length-five routes between worker hub and job end.
        # The four cycles yield nine-cell exercises with a shared tree.
        for i in range(5):
            for worker, rate, job, size in [
                ("hub", 3, f"a{i}", 5+i), (f"mid{i}", 7+i, f"a{i}", 5+i),
                (f"mid{i}", 7+i, f"b{i}", 17-i), (f"tail{i}", 19-i, f"b{i}", 17-i),
                (f"tail{i}", 19-i, "end", 23),
            ]:
                rows.append(f"{worker} {job} {rate*size}")
        (self.tables / "long.rota").write_text("\n".join(rows)+"\n")
        self.chat(LEARN)
        self.assertEqual(self.check("rota/long", 18)["width"], 9)
        output = self.chat("Research methods from rota/long | grid/boards")
        self.assertIn("Promoted 1 method.", output)
        self.assertIn("9-cell examples", output)
        self.assertIn("Estimated 44 cm2.", self.chat("Study grid boards", ASK))

    def test_explicit_demo(self):
        output = self.chat(*(ROOT / "examples/methods.in").read_text().splitlines())
        self.assertIn("Learned a reduction for 7-cell examples", output)
        self.assertIn(OPTIMUM, output)
        self.assertIn("28 + 18 + 12 = 58 minutes.", output)
        self.assertIn("Estimated 44 cm2.", output)


if __name__ == "__main__":
    unittest.main()
