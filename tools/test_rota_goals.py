"""Exercise native request-driven research using isolated profile restarts."""
from pathlib import Path
import shutil
import sys
import tempfile
import unittest

from benchmark_costs import invoke
from benchmark_grids import MEASUREMENTS

ROOT = Path(__file__).resolve().parents[1]
CHAT = Path(sys.argv.pop(1)).resolve()
ASK = "Schedule rota dispatch | wrap stack load"
SOLVE = ASK.replace("Schedule", "Solve")
PLAN = "Scheduled 58 minutes. wrap=cal stack=ben load=dee."
JOINT = "Scheduled 87 minutes. stack=ben load=cal wrap=dee."


class Goals(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root = Path(work.name)
        self.tables = self.root / MEASUREMENTS
        self.tables.mkdir(parents=True)
        for name in ("studio.grid", "lofts.grid", "rentals.grid", "panels.grid",
                     "workshop.rota", "boards.grid", "dispatch.rota"):
            shutil.copyfile(ROOT / MEASUREMENTS / name, self.tables / name)
        self.profile = self.root / ".pi-profile"
        self.profile.mkdir()
        (self.profile / "active").write_text("1\n")
        self.pending = self.profile / "rota_request.state"

    def chat(self, *turns):
        return invoke(self.root, CHAT, turns=turns)[0].removesuffix("Goodbye. I know 0 facts.\n").strip()

    def saved(self):
        return {p.name: p.read_bytes() for p in self.profile.glob("*.state")
                if p.name.startswith(("grid_", "rota_", "cost_"))}

    def test_ordinary_goal_excludes_renamed_targets_and_replays_without_writes(self):
        shutil.copyfile(self.tables / "studio.grid", self.tables / "twin.grid")
        shutil.copyfile(self.tables / "dispatch.rota", self.tables / "copy.rota")
        report = self.chat(ASK, "Why?")
        self.assertEqual(report.splitlines()[0], PLAN)
        self.assertIn("I kept rota/dispatch out", report)
        self.assertIn("I used the rule from rota/workshop", report)
        self.assertIn("An exception could change", report)
        status = self.chat("Method status")
        self.assertIn("4 methods", status)
        self.assertNotIn("rota/dispatch", status)
        self.assertNotIn("rota/copy", status)
        before = self.saved()
        self.assertEqual(self.chat(ASK), PLAN)
        self.assertEqual(self.saved(), before)
        self.chat("Rollback grid search")
        rolled_back = self.saved()
        self.assertIn("cannot", self.chat(ASK))
        self.assertEqual(self.saved(), rolled_back)

    def test_curiosity_off_requires_explicit_solve(self):
        self.chat("Curiosity off")
        self.assertIn("cannot", self.chat(ASK))
        self.assertFalse(self.saved())
        self.assertEqual(self.chat(SOLVE), PLAN)
        self.assertFalse(self.pending.exists())

    def test_restart_and_resume_when_independent_validation_arrives(self):
        path = self.tables / "boards.grid"
        data = path.read_bytes()
        path.unlink()
        shutil.copyfile(self.tables / "dispatch.rota", self.tables / "also.rota")
        self.assertIn("Resume rota", self.chat(SOLVE))
        self.assertEqual(set(self.saved()), {"rota_request.state"})
        path.write_bytes(data)
        self.assertEqual(self.chat("Resume rota"), PLAN)
        self.assertFalse(self.pending.exists())
        self.assertIn("cannot find", self.chat("Resume rota"))

    def test_changed_source_or_corrupt_request_requires_a_new_decision(self):
        (self.tables / "boards.grid").unlink()
        self.assertIn("Resume rota", self.chat(SOLVE))
        before = self.pending.read_bytes()
        self.assertIn("previous pending", self.chat("Solve rota dispatch | load"))
        target = self.tables / "dispatch.rota"
        target.write_bytes(target.read_bytes().replace(b"ada tag 24", b"ada tag 25"))
        self.assertIn("changed rota", self.chat("Resume rota"))
        self.assertEqual(self.pending.read_bytes(), before)
        self.pending.write_bytes(before + b"?")
        self.assertIn("cannot verify the pending", self.chat("Resume rota"))
        self.assertIn("Cleared", self.chat("Cancel rota"))
        self.assertFalse(self.saved())

    def test_a_short_study_does_not_hide_the_need_for_a_longer_procedure(self):
        # The core has four three-cell checks. Reaching the last job
        # from worker a requires five steps through b and d.
        graph = [f"{w} {j} {x*y}" for w, x in zip("abc", (2, 3, 4))
                 for j, y in zip("pqr", (7, 9, 11))]
        graph += ["b extra 15", "d extra 25", "d final 30", "e final 36"]
        (self.tables / "tail.rota").write_text("minutes\n" + "\n".join(graph) + "\n")
        (self.tables / "dispatch.rota").unlink()
        study = self.chat("Learn grid search from panels", "Study rota tail")
        self.assertIn("Verified rota tail with generation 1", study)
        self.assertIn("cannot cover", self.chat("Schedule rota tail | final"))
        self.assertEqual(self.chat("Solve rota tail | final"), "Scheduled 12 minutes. final=a.")

    def test_bad_jobs_and_setup_syntax_create_no_pending_request(self):
        for bad in ("wrap wrap", "wrap missing", "wrap | setup ../prep", "wrap | extra"):
            self.assertIn("cannot", self.chat("Solve rota dispatch | " + bad))
        self.assertFalse(self.saved())

    def test_demo_recovers_missing_setup_meter_and_preserves_the_original_order_request(self):
        benches = self.root / "examples/native/benches"
        benches.mkdir(parents=True)
        demo = (ROOT / "examples/autonomy.in").read_text().splitlines()
        self.assertIn("Resume rota", self.chat(demo[0]))
        self.assertTrue(self.pending.exists())
        prior = self.saved()["grid_search.state"]
        for meter in (ROOT / "examples/native/benches").glob("prep-*.jobs"):
            shutil.copyfile(meter, benches / meter.name)
        self.assertEqual(self.chat("Resume rota"), JOINT)
        self.assertFalse(self.pending.exists())
        self.assertEqual(self.saved()["grid_search.state"], prior)
        self.assertEqual(len(list(self.profile.glob("cost_prep-*.state"))), 7)
        before = self.saved()
        report = self.chat(*demo)
        self.assertEqual(report.splitlines()[0], JOINT)
        self.assertIn("compared 6 job orders", report)
        self.assertIn("prep-ben.jobs", report)
        self.assertEqual(self.saved(), before)


if __name__ == "__main__":
    unittest.main()
