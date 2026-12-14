"""Exercise history ownership and policy selection with a one-state repair."""
from contextlib import closing
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from profile_checkpoint import CheckpointError, encoded
from repair_memory import repair_history
from trace_transfer import cost_aware_transfer


class RepairHistory(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        (self.root / "out").mkdir()
        self.profile = self.root / ".pi-profile"
        self.profile.mkdir()
        self.marker = self.profile / "active"
        self.lease = self.root / ".pi-checkpoints/SESSION"
        self.lease.parent.mkdir()
        self.observed = []

    def transfer(self, path, *, diagnostic=True, observer=None, budget=10):
        def observe(trace):
            self.observed.append(trace)
            if observer:
                observer()
            return {"goal": 0}

        return cost_aware_transfer(None, [[0, 0]], ["a"], [({"goal": 0}, 0), ({"goal": 1}, 1)],
                                   observe, 1, budget, [], path, diagnostic)

    def test_concurrent_pair_invalidates_only_its_own_context(self):
        for budget in (10, 11):
            with self.subTest(budget=budget):
                path = self.root / f"trial{budget}.sqlite"
                committed = []

                def concurrent():
                    if not committed:
                        committed.append(self.transfer(path, budget=budget))

                if budget == 10:
                    with self.assertRaisesRegex(ValueError, "evidence changed"):
                        self.transfer(path, observer=concurrent)
                else:
                    self.assertEqual(self.transfer(path, observer=concurrent)["prior_tasks"], 0)
                self.assertEqual(committed[0]["prior_tasks"], 0)
                self.assertEqual(self.transfer(path)["prior_tasks"], 1)

    def test_valid_cost_or_diagnostic_changes_cannot_publish_a_stale_choice(self):
        for diagnostic, update in ((False, "UPDATE costs SET library=1"),
                                   (True, "UPDATE diagnostic_cases SET bits='1000'")):
            with self.subTest(update=update):
                path = self.root / f"trial{diagnostic}.sqlite"
                self.transfer(path, diagnostic=diagnostic)

                def revise():
                    with closing(sqlite3.connect(path)) as db, db:
                        db.execute(update)

                with self.assertRaisesRegex(ValueError, "evidence changed"):
                    self.transfer(path, observer=revise)
                result = self.transfer(path)
                self.assertEqual(result["prior_tasks"], 1)
                if not diagnostic:
                    self.assertEqual(result["strategy"], "library")

    def test_observer_cannot_redirect_a_relative_history_or_recreate_a_deleted_one(self):
        previous = Path.cwd()
        try:
            os.chdir(self.root)
            self.transfer("study.sqlite", observer=lambda: os.chdir(self.root / "out"))
        finally:
            os.chdir(previous)
        self.assertFalse((self.root / "out/study.sqlite").exists())
        path = self.root / "study.sqlite"
        self.assertEqual(self.transfer(path)["prior_tasks"], 1)
        with self.assertRaises(sqlite3.OperationalError):
            self.transfer(path, observer=lambda: path.unlink(missing_ok=True))
        self.assertFalse(path.exists())

    def test_chat_uses_the_owned_profile_without_touching_standalone_costs(self):
        standalone = repair_history(self.root)
        self.transfer(standalone)
        before = standalone.read_bytes()
        self.marker.write_bytes(b"1")
        active = repair_history(self.root)
        self.lease.write_bytes(encoded({"token": "owner"}))
        config = dict(actions=["a"], bound=1, budget=10, patterns=[], target=[[0, 0]], source=[[0, 0]])
        (self.root / "out/repair_test.json").write_text(json.dumps(config))
        # The one-state family is verified locally and needs no native fallback.
        (self.root / "out" / ("heed.exe" if os.name == "nt" else "heed")).touch()
        script = Path(__file__).resolve().with_name("chat_repair.py")

        def chat(token):
            return subprocess.run([sys.executable, "-B", script, "test"], cwd=self.root, timeout=15,
                                  env=dict(os.environ, PI_SESSION_TOKEN=token), capture_output=True, text=True)

        self.assertNotEqual(chat("expired").returncode, 0)
        self.assertFalse(active.exists())
        for prior in (0, 1):
            result = chat("owner")
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn(f"{prior} prior verified comparisons.", result.stdout)
        self.assertTrue(active.exists())
        self.assertEqual(standalone.read_bytes(), before)

    def test_only_owned_history_is_available_beside_independent_trials(self):
        standalone = repair_history(self.root)
        self.assertEqual(self.transfer(standalone)["prior_tasks"], 0)
        self.marker.write_bytes(b"1\n")
        active = repair_history(self.root)
        self.assertNotEqual(standalone, active)
        self.lease.write_bytes(encoded({"token": "owner"}))
        with patch.dict(os.environ, PI_SESSION_TOKEN="other"):
            for path in (standalone, active, self.lease.parent / "trial.sqlite"):
                with self.assertRaises(CheckpointError):
                    self.transfer(path)
            self.assertFalse(active.exists())
            self.assertEqual(self.transfer(self.root / "study.sqlite")["prior_tasks"], 0)
        with patch.dict(os.environ, PI_SESSION_TOKEN="owner"):
            self.assertEqual(self.transfer(active)["prior_tasks"], 0)
            for path in (standalone, self.profile / "alternate.sqlite"):
                with self.assertRaises(CheckpointError):
                    self.transfer(path)
            self.assertEqual(self.transfer(active, diagnostic=False)["prior_tasks"], 1)
            self.assertEqual(self.transfer(active)["prior_tasks"], 2)

    def test_lease_is_checked_again_after_observations(self):
        self.marker.write_bytes(b"1")
        path = repair_history(self.root)

        def take_lease():
            self.lease.write_bytes(encoded({"token": "other"}))

        def change_session():
            take_lease()
            os.environ["PI_SESSION_TOKEN"] = "other"

        for budget, observer in ((10, take_lease), (10, change_session), (1, change_session)):
            self.lease.write_bytes(encoded({"token": "old"}))
            with patch.dict(os.environ, PI_SESSION_TOKEN="old"), self.assertRaises(CheckpointError):
                self.transfer(path, observer=observer, budget=budget)
        self.lease.unlink()
        self.assertEqual(self.transfer(path)["prior_tasks"], 0)

    def test_linked_history_cannot_alias_a_live_or_archived_database(self):
        self.marker.write_bytes(b"1")
        target = repair_history(self.root)
        self.transfer(target)
        alias = self.root / "standalone.sqlite"
        try:
            os.link(target, alias)
        except OSError as exc:
            self.skipTest(str(exc))
        with self.assertRaises(CheckpointError):
            self.transfer(alias)
        alias.unlink()
        self.lease.write_bytes(encoded({"token": "other"}))
        try:
            alias.symlink_to(self.profile, target_is_directory=True)
        except OSError as exc:
            self.skipTest(str(exc))
        with patch.dict(os.environ, PI_SESSION_TOKEN="old"), self.assertRaises(CheckpointError):
            self.transfer(alias / target.name)

    def test_invalid_costs_and_diagnostics_are_rejected_before_observation(self):
        for index, update in enumerate([
            "costs SET library=-1", "costs SET tasks=0", "costs SET ordinary=11",
            "costs SET tasks=1.5", "diagnostic_cases SET bits='0'",
            "diagnostic_cases SET bits='000x'", "diagnostic_cases SET tasks=2",
            "diagnostic_cases SET library=1", "diagnostic_cases SET ordinary=-1",
        ]):
            with self.subTest(update=update):
                path = self.root / f"trial{index}.sqlite"
                self.transfer(path)
                with closing(sqlite3.connect(path)) as db, db:
                    db.execute("UPDATE " + update)
                before = path.read_bytes()
                self.observed.clear()
                with self.assertRaises(ValueError):
                    self.transfer(path)
                self.assertFalse(self.observed)
                self.assertEqual(path.read_bytes(), before)


if __name__ == "__main__":
    unittest.main()
