"""Exercise history ownership and policy selection with a one-state repair."""
from contextlib import closing
import os
from pathlib import Path
import sqlite3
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

    def transfer(self, path, *, diagnostic=True, observer=None):
        def observe(trace):
            self.observed.append(trace)
            if observer:
                observer()
            return {"goal": 0}

        return cost_aware_transfer(None, [[0, 0]], ["a"], [({"goal": 0}, 0), ({"goal": 1}, 1)],
                                   observe, 1, 10, [], path, diagnostic)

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

        self.lease.write_bytes(encoded({"token": "old"}))

        def take_lease():
            self.lease.write_bytes(encoded({"token": "other"}))

        with patch.dict(os.environ, PI_SESSION_TOKEN="old"), self.assertRaises(CheckpointError):
            self.transfer(path, observer=take_lease)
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
