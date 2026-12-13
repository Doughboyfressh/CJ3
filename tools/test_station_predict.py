"""Separate current episode evidence from the body's baseline calibration."""
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

from profile_checkpoint import ProfileStore


CHAT = Path(sys.argv.pop(1)).resolve() if __name__ == "__main__" and len(sys.argv) > 1 else None


@unittest.skipUnless(CHAT, "supply native chat")
class StationPredict(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        (self.root / "out").mkdir()
        profile = self.root / ".pi-profile"
        profile.mkdir()
        (profile / "active").write_bytes(b"1\n")
        self.state = profile / "body.state"
        scripts = self.root / "tools"
        scripts.mkdir()
        shutil.copy2(Path(__file__).with_name("profile_checkpoint.py"), scripts)
        self.store = ProfileStore(self.root)

    def chat(self, *lines):
        with self.store.session():
            output = subprocess.check_output(
                [CHAT], input="\n".join(lines) + "\n", cwd=self.root, encoding="utf-8", timeout=60)
        replies = output.splitlines()
        self.assertTrue(replies[-1].startswith("Goodbye."), output)
        self.assertEqual(len(replies) - 1, len(lines), output)
        return replies[:-1]

    def inspect(self, *lines):
        saved = self.state.read_bytes()
        replies = self.chat(*lines)
        self.assertEqual(self.state.read_bytes(), saved)
        return replies

    def test_requires_an_episode_and_one_valid_load(self):
        self.assertIn("No active lift episode", self.chat("Body current 6")[0])
        self.assertFalse(self.state.exists())
        self.chat("Body learn")
        current, baseline = self.inspect("Body current 6", "Body predict 6")
        self.assertIn("No active lift episode", current)
        self.assertIn("liftable", baseline)
        self.assertFalse(baseline.startswith("Baseline calibration. "))
        self.chat("Body episode 2 0 1")
        bad = ("", " 0", " 01", " -1", " 13", " x", " 2 trace")
        for reply in self.inspect(*("Body current" + suffix for suffix in bad)):
            self.assertIn("Body current LOAD", reply)

    def test_current_evidence_never_relabels_baseline_words(self):
        self.chat("Body learn", "Body start 1 6", "Body auto", "Body name easy",
                  "Body episode 2 1 5")
        yes, uncertain, no, why, baseline, word, reason = self.inspect(
            "Body current 1", "Body current 2", "Body current 6", "Why?",
            "Body predict 6", "Body means easy 6", "Why?")
        self.assertIn("I can lift 1 unit", yes)
        self.assertIn("unsure", uncertain)
        self.assertIn("too heavy", no)
        self.assertIn("between 1 and 5 units", why)
        for reply in (baseline, word):
            self.assertTrue(reply.startswith("Baseline calibration. "), reply)
            self.assertIn("liftable", reply)
        self.assertIn("Yes.", word)
        self.assertTrue(reason.startswith("Baseline calibration. "), reason)
        self.assertIn("limit is 6 units", reason)
        # An inspection must leave the original cargo decision available.
        delivered = json.loads(self.chat("Body next 6 trace")[0])
        self.assertEqual((delivered["choice"], delivered["lifted"]), (1, 1))
        self.assertEqual(self.inspect("Body current 2"), [uncertain])

    def test_route_evidence_survives_finish_travel_and_restart(self):
        self.chat("Body episode 2 1 3")
        self.assertIn("unsure", self.inspect("Body current 3")[0])
        self.chat("Body route 4 6 2")
        queries = ("Body current 3", "Body current 4", "Why?", "Body current 6")
        pending = self.inspect(*queries)
        self.assertIn("I can lift 3 units", pending[0])
        self.assertIn("unsure", pending[1])
        self.assertIn("between 3 and 5 units", pending[2])
        self.assertIn("too heavy", pending[3])
        self.chat("Body finish")
        self.assertEqual(self.inspect(*queries), pending)
        visit = json.loads(self.chat("Body visit 8 trace")[0])
        self.assertEqual((visit["at"], visit["bounds"]), (8, [3, 5]))
        self.assertEqual(self.inspect(*queries), pending)
        self.assertIn("between 3 and 5 units", self.inspect("Why?")[0])

    def test_fresh_episode_cannot_inherit_a_previous_overload(self):
        self.chat("Body episode 2 1 5", "Body route 4 6 2")
        no, why = self.inspect("Body current 3", "Why?")
        self.assertIn("too heavy", no)
        self.assertIn("between 1 and 2 units", why)
        self.chat("Body episode 2 2 5")
        yes, why, no = self.inspect("Body current 6", "Why?", "Body current 12")
        self.assertIn("I can lift 6 units", yes)
        self.assertIn("limit is 6 units", why)
        self.assertIn("too heavy", no)


if __name__ == "__main__":
    unittest.main()
