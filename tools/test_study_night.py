"""Opted-in station experiments must reach the real Mind worker before sleep."""
import json
from pathlib import Path
import shutil
import subprocess
import sys
import unittest

from test_object_chat import ManagedChat, STATIONS


ROOT = Path(__file__).resolve().parents[1]
CHAT = NIGHT = COMPILER = None
if __name__ == "__main__":
    if len(sys.argv) < 4:
        raise SystemExit("usage: test_study_night.py CHAT DISCOVERYNIGHT PIC")
    CHAT, NIGHT, COMPILER = (Path(arg).resolve() for arg in sys.argv[1:4])
    del sys.argv[1:4]
NAME = "chat:walk from @a to @b"
TRACE = "Body study trace"


@unittest.skipUnless(CHAT, "supply native chat, discoverynight and the compiler")
class StudyNight(ManagedChat):
    binary = CHAT

    def setUp(self):
        super().setUp()
        # Chat compiles Mind inside this checkout and joins it on EOF.
        for folder in ("src", "examples"):
            shutil.copytree(ROOT / folder, self.root / folder)
        shutil.copy2(COMPILER, self.root / "out" / ("pic" + COMPILER.suffix))
        self.profile = self.state.parent
        self.journal = self.profile / "demonstrations.txt"
        (self.profile / "pi.genome").write_text(
            "days 1\nattempts 0\ncap 64\nshards 1\ndreams 0\nnightwords 0\n")

    def night(self, command):
        # A fresh chat process reads the persisted settings each time.
        with self.store.session():
            out = subprocess.check_output([CHAT], cwd=self.root, input=command+"\n",
                                          text=True, timeout=120)
        self.assertRegex(out, r"Job \d+ \(mind\) done\.")
        self.assertNotIn("Checkpoint unavailable", out)
        return out

    def episodes(self):
        lines = (self.profile / "pi_episodes.txt").read_text().splitlines()
        return {row[0]: row[1] for row in map(json.loads, lines)}

    def observations(self):
        if not self.journal.exists():
            return []
        return [s for s in self.journal.read_text().splitlines() if "|body-energy|" in s]

    def check_softwell(self):
        # Exercise a separate machine with the chat evidence alone. The
        # managed profile must remain intact while one reading is challenged.
        root = self.root / "machine"
        profile = root / ".pi-profile"
        profile.mkdir(parents=True)
        (root / "out").mkdir()
        for name in ("active", "cognition.txt", "demonstrations.txt"):
            shutil.copy2(self.profile / name, profile / name)
        (profile / "discovery-test").write_bytes(b"1\n")
        changed = root / "changed.txt"
        changed.write_bytes(self.journal.read_bytes()+b"\nanswer|walk from 2 to 5||99|end\n")
        out = subprocess.check_output([NIGHT, "practice", changed.name], cwd=root,
                                      text=True, timeout=180)
        report = json.loads(out.splitlines()[-1])
        saved = {row[0] for row in report["database"]}
        self.assertIn(NAME, saved)
        self.assertEqual(report["restored_after_rebuild"], len(saved))
        self.assertEqual({r[0] for r in report["after_withdrawal"]}, saved - {NAME})

    def test_study_before_sleep_reaches_mind_and_survives_rollback(self):
        self.chat("Body episode 4 0 1", "Body curiosity on")
        first = self.night("Sleep")
        self.assertIn("I studied walking energy", first)
        # Inspect the worker's saved result before asking any numeric
        # question. A later chat query must not be what teaches Mind.
        episodes = self.episodes()
        self.assertIn(NAME, episodes, first)
        episode = episodes[NAME]
        proof, stations = map(json.loads, self.inspect(TRACE, STATIONS))
        self.assertTrue(proof["verified"])
        self.assertEqual(proof["observations"], 6)
        self.assertEqual(len(proof["trials"]), 6)
        self.assertEqual([v["to"] for v in stations["visits"]], [3, 1, 2, 3, 5, 2])
        rows = self.observations()
        self.assertEqual((len(rows), len(set(rows))), (6, 6))
        self.assertFalse(any("|walk from 2 to 9|" in row for row in rows))
        self.check_softwell()

        self.inspect("Checkpoint Pi")
        mind = self.profile / "pi_mind.state"
        before = mind.read_bytes()
        body = self.state.read_bytes()
        repeat = self.night("Live a day")
        self.assertNotIn("I studied walking energy", repeat)
        self.assertEqual(self.state.read_bytes(), body)
        self.assertEqual(self.observations(), rows)
        self.assertEqual(self.episodes()[NAME], episode)
        self.assertNotEqual(mind.read_bytes(), before)

        # A new pair tests transfer without adding another training row.
        self.assertIn("exceeds", self.inspect("Body visit 9 within 13")[0])
        self.assertIn("Spent 14 of 14", self.chat("Body visit 9 within 14")[0])
        self.assertEqual(self.observations(), rows)
        self.chat("Body curiosity off", "Rollback Pi")
        self.assertEqual(self.state.read_bytes(), body)
        self.assertEqual(mind.read_bytes(), before)
        self.assertEqual(self.episodes()[NAME], episode)
        self.assertEqual(json.loads(self.inspect(TRACE)[0]), proof)
        self.assertIn("Body curiosity on", self.inspect("Body curiosity status")[0])

    def test_sleep_checks_an_episode_pack_without_teaching_flat_walking(self):
        self.chat("Body episode 1 0 1", "Body terrain plain 3", "Body curiosity on")
        self.night("Sleep")
        proof, stops = map(json.loads, self.inspect(TRACE, STATIONS))
        self.assertEqual(proof["verified"], 1)
        first, check = proof["trials"]
        self.assertEqual((first["from"], first["to"], first["spent"]), (1, 2, 5))
        self.assertEqual(first["forecasts"], [])
        self.assertEqual(check["from"], 2)
        distance = abs(check["to"] - check["from"])
        self.assertGreaterEqual(distance, 2)
        self.assertEqual((check["forecasts"], check["spent"]), ([5 * distance], 5 * distance))
        self.assertEqual([v["to"] for v in stops["visits"]], [2, check["to"]])
        self.assertEqual(self.observations(), [])
        self.assertNotIn(NAME, self.episodes())

    def test_both_switches_must_allow_automatic_visits(self):
        self.chat("Body episode 4 0 1")
        for controls, status in [((), "Body curiosity off"),
                                 (("Body curiosity on", "Curiosity off"), "paused"),
                                 (("Body curiosity off", "Curiosity on"), "Body curiosity off")]:
            with self.subTest(controls=controls):
                if controls:
                    self.chat(*controls)
                self.assertIn(status, self.inspect("Body curiosity status")[0])
                before = self.state.read_bytes()
                self.assertNotIn("I studied walking energy", self.night("Sleep"))
                self.assertEqual(self.state.read_bytes(), before)
                self.assertEqual(self.observations(), [])
                self.assertNotIn(NAME, self.episodes())
        # A pending demonstration cannot be consumed by starting a job.
        question = self.chat("Body curiosity on",
                             "Example: difference 5 units and 2 units => 5 - 2",
                             "Example: count 3 beads with 3 charms => 0",
                             "count 8 beads with 4 charms")[-1]
        self.assertIn("Two or more calculations fit", question)
        self.assertNotIn("I studied walking energy", self.night("Live a day"))
        self.assertEqual(self.observations(), [])
        pending, cancelled = self.inspect("What do you need?", "Cancel")
        self.assertIn(pending, question)
        self.assertIn("cancelled", cancelled)
        self.assertIn("I studied walking energy", self.night("Live a day"))
        self.assertIn(NAME, self.episodes())


if __name__ == "__main__":
    unittest.main()
