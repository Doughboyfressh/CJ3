"""Replay the prior release and reject inconsistent adaptive histories."""
import json
from pathlib import Path
import sys
import unittest

from test_body_chat import signed
from test_object_chat import ManagedChat, OBJECTS, STATIONS
from test_trust_chat import AWAY, MISSES, ROTATE, SETUP, TRUST


CHAT = Path(sys.argv.pop(1)).resolve() if __name__ == "__main__" and len(sys.argv) > 1 else None

# Captured from main at be3e5a2. This search tried an incorrect clue.
# Its six stops must remain a fixed-policy history after an upgrade.
LEGACY = """rack 8 3 11 6 1 9 4 12 5 2 10 7 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
touch 28 2 3
call luna
touch 39 6 9
call sol
touch 52 12 7
swap 2 6
swap 6 1
find luna
touch 70 2 9
touch 81 6 8
touch 89 5 1
touch 97 4 6
touch 105 3 11
touch 114 1 3
verb busca luna
now episode 2 0 1 26 -1 0 1 1 2 0 0 1 / route visit 2 4 0 visit 2 6 0 hunt 1 10 0 hunt 2 4 0 hunt 1 1 0 hunt 1 1 0 hunt 1 1 0 hunt 1 2 0 end"""


def journal(payload, version=5):
    return signed(payload).replace(b"pi-body-1", f"pi-body-{version}".encode(), 1)


@unittest.skipUnless(CHAT, "supply native chat")
class TrustHistory(ManagedChat):
    binary = CHAT

    def test_old_searches_remain_frozen_in_a_mixed_journal(self):
        previous = journal(LEGACY, 4)
        self.state.write_bytes(previous)
        trust, scene, frames = self.inspect(TRUST, STATIONS, "Body trace")
        self.assertEqual(json.loads(trust), dict(hits=0, total=0, samples=[], last=None))
        self.assertEqual([v["to"] for v in json.loads(scene)["visits"]], [6, 12, 2, 6, 5, 4, 3, 1])
        self.assertIn("saved", self.chat("Checkpoint Pi")[0])
        self.chat("Body do busca sol")
        current = self.state.read_bytes()
        self.assertTrue(current.startswith(b"pi-body-5\n"))
        self.assertIn(b"\nfind luna\n", current)
        self.assertIn(b"\nplan do busca sol\n", current)
        after, replay = self.inspect(TRUST, "Body trace")
        self.assertEqual(after, trust)
        self.assertEqual(json.loads(replay)["frames"][:115], json.loads(frames)["frames"])
        self.chat("Rollback Pi")
        self.assertEqual(self.state.read_bytes(), previous)
        self.assertEqual(self.inspect(TRUST, STATIONS, "Body trace"), [trust, scene, frames])

    def reject(self, changes, version=5):
        before = self.state.read_bytes()
        payload = before.decode().split("\n", 2)[2]
        for old, new in changes:
            self.assertIn(old, payload)
            payload = payload.replace(old, new, 1)
        altered = journal(payload, version)
        self.assertNotEqual(altered, before)
        self.state.write_bytes(altered)
        try:
            for response in self.inspect(TRUST, "Body find luna", "Body visit 3"):
                self.assertIn("could not verify", response)
        finally:
            self.state.write_bytes(before)

    def test_saved_evidence_must_support_the_actual_motion(self):
        self.chat(*SETUP, *MISSES, *MISSES, *ROTATE, "Body find luna")
        original = self.inspect(TRUST, OBJECTS, STATIONS)
        self.assertEqual(json.loads(original[0])["last"]["clue"], 0)
        self.reject([], 4)
        row = "case 3 6 6 8"
        for old, new in (
            ("trust 2", "trust 1"), ("trust 2", "trust 9"), ("trust 2", "trust 02"),
            (row, "case 3 6 1 8"),  # neither proposed station nor requested mark
            (row, "case 3 6 6 0"), (row, "case 3 6 6 13"),
            (row, "case 9 6 6 8"),  # mark 9 has no name in this history
            (row, "case 3 6 6 3"),  # a hit would have changed the plan
            ("plan find luna", "find luna"), ("plan find luna", "plan call luna"),
            ("plan find luna", "plan find luna\n" + row),
        ):
            with self.subTest(change=new):
                self.reject([(old, new)])
        self.assertEqual(self.inspect(TRUST, OBJECTS, STATIONS), original)

    def test_snapshot_survives_calibration_and_closes_active_decision(self):
        self.chat("Body learn", *SETUP, *ROTATE, "Body find luna")
        prior = json.loads(self.inspect(TRUST)[0])
        self.assertEqual(prior["last"]["result"], "miss")
        self.chat("Body adapt 5")
        archived = json.loads(self.inspect(TRUST)[0])
        self.assertEqual(archived, dict(prior, last=None))
        self.chat("Body adapt 6", AWAY)
        self.assertEqual(json.loads(self.inspect(TRUST)[0]), archived)


if __name__ == "__main__":
    unittest.main()
