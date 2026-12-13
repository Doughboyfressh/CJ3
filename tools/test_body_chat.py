"""Run native body conversations in disposable profiles on either host."""
import hashlib
import json
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest

from profile_checkpoint import ProfileStore


CHAT = Path(sys.argv.pop(1)).resolve() if __name__ == "__main__" else None


def signed(payload):
    digest = list(struct.unpack(">8I", hashlib.sha256(payload.encode()).digest()))
    return f"pi-body-1\n{digest}\n{payload}".encode()


@unittest.skipUnless(CHAT, "supply native chat")
class BodyChat(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        (self.root / "out").mkdir()
        profile = self.root / ".pi-profile"
        profile.mkdir()
        (profile / "active").write_bytes(b"1\n")
        self.state = profile / "body.state"

    def chat(self, *lines):
        output = subprocess.check_output([CHAT], cwd=self.root, timeout=45,
                                         input=("\n".join(lines) + "\n").encode())
        replies = output.decode().splitlines()
        self.assertTrue(replies[-1].startswith("Goodbye."))
        return replies[:-1]

    def test_unknown_and_invalid_requests_do_not_move(self):
        predict, choose, *_ = self.chat("Body predict 5", "Body choose 5 8", "Body start 0 1",
                                       "Body start 1 13", "Body grip", "Body name early")
        self.assertIn("Unknown", predict)
        self.assertIn("did not move", choose)
        self.assertFalse(self.state.exists())
        self.chat("Body explore")
        before = self.state.read_bytes()
        predict, choose = self.chat("Body predict 8", "Body choose 7 8")
        self.assertIn("Unknown", predict)
        self.assertIn("did not move", choose)
        self.assertEqual(self.state.read_bytes(), before)

    def test_restarted_choice_and_reason(self):
        self.assertIn("limit is 6 units", self.chat("Body learn")[0])
        yes, no, why, choose, sense = self.chat("Body predict 5", "Body predict 8", "Why?",
                                               "Body choose 8 5", "Body sense")
        self.assertIn("liftable", yes)
        self.assertIn("too heavy", no)
        self.assertIn("6 units lifted", why)
        self.assertIn("7 units overload", why)
        self.assertIn("chose 5", choose)
        self.assertEqual(json.loads(sense)["effort"], 5)
        self.assertEqual(self.chat("Body sense"), [sense])
        self.assertIn("chose 6", self.chat("Body choose 2 6")[0])

    def test_ground_words_in_both_outcomes(self):
        self.chat("Body start 4 6", "Body auto", "Body name سهل",
                  "Body start 7 7", "Body auto", "Body name 重い")
        before = self.state.read_bytes()
        results = self.chat("Body means سهل 4", "Body means سهل 11", "Body means 重い 12",
                            "Body means 重い 5", "Body name سهل", "Body means unseen 9")
        self.assertEqual([r.split()[0] for r in results[:4]], ["Yes.", "No.", "Yes.", "No."])
        self.assertIn("already", results[4])
        self.assertIn("no grounded", results[5])
        self.assertEqual(self.state.read_bytes(), before)

    def test_fatigue_does_not_change_rested_evidence(self):
        self.chat("Body start 12 6", "Body auto")
        memory = self.chat("Body memory")
        self.chat("Body lower", "Body lift")
        tired, refusal = self.chat("Body sense", "Body name tired")
        self.assertEqual(json.loads(tired)["event"], "exhausted")
        self.assertIn("rested", refusal)
        self.assertEqual(self.chat("Body memory"), memory)
        outcome, trace = self.chat("Body auto", "Body trace")
        frames = json.loads(trace)["frames"]
        self.assertIn("lifted", outcome)
        self.assertIsNone(frames[0]["sense"]["target"])
        self.assertEqual(frames[0]["sense"]["sound"], 1)
        self.assertIn("rest", [f["action"] for f in frames])
        self.assertEqual(frames[-1]["sense"]["raised"], 1)
        self.assertEqual(frames[-2]["sense"]["fresh"], 1)
        self.assertGreater(frames[-1]["steps"], 0)
        self.assertEqual(self.chat("Body memory"), memory)

    def test_bad_proofs_are_never_replaced(self):
        self.chat("Body start 1 4", "Body reach", "Body grip", "Body lift")
        valid = self.state.read_bytes()
        self.assertEqual(signed(valid.decode().split("\n", 2)[2]), valid)
        invalid = [valid[:-1], valid + b"x", b"x" * 16385,
                   signed("trial 1 4 reach grip\nnow 1 4"),
                   signed("now 1 4 unknown"), signed("now 1 4" + " rest" * 65),
                   signed("name 8 heavy\nnow 1 4"), signed("now 1 4\nnow 1 4")]
        for blob in invalid:
            with self.subTest(start=blob[:48]):
                self.state.write_bytes(blob)
                for reply in self.chat("Body memory", "Body learn"):
                    self.assertIn("could not verify", reply)
                self.assertEqual(self.state.read_bytes(), blob)

    def test_checkpoint_restores_evidence_word_and_current_pose(self):
        tools = Path(__file__).resolve().parent
        try:
            (self.root / "tools").symlink_to(tools, target_is_directory=True)
        except OSError:
            shutil.copytree(tools, self.root / "tools")
        with ProfileStore(self.root).session():
            saved = self.chat("Body explore", "Body name whirr", "Checkpoint Pi")
            self.assertIn("Pi checkpoint saved", "\n".join(saved))
            before = self.state.read_bytes()
            original = self.chat("Body sense", "Body memory")
            self.chat("Body learn", "Body name thump")
            self.assertNotEqual(self.state.read_bytes(), before)
            restored = self.chat("Rollback Pi", "Body sense", "Body memory")
            self.assertEqual(self.state.read_bytes(), before)
            self.assertEqual(restored[-2:], original)
            self.assertIn("whirr", restored[-1])
            self.assertNotIn("thump", restored[-1])


if __name__ == "__main__":
    unittest.main()
