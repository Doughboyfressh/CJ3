"""Exercise native changes of strength, retained words, and batch rehearsals."""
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


def signed(version, payload):
    digest = list(struct.unpack(">8I", hashlib.sha256(payload).digest()))
    return version + b"\n" + str(digest).encode() + b"\n" + payload


# A pre-adaptation profile with two words taught at the boundary. Reading
# this fixture also checks compatibility independently of the new writer.
LEGACY = signed(b"pi-body-1", (
    "trial 1 6 reach grip lift\ntrial 1 7 reach grip lift\n"
    "name 6 ligero\nname 7 重い\nnow 1 7 reach grip lift"
).encode())


@unittest.skipUnless(CHAT, "supply native chat")
class BodyAdaptChat(unittest.TestCase):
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
        data = ("\n".join(lines) + "\n").encode()
        output = subprocess.check_output([CHAT], input=data, cwd=self.root, timeout=60)
        replies = output.decode().splitlines()
        self.assertTrue(replies[-1].startswith("Goodbye."))
        return replies[:-1]

    def test_requires_an_estimate_and_valid_settings(self):
        replies = self.chat("Body adapt 4", "Body work 19", "Body audit")
        self.assertIn("Body learn", replies[0])
        self.assertIn("Body learn", replies[1])
        self.assertFalse(self.state.exists())
        self.chat("Body explore")
        before = self.state.read_bytes()
        self.assertIn("Body learn", self.chat("Body adapt 4")[0])
        self.assertEqual(self.state.read_bytes(), before)
        self.chat("Body learn")
        before = self.state.read_bytes()
        invalid = self.chat("Body adapt 0", "Body adapt 13", "Body adapt 3x",
                            "Body work 0 trace", "Body work 49 trace", "Body work -3")
        self.assertTrue(all("1 to 12" in reply for reply in invalid[:3]))
        self.assertTrue(all("1 to 48" in reply for reply in invalid[3:]))
        self.assertEqual(self.state.read_bytes(), before)

    def test_change_replays_and_drives_new_actions(self):
        self.chat("Body learn")
        change, audit = self.chat("Body adapt 3", "Body audit")
        self.assertIn("from 6 to 3", change)
        report = json.loads(audit)
        self.assertEqual((report["old"], report["updated"]), (6, 3))
        first, retry = report["trials"][:2]
        self.assertEqual([first["phase"], retry["phase"]], ["check", "confirm"])
        self.assertNotEqual(first["at"], retry["at"])
        for trial in [first, retry]:
            self.assertEqual((trial["load"], trial["fresh"], trial["outcome"]), (6, 1, "overload"))
        self.assertEqual(self.chat("Body audit"), [audit])
        prediction, choice, _, result, report = self.chat(
            "Body predict 4", "Body choose 6 3", "Body start 1 4", "Body auto", "Body audit")
        self.assertIn("too heavy", prediction)
        self.assertIn("chose 3", choice)
        self.assertIn("overload", result)
        self.assertEqual(report, audit)
        self.assertIn("unchanged", self.chat("Body adapt")[0].lower())
        for strength in (12, 1, 6):
            self.chat(f"Body adapt {strength}")
            self.assertEqual(json.loads(self.chat("Body audit")[0])["updated"], strength)

    def test_words_keep_the_original_outcome_across_changes(self):
        self.state.write_bytes(LEGACY)
        for limit, answers in [(6, ["Yes.", "No.", "No.", "Yes."]),
                               (9, ["Yes.", "Yes.", "No.", "No."]),
                               (3, ["No.", "No.", "Yes.", "Yes."])]:
            if limit != 6:
                self.chat(f"Body adapt {limit}")
            replies = self.chat("Body means ligero 6", "Body means ligero 7",
                                "Body means 重い 6", "Body means 重い 7")
            self.assertEqual([r.split()[0] for r in replies], answers, replies)

    def test_full_vocabulary_and_long_examples_survive_migration(self):
        # In v1 all labels can reference one long trial. Retaining the
        # original outcomes in v2 can make a valid profile larger than 16 KiB.
        path = "1 6 " + "retract " * 61 + "reach grip lift"
        rows = ["trial " + path, "trial 1 7 reach grip lift"]
        rows.extend(f"name 6 word{i:044}" for i in range(32))
        rows.append("now " + path)
        self.state.write_bytes(signed(b"pi-body-1", "\n".join(rows).encode()))
        self.assertIn("from 6 to 3", self.chat("Body adapt 3")[0])
        memory, full = self.chat("Body memory", "Body name overflow")
        self.assertEqual(memory.count("means liftable"), 32)
        self.assertIn("full", full)

    def test_work_uses_the_learned_limit_without_moving_the_active_body(self):
        self.chat("Body learn", "Body start 12 6", "Body auto", "Body lower", "Body lift")
        initial = self.chat("Body sense", "Body memory")
        self.assertEqual(json.loads(initial[0])["event"], "exhausted")
        before = self.state.read_bytes()
        summary, why, data = self.chat("Body work 19", "Why?", "Body work 19 trace")
        self.assertIn("[1, 6, 6, 6]", summary)
        self.assertIn("1 rest", summary)
        self.assertIn("confirmed capacity of 6", why)
        trace = json.loads(data)
        self.assertEqual(trace["loads"], [1, 6, 6, 6])
        self.assertEqual((trace["actions"], trace["rests"]), (16, 1))
        self.assertEqual([event["load"] for event in trace["events"]], trace["loads"])
        for key in ("world", "strength", "mass", "capacity"):
            self.assertNotIn(f'"{key}"', data)
        self.assertEqual(self.chat("Body sense", "Body memory"), initial)
        self.assertEqual(self.state.read_bytes(), before)
        self.assertIn("unchanged", self.chat("Body adapt")[0].lower())
        self.chat("Body adapt 3")
        small = json.loads(self.chat("Body work 19 trace")[0])
        self.assertEqual((len(small["loads"]), sum(small["loads"]), max(small["loads"])), (7, 19, 3))

    def test_corrupt_or_incomplete_evidence_cannot_be_replaced(self):
        self.state.write_bytes(LEGACY)
        self.chat("Body adapt 3")
        valid = self.state.read_bytes()
        version, _, payload = valid.split(b"\n", 2)
        self.assertEqual(valid, signed(version, payload))
        rows = payload.split(b"\n")
        self.assertTrue(rows[0].startswith(b"audit 6 3"))
        self.assertTrue(rows[1].startswith(b"prior "))
        self.assertIn(b"label ligero 6 1 ", payload)
        # Limits 2 and 3 take the same actions until the last result flips.
        # Even a fresh checksum cannot make those outcomes interchangeable.
        changes = {
            "checksum": valid[:-1],
            "changed setting": signed(version, payload.replace(b"audit 6 3", b"audit 6 2")),
            "changed word setting": signed(version, payload.replace(b"label ligero 6", b"label ligero 5")),
            "missing header": signed(version, b"\n".join(rows[1:])),
            "missing prior": signed(version, b"\n".join(rows[:1] + rows[2:])),
            "missing pose": signed(version, b"\n".join(rows[:-1])),
        }
        for case, blob in changes.items():
            with self.subTest(case=case):
                self.state.write_bytes(blob)
                for reply in self.chat("Body audit", "Body adapt 8", "Body work 19"):
                    self.assertIn("could not verify", reply)
                self.assertEqual(self.state.read_bytes(), blob)

    def test_checkpoint_restores_legacy_and_adapted_state(self):
        tools = Path(__file__).resolve().parent
        try:
            (self.root / "tools").symlink_to(tools, target_is_directory=True)
        except OSError:
            shutil.copytree(tools, self.root / "tools")
        with ProfileStore(self.root).session():
            self.state.write_bytes(LEGACY)
            for limit in (3, 9):
                before = self.state.read_bytes()
                queries = ["Body sense", "Body memory", "Body audit"]
                expected = self.chat(*queries)
                self.assertIn("Pi checkpoint saved", "\n".join(self.chat("Checkpoint Pi")))
                self.chat(f"Body adapt {limit}")
                self.assertNotEqual(self.state.read_bytes(), before)
                restored = self.chat("Rollback Pi", *queries)
                self.assertEqual(restored[-len(queries):], expected)
                self.assertEqual(self.state.read_bytes(), before)
                if limit == 3:
                    self.chat("Body adapt 3")


if __name__ == "__main__":
    unittest.main()
