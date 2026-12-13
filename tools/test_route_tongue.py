"""Check that learned phrases advance only explicitly requested deliveries."""
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

from profile_checkpoint import ProfileStore


CHAT = Path(sys.argv.pop(1)).resolve() if __name__ == "__main__" and len(sys.argv) > 1 else None
TRACE = "Body route trace"
START = ("Body episode 2 0 1", "Body route 6 6 3")
# Teach repetition with two distinct actions. Neither mixed phrase below
# occurs in these lessons. Only one action is permitted to move cargo.
LESSONS = (
    "Teach language entrega => continue",
    "Teach language espera => wait",
    "Teach language entrega dos veces => continue continue",
    "Teach language espera dos veces => wait wait",
    "Teach language 運ぶ => continue",
    "Teach language 待つ => wait",
    "Teach language 二回 運ぶ => continue continue",
    "Teach language 二回 待つ => wait wait",
)


@unittest.skipUnless(CHAT, "supply native chat")
class RouteTongue(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        (self.root / "out").mkdir()
        self.profile = self.root / ".pi-profile"
        self.profile.mkdir()
        (self.profile / "active").write_bytes(b"1\n")
        scripts = self.root / "tools"
        scripts.mkdir()
        shutil.copy2(Path(__file__).with_name("profile_checkpoint.py"), scripts)
        self.store = ProfileStore(self.root)

    def chat(self, *lines):
        # Reopen the managed profile and the native process on every call.
        with self.store.session():
            output = subprocess.check_output(
                [CHAT], input="\n".join(lines) + "\n", cwd=self.root, encoding="utf-8", timeout=60)
        replies = output.splitlines()
        self.assertEqual(len(replies), len(lines) + 1, output)
        self.assertTrue(replies[-1].startswith("Goodbye."), output)
        return replies[:-1]

    def route(self, *commands):
        return json.loads(self.chat(*commands, TRACE)[-1])

    def test_unseen_combinations_after_restart(self):
        self.chat(*LESSONS)
        lessons = (self.profile / "chat_language.txt").read_bytes()
        before = self.route(*START)
        self.assertEqual(before["remaining"], 5)
        self.assertIn("Pi checkpoint saved", self.chat("Checkpoint Pi")[0])
        for phrase, count in (("運ぶ dos veces", 2), ("二回 entrega", 2), ("entrega", 1)):
            with self.subTest(phrase=phrase):
                interpreted, plain, _, trace = self.chat("Interpret " + phrase, phrase, "Say " + phrase, TRACE)
                self.assertEqual(interpreted, " ".join(["continue"] * count))
                self.assertEqual(plain, interpreted)
                self.assertEqual(json.loads(trace), before)
                after = self.route("Body say " + phrase)
                self.assertEqual(after["remaining"], before["remaining"] - count)
                self.assertEqual(after["jobs"][:-count], before["jobs"])
                self.assertEqual(after["cargo"], before["cargo"] + 6 * count)
                self.assertGreater(after["tick"], before["tick"])
                self.assertEqual(self.route(), after)
                before = after
        self.assertEqual(before["remaining"], 0)
        self.assertEqual(self.route("Body say entrega"), before)
        self.assertEqual((self.profile / "chat_language.txt").read_bytes(), lessons)
        # Replay exactly the same pending work without a language command.
        # Check every motor command and sensor frame, including intermediate rests.
        frames = self.chat("Body trace")[0]
        self.chat("Rollback Pi")
        route, manual = self.chat(*(["Body continue"] * 5), TRACE, "Body trace")[-2:]
        self.assertEqual(json.loads(route), before)
        self.assertEqual(manual, frames)

    def test_fixed_loop_phrase_transfers_to_unseen_combinations(self):
        # Treat the spelling as words. No Python source is evaluated.
        self.chat("Teach language pack() => continue", "Teach language wait() => wait",
                  "Teach language for i in range(2): pack() => continue continue",
                  "Teach language for i in range(2): wait() => wait wait",
                  "Teach language deliver() => continue", "Teach language pause() => wait")
        before = self.route(*START)
        deliver = "for i in range(2): deliver()"
        pause = "for i in range(2): pause()"
        repeat, stop, trace = self.chat("Interpret " + deliver, "Interpret " + pause, TRACE)
        self.assertEqual((repeat, stop), ("continue continue", "wait wait"))
        self.assertEqual(json.loads(trace), before)
        after = self.route("Body say " + deliver)
        self.assertEqual(after["jobs"][:-2], before["jobs"])
        self.assertEqual((after["remaining"], after["cargo"]), (3, 18))
        # The learner only saw the literal range(2): pattern. Neither
        # the unsupported action nor a different count should move the body.
        self.assertEqual(self.route("Body say " + pause, "Body say for i in range(3): deliver()"), after)

    def test_reject_entire_unsupported_or_excess_request(self):
        self.chat(*LESSONS, "Teach language mezcla => continue wait",
                  "Teach language reinicia => body start 1 1",
                  "Teach language muchas => " + " ".join(["continue"] * 13))
        before = self.route(*START)
        pose = (self.profile / "body.state").read_bytes()
        phrases = ("", "desconocida", "continue", "espera dos veces", "二回 待つ",
                   "mezcla", "reinicia", "muchas", "二回 二回 二回 entrega")
        commands = [cmd for phrase in phrases for cmd in ("Body say " + phrase, TRACE)]
        replies = self.chat(*commands)
        for phrase, refusal, trace in zip(phrases, replies[::2], replies[1::2]):
            with self.subTest(phrase=phrase):
                self.assertIn("No moves made", refusal)
                self.assertEqual(json.loads(trace), before)
        self.assertEqual((self.profile / "body.state").read_bytes(), pose)
        # A newly corrected meaning takes effect on an existing route.
        self.chat("Teach language entrega => wait")
        self.assertEqual(self.chat("Interpret entrega"), ["wait"])
        self.assertEqual(self.route("Body say entrega"), before)
        self.chat("Teach language entrega => continue")
        self.assertEqual(self.route("Body say entrega")["remaining"], 4)


if __name__ == "__main__":
    unittest.main()
