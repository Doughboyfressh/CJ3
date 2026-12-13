"""Ordinary chat and the native self-check share one replayed body."""
from pathlib import Path
import subprocess
import sys
import unittest

from test_object_chat import ManagedChat


CHAT = SELF = None
if __name__ == "__main__" and len(sys.argv) >= 3:
    CHAT, SELF = (Path(sys.argv.pop(1)).resolve() for _ in range(2))

WHO = "Who are you?"
WHERE = "Where are you?"
HOW = "How are you feeling?"
LEARNING = "What are you learning right now?"
MEMORY = "What do you remember?"
NAME = "What do you remember about Nova?"
WALK = "How much energy would it take to walk from station 5 to station 11?"


@unittest.skipUnless(CHAT and SELF, "supply native chat and self")
class Situated(ManagedChat):
    binary = CHAT

    def shared(self, *questions):
        saved = self.state.read_bytes() if self.state.exists() else None
        replies = self.chat(*questions)
        with self.store.session():
            output = subprocess.check_output(
                [SELF, "talk"], input="\n".join((*questions, "bye")) + "\n",
                cwd=self.root, encoding="utf-8", timeout=120)
        self.assertEqual(output.splitlines()[1:-1], ["Pi: " + r for r in replies])
        self.assertEqual(self.state.read_bytes() if self.state.exists() else None, saved)
        return replies

    def test_hidden_swap_rewrites_memory_only_on_contact(self):
        self.chat("Body episode 4 0 1", "Body terrain ridge 1", "Body call nova")
        before, need = self.shared(LEARNING, WALK)
        self.assertIn("No steps measured", before)
        self.assertIn("need a measured", need)
        self.chat("Body study 4", "Checkpoint Pi")
        questions = (WHO, WHERE, HOW, LEARNING, MEMORY, NAME, "Do you remember nova", WALK)
        initial = self.shared(*questions)
        self.assertIn("station 7", initial[0])
        self.assertIn(initial[1], initial[0])
        self.assertIn("fatigue", initial[2])
        self.assertIn("predicted 13 and measured 13", initial[3])
        self.assertIn(initial[5], initial[4])
        self.assertEqual(initial[5], initial[6])
        self.assertIn("station 4", initial[5])
        self.assertIn("20 walking energy units", initial[7])
        self.chat("Body visit 12", "Body swap 4 3")
        self.assertEqual(self.shared(NAME, "Where did you last touch Nova?"), [initial[5]] * 2)
        self.assertIn("found nova at station 3", self.chat("Can you find Nova?")[0])
        after = self.shared(*questions)
        self.assertIn("station 3", after[1])
        self.assertIn("station 3", after[5])
        self.assertIn(after[5], after[4])
        self.assertEqual(after[3], initial[3])
        self.assertEqual(after[7], initial[7])
        with self.store.session():
            reply = subprocess.check_output([SELF, "ask", NAME], cwd=self.root,
                                            encoding="utf-8", timeout=120)
        self.assertEqual(reply.strip(), after[5])
        self.chat("Rollback Pi")
        self.assertEqual(self.shared(*questions), initial)

    def test_empty_default_and_invalid_body_are_distinct(self):
        for reply in self.shared(WHO, WHERE, HOW, LEARNING):
            self.assertIn("no active simulated body", reply)
        self.chat("Body episode 1 0 1", "Body visit 4")
        self.assertIn("6 walking energy units", self.shared(LEARNING)[0])
        self.state.write_bytes(b"incomplete")
        for reply in self.shared(WHO, WHERE, HOW, LEARNING, MEMORY):
            self.assertIn("could not verify", reply)


if __name__ == "__main__":
    unittest.main()
