"""Check an ordinary learned calculation, then use it for a physical task."""
import json
from pathlib import Path
import subprocess
import sys
import unittest

from test_object_chat import ManagedChat

CHAT = SELF = None
if __name__ == "__main__" and len(sys.argv) >= 3:
    CHAT, SELF = (Path(sys.argv.pop(1)).resolve() for _ in range(2))

FIXTURE = Path(__file__).resolve().parents[1] / "research/eating/pi-mind-reuse/measured"
STATUS = "What skills can you reuse?"
QUESTION = "Batch 4 with 2 plus 5"
ROUTE = "route 6 2 for batch @station with 2 plus 5 | entrega"


def examples(name):
    train, held = json.loads((FIXTURE / (name + "-examples.json")).read_text())
    return [f"Example: batch {a} with {b} plus {c} => {y}" for (a, b, c), y in train + held]


@unittest.skipUnless(CHAT and SELF, "supply native chat and self")
class Transfer(ManagedChat):
    binary = CHAT

    def setUp(self):
        super().setUp()
        self.vocab = self.state.with_name("pi_vocab.txt")
        self.vocab.write_bytes((FIXTURE / "library-true.txt").read_bytes())
        self.chat("Body episode 4 0 1", "Teach language entrega => continue")

    def shared_status(self):
        status = self.inspect(STATUS)[0]
        with self.store.session():
            answer = subprocess.check_output([SELF, "ask", STATUS], cwd=self.root,
                                             text=True, timeout=60).strip()
        self.assertEqual(status, answer)
        return status

    def test_composition_in_chat_and_delivery_with_contradiction_and_rollback(self):
        # Neither teacher nor a model is executed. These are the ordinary
        # demonstration journal, lesson book and body checkpoints.
        original = self.vocab.read_bytes()
        samples = examples("increment")
        self.chat(*samples, "Checkpoint Pi")
        self.assertIn("2 are dormant", self.shared_status())
        answer, why, plan, evidence = self.inspect(QUESTION, "Why?", "Body plan " + ROUTE, "Why?")
        self.assertEqual(answer, "5")
        self.assertIn("w1(w0(x))", why)
        self.assertIn("2 dormant", why)
        self.assertIn("1 of 5", plan)
        self.assertIn(why, evidence)
        self.assertIn("no moves", evidence)
        result, source = self.chat("Body act " + ROUTE, "Why?")
        self.assertIn("2 of 5", result)
        self.assertIn(why, source)
        self.chat("Rollback Pi")
        self.inspect(samples[0].split(" =>")[0] + " => 99")
        refused, blocked = self.inspect(QUESTION, "Body act " + ROUTE)
        self.assertNotEqual(refused, "5")
        self.assertIn("No changes made", blocked)
        self.chat("Rollback Pi")
        self.assertEqual(self.inspect(QUESTION)[0], "5")
        self.assertIn("No changes made", self.inspect("Body act route 6 2 for batch 10 with 2 plus 5")[0])
        self.assertEqual(original, self.vocab.read_bytes())

    def test_damaged_or_misnumbered_word_never_replaces_an_earlier_index(self):
        good = self.vocab.read_bytes()
        for bad in [b"L I sum", b"L L w0 p0", b"L I head p0 extra", b'[["p",0],"L","I"]',
                    b'[["op","sum",[]],"L","I"]', b'[[123,],"L","I"]', b'[[[[', b'L I head p0\nL I w2 p0']:
            with self.subTest(bad=bad):
                self.vocab.write_bytes(bad + b"\n" + good)
                self.assertIn("no verified vocabulary", self.shared_status())
        self.vocab.write_bytes(good)
        self.assertIn("2 are dormant", self.shared_status())

    def test_rival_word_agrees_on_training_but_disagrees_at_the_current_station(self):
        # The first word computes a supplied law after reversing the input.
        # The second differs on a new input. Either alone can fit the journal.
        law = (FIXTURE / "import-true.txt").read_text().strip().split(" ", 2)[2]
        first = "L I " + law.replace("p0", "rev p0")
        second = "L I ite == + * 100 head p0 + * 10 head tail p0 last p0 425 11 w0 p0"
        self.vocab.write_text(first + "\n")
        self.chat(*examples("reverse"))
        self.assertEqual(self.inspect(QUESTION)[0], str((7 * ((2*5 + 8*2 + 4) % 11)**2 + 2*4 + 5) % 11))
        self.vocab.write_text(first + "\nL I w0 p0\n" + second + "\n")
        answer, result = self.inspect(QUESTION, "Body act " + ROUTE)
        self.assertFalse(answer.isdigit())
        self.assertIn("No changes made", result)

    def test_chain_limit_counts_distinct_definitions_and_keeps_rivals(self):
        # Seventeen input choices times sixteen selectors exceed the
        # limit only on paper. A second selector is a genuine rival.
        words = ["L L map + e 1 p0"] * 16 + ["L I head p0"] * 16
        self.vocab.write_bytes("\n".join(words).encode())
        self.chat(*(f"Example: batch {i} with 2 plus {i} => {i+1}" for i in range(1, 9)))
        answer, plan = self.inspect(QUESTION, "Body plan " + ROUTE)
        self.assertEqual(answer, "5")
        self.assertIn("1 of 5", plan)
        self.vocab.write_bytes("\n".join(words + ["L I last p0"]).encode())
        answer, blocked = self.inspect(QUESTION, "Body act " + ROUTE)
        self.assertFalse(answer.isdigit())
        self.assertIn("No changes made", blocked)

        # The same number of genuinely distinct chains still requires
        # abstention even when the first matching program would succeed.
        distinct = ([f"L L map + e {i} p0" for i in range(1, 17)]
                    + [f"L I + head p0 {i}" for i in range(16)])
        self.vocab.write_bytes("\n".join(distinct).encode())
        answer, blocked = self.inspect(QUESTION, "Body act " + ROUTE)
        self.assertFalse(answer.isdigit())
        self.assertIn("No changes made", blocked)


if __name__ == "__main__":
    unittest.main(verbosity=2)
