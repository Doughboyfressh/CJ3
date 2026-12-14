"""Replay the same decision from a checkpoint with different first readers."""
import json
from pathlib import Path
import shutil
import subprocess
import sys
import unittest

from test_object_chat import ManagedChat


CHAT = ASK = SELF = None
if __name__ == "__main__":
    CHAT, ASK, SELF = (Path(arg).resolve() for arg in sys.argv[1:4])
    del sys.argv[1:4]

QUESTION = "pack 8 crates with 2 extras"
ESTIMATE = "How many parcels from 8 crates and 2 extras?"
STOCK = "Using our inventory, how many parcels?"
ROUTE = "route 6 2 for " + QUESTION
TRACE = "Trace prediction: " + QUESTION


@unittest.skipUnless(CHAT and ASK and SELF, "supply native chat, ask and self")
class DecisionConsistency(ManagedChat):
    binary = CHAT

    def setUp(self):
        super().setUp()
        native = self.root / "examples/native"
        native.mkdir(parents=True)
        shutil.copyfile(Path(__file__).resolve().parents[1] / "examples/native/ask.pi", native / "ask.pi")

    def ask(self, *args):
        with self.store.session():
            return subprocess.check_output(args, cwd=self.root, encoding="utf-8", timeout=60).strip()

    def check_trace(self):
        trace, nested = self.inspect(TRACE, "Run program ask | " + TRACE)
        self.assertEqual(trace, nested)
        for args in [(ASK,), (SELF, "ask")]:
            self.assertEqual(self.ask(*args, TRACE), trace, args)
        return trace

    def test_order_cannot_turn_uncertainty_into_permission_to_act(self):
        # Each pair (i², i) fits both a/b and b. The test point separates them.
        # Start each order with the same world, lessons and inventory. Asking a
        # quantity question can populate a cache but cannot supply an observation.
        self.chat(*(f"Example: pack {i*i} crates with {i} extras => {i}" for i in range(1, 7)),
                  "Use pack to estimate parcels", "We have 8 crates", "We have 2 extras",
                  "Body episode 1 0 1", "Checkpoint Pi")
        evidence = self.state.with_name("demonstrations.txt")
        initial = evidence.read_bytes()
        original = self.state.read_bytes()
        readers = [QUESTION, ESTIMATE, STOCK]
        for n in range(len(readers)):
            order = readers[n:] + readers[:n]
            with self.subTest(first=order[0]):
                self.assertIn("restored", self.chat("Rollback Pi")[0])
                answers = dict(zip(order, self.inspect(*order)))
                self.assertIn("?", answers[QUESTION])
                for prompt in (ESTIMATE, STOCK):
                    self.assertNotIn("Estimated ", answers[prompt])
                self.assertNotIn("Simulated prediction:", self.inspect("Imagine: " + QUESTION)[0])
                self.assertIn("cannot verify", self.check_trace())
                self.assertEqual(json.loads(self.inspect("Prediction history")[0]), [])
                for command in ("Body plan ", "Body act "):
                    self.assertIn("No changes made.", self.inspect(command + ROUTE)[0])
                self.assertEqual(evidence.read_bytes(), initial)
                self.assertEqual(self.state.read_bytes(), original)

        # Allow the successful path too. The extra observation rules out
        # division without revealing the answer to the requested pair.
        # Finishing a pending estimate can produce a second line. Use the
        # standalone reader and let the next process verify the saved result.
        taught = self.ask(ASK, "Example: pack 10 crates with 2 extras => 2")
        self.assertIn("Recorded the example with result 2.", taught)
        direct, estimate, stock = self.inspect(*readers)
        self.assertEqual(direct, "2")
        for reply in (estimate, stock):
            self.assertIn("Estimated 2 parcels", reply)
        trace = json.loads(self.check_trace())
        self.assertEqual(trace["answer"], 2)
        self.assertEqual(json.loads(self.inspect("Prediction history")[0]), [trace])
        self.assertIn("job 1 of 2", self.inspect("Body plan " + ROUTE)[0])
        action, route = self.chat("Body act " + ROUTE, "Body route trace")
        self.assertIn("1 of 2 deliveries", action)
        self.assertEqual(json.loads(route)["count"], trace["answer"])
        self.chat("Rollback Pi")
        self.assertEqual(self.state.read_bytes(), original)
        self.assertEqual(evidence.read_bytes(), initial)
        self.assertIn("No changes made.", self.inspect("Body act " + ROUTE)[0])

    def test_agreement_at_a_point_is_distinct_from_agreement_on_the_rule(self):
        pattern = "pack @a crates with @b extras"
        agreed = "pack 49 crates with 7 extras"
        self.chat(*(f"Example: pack {i*i} crates with {i} extras => {i}" for i in range(1, 7)))
        self.assertEqual(self.chat(agreed), ["7"])
        old = json.loads(self.ask(SELF, "ask", "Prediction history"))[0]
        self.assertEqual(old["sources"][pattern]["inferred_checks"], ["@a / @b"])
        self.assertEqual(old, json.loads(self.ask(ASK, "Trace prediction: " + agreed)))
        self.chat("Example: pack 10 crates with 2 extras => 2")
        new = json.loads(self.ask(SELF, "ask", "Recheck prediction"))
        self.assertEqual(new["original"], old)
        self.assertEqual(new["status"], "refreshed")
        self.assertEqual(new["current"]["answer"], old["answer"])
        self.assertNotIn("inferred_checks", new["current"]["sources"][pattern])

    def test_distinguishing_inputs_are_checked_individually(self):
        # Another family fits a constant and a quotient. Generate *all*
        # separating points with exact integer results in the delivery range.
        self.chat(*(f"Example: pack {3*i} crates with {i} extras => 3" for i in range(1, 7)),
                  "Use pack to estimate parcels", ESTIMATE)
        questions = [f"pack {a} crates with {b} extras"
                     for a in range(1, 13) for b in range(1, 7) if a % b == 0 and a != 3*b]
        self.assertEqual(len(questions), 25)
        direct = self.chat(*questions)
        forecasts = self.chat(*("Imagine: " + q for q in questions))
        traces = self.chat(*("Trace prediction: " + q for q in questions))
        for q, answer, forecast, trace in zip(questions, direct, forecasts, traces):
            with self.subTest(question=q):
                self.assertIn("?", answer)
                self.assertNotIn("Simulated prediction:", forecast)
                self.assertIn("cannot verify", trace)


if __name__ == "__main__":
    unittest.main()
