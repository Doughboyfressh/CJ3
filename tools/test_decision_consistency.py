"""Replay the same decision from a checkpoint with different first readers."""
from itertools import product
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

    def test_quantity_followups_revalidate_before_the_first_reader(self):
        # Start each case at the same checkpoint. If Why ran before
        # Remember, it could have hidden an unconditional stale save.
        question = "How many seats from 7 vans?"
        answer = "Estimated 35 seats from the assumptions."
        self.chat("I counted 20 seats in 4 vans", "I counted 10 seats in 2 vans",
                  "I counted 15 seats in 3 vans", "Checkpoint Pi")
        journal = self.state.with_name("quantity_observations.txt")
        notes = self.state.with_name("brain_memory.txt")
        readers = [(ASK,), (CHAT, "ask")]
        changes = ("", "I counted 12 wheels in 4 carts", "I counted 17 seats in 4 vans")
        for i, change, follow in product(range(2), changes, ("Why?", "Remember that result")):
            with self.subTest(first=readers[i][0].name, change=change, follow=follow):
                self.assertIn("restored", self.chat("Rollback Pi")[0])
                first, second = readers[i], readers[1-i]
                self.assertEqual(self.ask(*first, question), answer)
                if change:
                    response = subprocess.check_output([*second, change], cwd=self.root,
                                                       encoding="utf-8", timeout=60)
                    self.assertIn("Recorded.", response)
                    self.assertIn(change[10:], journal.read_text())
                before = journal.read_bytes()
                reply = self.ask(*second, follow)
                self.assertEqual(journal.read_bytes(), before)
                stale = change == changes[-1]
                if follow == "Why?":
                    self.assertIn("Which result" if stale else "= 35 seats.", reply)
                else:
                    self.assertIn("ask for a result first" if stale else "saved (1 notes)", reply)
                saved = notes.read_text() if notes.exists() else ""
                self.assertEqual(answer in saved, not stale and follow != "Why?")
                current = self.ask(*first, question)
                self.assertEqual(current == answer, not stale)
                if stale:
                    self.assertIn("need more information", current)

    def test_same_number_after_replacing_support_is_a_new_decision(self):
        # Changing one supporting point preserves the fitted rate, example
        # count and final number. Changing the same file elsewhere must
        # leave the saved decision usable. Reopen a process on each read.
        question = "How many marks from 9 cartons?"
        answer = "Estimated 108 marks from the assumptions."
        self.chat("I counted 6 tiles in 2 cartons", "I counted 12 tiles in 4 cartons",
                  "I counted 15 tiles in 5 cartons", "I counted 20 bolts in 4 kits",
                  "Assume 4 marks per 1 tiles", "Checkpoint Pi")
        journal = self.state.with_name("quantity_observations.txt")
        notes = self.state.with_name("brain_memory.txt")
        for old, new, valid in ((b"6 tiles in 2 cartons", b"9 tiles in 3 cartons", False),
                                (b"20 bolts in 4 kits", b"17 bolts in 4 kits", True)):
            with self.subTest(replacement=new):
                self.assertIn("restored", self.chat("Rollback Pi")[0])
                self.assertEqual(self.ask(CHAT, "ask", question), answer)
                before = journal.read_bytes()
                self.assertEqual(before.count(old), 1)
                changed = before.replace(old, new)
                journal.write_bytes(changed)
                reply = self.ask(ASK, "Remember that result")
                self.assertIn("saved (1 notes)" if valid else "ask for a result first", reply)
                self.assertEqual(notes.exists() and answer in notes.read_text(), valid)
                self.assertEqual(self.ask(CHAT, "ask", question), answer)
                self.assertEqual(journal.read_bytes(), changed)

    def test_nested_body_shifts_keep_history_jobs_and_practice_evidence(self):
        self.chat("Body learn", "Checkpoint Pi")
        jobs = " ".join(["48"] * 8)
        batch = "4 9 48 48 48 | " + jobs
        report, outlook = self.chat("Body practice " + batch, "Body outlook trace")
        self.assertEqual(len(json.loads(outlook)["records"]), 1)
        self.assertEqual(json.loads(report)["updated"], 9)
        self.assertIn("restored", self.chat("Rollback Pi")[0])
        prefix = "Run program ask | " * 2
        self.assertEqual(self.ask(ASK, prefix + "Body  practice  " + batch), report)
        self.assertEqual(self.chat("Run program ask | Body | outlook | trace"), [outlook])
        for verb in ("watch", "shift", "economy", "return"):
            with self.subTest(verb=verb):
                request = "Body " + verb + " " + batch
                if verb == "return":
                    request += " | " + jobs
                direct, nested = self.chat(request, prefix + request)
                self.assertEqual(len(json.loads(direct)["jobs"]), 16 if verb == "return" else 8)
                self.assertEqual(nested, direct)

        # Dropping a separator here would record a default shift or clear
        # the practice history, even though the original command is invalid.
        for request in ("Body practice | 4 9", "Body practice 4 9 | trace", "Body practice | reset"):
            direct, nested, saved = self.chat(request, prefix + request, "Body outlook trace")
            self.assertIn("Try 'Body practice", direct)
            self.assertEqual(nested, direct)
            self.assertEqual(saved, outlook)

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

    def test_transferred_arithmetic_rechecks_the_prompt_before_a_bare_reply(self):
        tables = self.root / "examples/native/measurements"
        tables.mkdir()
        table = tables / "pack.pair"
        original = "pack @a crates with @b extras\n2 2 4\n"
        table.write_text(original)
        question = "pack 9 crates with 3 extras"
        # Both calculations fit the only measured pair. The extra question
        # must survive a restart while the supporting instrument is unchanged.
        self.chat("Example: lift 2 bags with 3 boxes => 2 * 3",
                  "Example: join 2 crates with 3 boxes => 2 + 3")
        self.assertIn("source:", self.ask(ASK, "Read instrument pair/pack | 2 2"))
        self.assertIn("Two or more calculations fit", self.chat(question)[0])
        self.assertIn("pack 11 crates with 2 extras", self.ask(ASK, "What do you need?"))
        self.chat("Checkpoint Pi")
        evidence = self.state.with_name("demonstrations.txt")
        before = evidence.read_bytes()

        # An old reply would select multiplication and predict 27, even
        # though the changed instrument can now settle this question.
        table.write_text("pack @a crates with @b extras\n9 3 12\n")
        self.assertIn("no longer pending", self.chat("Run program ask | 22")[0])
        self.assertEqual(evidence.read_bytes(), before)
        self.assertNotIn("pack 11 crates", self.ask(ASK, "What do you need?"))
        self.assertIn("source:", self.ask(ASK, "Read instrument pair/pack | 9 3"))
        self.assertEqual(self.chat(question), ["12"])

        table.write_text(original)
        self.assertIn("restored", self.chat("Rollback Pi")[0])
        self.assertEqual(evidence.read_bytes(), before)
        self.assertEqual(self.ask(ASK, "22"), "27")
        self.assertIn("answer|pack 11 crates with 2 extras||22|end", evidence.read_text())

    def test_profile_reads_do_not_drop_a_pending_measurement(self):
        self.chat("Body episode 4 0 1", "Body call nova",
                  "Example: lift 2 bags with 3 boxes => 2 * 3",
                  "Example: join 2 crates with 3 boxes => 2 + 3",
                  "Example: pack 2 crates with 2 extras => 4")
        self.assertIn("Two or more calculations fit", self.chat("pack 9 crates with 3 extras")[0])
        pending = self.ask(ASK, "What do you need?")
        self.assertIn("pack 11 crates with 2 extras", pending)
        journal = self.state.with_name("demonstrations.txt")
        saved = journal.read_bytes()
        for question in ("Where is nova?", "What words can you reuse?", "What did you learn recently?",
                         "Where are you?", "Prediction history", "What tick are you on?"):
            with self.subTest(question=question):
                result = self.ask(SELF, "ask", question)
                self.assertEqual(self.inspect("Run program ask | " + question)[0], result)
                self.assertEqual(self.ask(ASK, "What do you need?"), pending)
        self.assertEqual(journal.read_bytes(), saved)
        self.assertEqual(self.ask(ASK, "22"), "27")
        self.assertEqual(journal.read_bytes().count(b"answer|pack 11 crates with 2 extras||22|end"), 1)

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
