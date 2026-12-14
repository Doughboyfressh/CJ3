"""The same evidence and actual call arguments across live native readers."""
import json
from pathlib import Path
import shutil
import subprocess
import sys
import unittest

import sequence_lessons as seq
from test_object_chat import ManagedChat

CHAT = ASK = SELF = None
if __name__ == "__main__":
    CHAT, ASK, SELF = (Path(p).resolve() for p in sys.argv[1:4])
    del sys.argv[1:4]

INVOICE = seq.INVOICE.format(a=5, b=4)
TRACE = "Trace prediction: " + INVOICE
REFUSE = "I cannot verify that prediction from the current examples."


@unittest.skipUnless(CHAT and ASK and SELF, "supply native chat, ask and self")
class Predictions(ManagedChat):
    binary = CHAT

    def setUp(self):
        super().setUp()
        native = self.root / "examples" / "native"
        native.mkdir(parents=True)
        shutil.copyfile(Path(__file__).resolve().parents[1] / "examples/native/ask.pi", native / "ask.pi")
        self.profile = self.state.parent

    def one(self, *args):
        with self.store.session():
            return subprocess.check_output(args, cwd=self.root, encoding="utf-8", timeout=60).strip()

    def readers(self, request):
        direct, nested = self.chat(request, "Run program ask | " + request)
        self.assertEqual(direct, nested)
        for args in [(CHAT, "ask"), (ASK,), (SELF, "ask")]:
            self.assertEqual(self.one(*args, request), direct, args)
        return direct

    def journal(self):
        return [(self.profile / f).read_bytes() for f in ("cognition.txt", "demonstrations.txt")]

    def test_nested_ask_keeps_command_boundaries_and_applies_an_action_once(self):
        self.chat("Body episode 4 0 1", "Body study 6", "Teach language entrega => continue",
                  "Checkpoint Pi")
        prefix = "Run program ask | "
        route = "route 6 2 for walk from 1 to 3 | entrega"
        initial = self.state.read_bytes()
        evidence = self.journal()
        for request, expected in (
            ("Imagine: walk from 9 to 2 | set @a = 7", "10. Change: -4."),
            ("Decision matrix | time=2, cost=1 | A=4,3 | B=7,1", "Highest weighted score: B"),
            ("Body plan " + route, "job 1 of 4"),
            ("Body act " + route + " | missing", "No changes made."),
        ):
            with self.subTest(request=request):
                direct = self.one(ASK, request)
                self.assertIn(expected, direct)
                self.assertEqual(self.one(ASK, prefix + request), direct)
                self.assertEqual(self.one(CHAT, "ask", prefix * 3 + request), direct)
                self.assertEqual(self.state.read_bytes(), initial)
        direct = self.one(ASK, "Body act " + route)
        self.assertIn("Finished 2 of 4", direct)
        receipt = self.state.read_bytes()
        self.assertNotEqual(receipt, initial)
        self.chat("Rollback Pi")
        self.assertEqual(self.one(ASK, prefix * 2 + "Body act " + route), direct)
        self.assertEqual(self.state.read_bytes(), receipt)
        self.assertEqual(self.journal(), evidence)

    def test_nested_self_uses_the_current_turn_without_a_checkpoint(self):
        # A child reading the last committed conversation cannot see this
        # process's live prediction. A self question must not launch a
        # compiler, run an action, or recalculate unrelated diagnostics.
        root = Path(__file__).resolve().parents[1]
        for folder in ("src", "examples/native"):
            shutil.copytree(root / folder, self.root / folder, dirs_exist_ok=True,
                            ignore=shutil.ignore_patterns("measurements", "golden"))
        compiler = "pic.exe" if sys.platform == "win32" else "pic"
        shutil.copy2(root / "seed" / compiler, self.root / "out")
        prefix = "Run program self | ask | "
        inputs = [*seq.examples(seq.WEIGH, seq.SOURCES, seq.weight), seq.WEIGH.format(a=5, b=4),
                  "Prediction history", prefix + "Prediction | history",
                  "Run program ask | " + prefix + "Recheck prediction 1",
                  "Recheck prediction", "What did you predict?", prefix + "What did you predict?"]
        replies = subprocess.check_output([CHAT], input="\n".join(inputs)+"\n", cwd=self.root,
                                          text=True, timeout=60).splitlines()
        self.assertEqual(len(replies), len(inputs) + 1)
        history, nested, checked, direct, recalled, again = replies[-7:-1]
        self.assertEqual(json.loads(history)[0]["answer"], seq.weight(5, 4))
        self.assertEqual(history, nested)
        self.assertEqual(checked, direct)
        self.assertEqual(recalled, again)
        for name in ("pi_chat.state", "self.mem", "pi_compiles.txt"):
            self.assertFalse((self.profile / name).exists())

    def test_self_reads_split_arguments_without_logging_a_measurement(self):
        self.chat("Body episode 4 0 1", *seq.lesson())
        def snapshot():
            return {p.name: p.read_bytes() for p in self.profile.iterdir() if p.is_file()}

        for request in ("Where are you?", TRACE, "Prediction history", "Recheck prediction 1"):
            expected = self.one(ASK, request)
            before = snapshot()
            self.assertEqual(self.one(SELF, "ask", *request.split()), expected)
            self.assertEqual(self.one(SELF, "ask", request), expected)
            self.assertEqual(snapshot(), before)
        # An explicit self-check still measures and records progress.
        before = snapshot().get("self.mem", b"")
        self.one(SELF)
        self.assertGreater(len((self.profile / "self.mem").read_bytes()), len(before))

    def test_profile_questions_have_one_reading_across_readers_and_restarts(self):
        self.chat("Body episode 4 0 1", "Body call nova", *seq.lesson(),
                  "Teach language what tick are you on => never",
                  "Teach language recheck prediction => bad answer",
                  "Teach language where are you => in the lab",
                  "Teach language where is nova => Body visit 12")
        saved = self.state.read_bytes()
        trace = self.readers(TRACE)
        history = self.readers("Prediction history")
        clock = self.readers("Softwell clock")
        cases = (("What tick are you on?", clock),
                 ("What time   is it in your world?", clock),
                 ("Where are you?", "in the lab"),
                 ("Where is nova?", "Body visit 12"),
                 ("Trace\tprediction: " + INVOICE, trace),
                 ("Prediction   history 1", history),
                 ("Trace prediction:", REFUSE),
                 ("Recheck    prediction", self.readers("Recheck prediction")))
        for question, expected in cases:
            with self.subTest(question=question):
                self.assertEqual(self.readers(question), expected)
                self.assertEqual(self.one(SELF, "ask", *question.split()), expected)
                self.assertEqual(self.one(ASK, "Run program ask | " * 3 + question), expected)
        self.assertEqual(self.state.read_bytes(), saved)
        self.assertFalse((self.profile / "self.mem").exists())
        self.assertEqual(self.chat("Prediction history"), [history])

    def test_compiled_word_forecast_accepts_corrections(self):
        self.check_word_forecast("< 1 e", lambda x: x > 1, 11)

    def test_native_word_forecast_accepts_corrections(self):
        self.check_word_forecast("isprime e", lambda x: x in (2,3,5,7), 7)

    def check_word_forecast(self, predicate, accept, answer):
        pattern = "batch @a with @b plus @c"
        question = "batch 4 with 2 plus 5"
        trace = "Trace prediction: " + question
        route = "route 6 2 for batch @station with 2 plus 5"
        train = [(1,2,3),(0,3,4),(6,0,2),(1,2,0),(2,0,0),(0,5,0),(0,0,6),(1,4,5)]
        (self.profile/"pi_vocab.txt").write_text(f"L I sum filter {predicate} p0\n")
        self.chat("Body episode 4 0 1", *(
            f"Example: batch {a} with {b} plus {c} => {sum(x for x in (a,b,c) if accept(x))}"
            for a,b,c in train))
        journal = self.profile/"demonstrations.txt"
        before = journal.read_bytes()
        record = json.loads(self.readers(trace))
        self.assertEqual(record["steps"], [[pattern,[4,2,5],answer]])
        self.assertEqual(record["sources"][pattern]["count"], 8)
        self.assertIn(f"1 of {answer}", self.inspect("Body plan " + route)[0])
        imagine = "Imagine: " + question
        self.assertIn(f"Simulated prediction: {answer}.", self.inspect(imagine)[0])
        changed = self.one(ASK, imagine + " | set @c = 7 | set @a = 3")
        self.assertIn("batch 3 with 2 plus 7", changed)
        self.assertIn(f"Simulated prediction: 12. Change: {12-answer}.", changed)
        for suffix in ("@d = 1", "@c = -2", "@c = 1000001", "@c = 2 | set @c = 3"):
            self.assertNotIn("Simulated prediction:", self.inspect(imagine + " | set " + suffix)[0])
        self.assertEqual(self.chat("Prediction history"), ["[]"])
        self.assertEqual(self.one(ASK, question), str(answer))
        self.assertEqual(json.loads(self.chat("Prediction history")[0]), [record])
        self.assertEqual(journal.read_bytes(), before)
        self.chat("Checkpoint Pi", f"Example: {question} => {answer}")
        checked = json.loads(self.chat("Recheck prediction")[0])
        self.assertEqual((checked["status"], checked["outcome"]), ("refreshed", "confirmed"))
        self.assertEqual(checked["changed_sources"], [pattern])
        self.assertEqual((self.profile/"chat_neuron.log").read_text(), "@math\n0\n")
        self.assertEqual(json.loads(self.chat(question, "Prediction history")[1]), [record])
        self.chat("Rollback Pi", f"Example: {question} => 99")
        checked = json.loads(self.readers("Recheck prediction"))
        self.assertEqual((checked["status"], checked["outcome"]), ("withdrawn", "refuted"))
        self.assertEqual(checked["original"], record)
        self.assertEqual((self.profile/"chat_neuron.log").read_text(), "@math\n1\n")
        self.assertEqual(self.chat(trace), [REFUSE])
        self.assertNotIn("Simulated prediction:", self.inspect(imagine)[0])
        self.assertIn("No changes made", self.inspect("Body act " + route)[0])
        self.chat("Rollback Pi")
        self.assertEqual(json.loads(self.chat("Recheck prediction")[0])["status"], "unchanged")

    def test_word_provenance_tracks_dependencies_and_all_fitting_chains(self):
        vocab = self.profile/"pi_vocab.txt"
        question = "batch 4 with 2 plus 5"
        name = "batch @a with @b plus @c"
        initial = "L L map + e 1 p0\nL I head p0\n"
        vocab.write_text(initial)
        self.chat(*(f"Example: batch {i} with 2 plus {i} => {i+1}" for i in range(1,9)))
        self.assertEqual(self.chat(question), ["5"])
        old = json.loads(self.chat("Prediction history")[0])[0]
        # Unrelated addresses, aliases and a changed dependency at the
        # same word index have different effects on the original record.
        vocab.write_text("I I + p0 0\n" + initial + "L I head p0\n")
        self.assertEqual(json.loads(self.chat("Recheck prediction")[0])["status"], "unchanged")
        vocab.write_text(initial.replace("map", "rev rev map"))
        now = json.loads(self.chat("Recheck prediction")[0])
        self.assertEqual((now["status"], now["changed_sources"]), ("refreshed", []))
        self.assertIn("verified program changed", self.chat("What did you predict?")[0])
        self.assertNotEqual(now["current"]["sources"][name]["program"], old["sources"][name]["program"])
        vocab.write_text(initial.replace("map", "rev map"))
        now = json.loads(self.chat("Recheck prediction")[0])
        self.assertEqual((now["status"], now["current"]["answer"]), ("revised", 6))
        vocab.write_text(initial + "L I last p0\n")
        now = json.loads(self.chat("Recheck prediction")[0])
        self.assertEqual((now["status"], now["outcome"]), ("withdrawn", "unobserved"))
        self.assertEqual(now["original"], old)
        self.assertEqual(self.chat("Trace prediction: " + question), [REFUSE])
        # The two chains agree on the base but disagree after changing @c.
        imagined = "Imagine: batch 4 with 2 plus 4"
        self.assertIn("Simulated prediction: 5.", self.chat(imagined)[0])
        self.assertNotIn("Simulated prediction:", self.chat(imagined + " | set @c = 5")[0])
        self.assertEqual(json.loads(self.chat("Prediction history")[0]), [old])

    def test_word_recheck_respects_worked_formulas_and_real_observations(self):
        question = "batch 4 with 2 plus 5"
        (self.profile/"pi_vocab.txt").write_text("L I sum p0\n")
        self.chat(*(f"Example: batch {i} with 2 plus {i+2} => {2*i+4}" for i in range(1,9)))
        self.assertEqual(self.chat(question), ["11"])
        # A separate worked lesson can explain every batch. It supersedes
        # the word without supplying an observation of the predicted point.
        self.chat("Example: count 1 with 2 plus 3 => 1 + 2 + 3")
        self.assertEqual(self.chat(question, "Trace prediction: " + question), ["11", REFUSE])
        self.assertIn("need a verified", self.chat("Imagine: " + question)[0])
        checked = json.loads(self.chat("Recheck prediction")[0])
        self.assertEqual((checked["status"], checked["outcome"]), ("withdrawn", "unobserved"))
        self.chat(f"Example: {question} => 4 + 2 / 5")
        checked = json.loads(self.chat("Recheck prediction")[0])
        self.assertEqual((checked["outcome"], checked["readings"]), ("refuted", ["22/5"]))

    def test_trace_uses_actual_arguments_and_withdraws_a_broken_chain(self):
        self.assertEqual(self.chat(*seq.lesson())[-1], "16907")
        before = self.journal()
        trace = json.loads(self.readers(TRACE))
        names = [p.format(a="@a", b="@b") for p in (seq.WEIGH, seq.RATE, seq.INVOICE)]
        self.assertEqual(trace["steps"], [[names[0], [5, 4], 126], [names[1], [126, 4], 16907],
                                          [names[2], [5, 4], 16907]])
        self.assertEqual(trace["question"], INVOICE)
        self.assertEqual(trace["answer"], seq.invoice(5, 4))
        self.assertEqual([trace["sources"][k]["count"] for k in names], [8, 8, 5])
        self.assertEqual(self.journal(), before)
        self.chat("Checkpoint Pi", "Example: rate 1 grams with 1 struts => 99")
        after = self.journal()
        withdrawn = json.loads(self.chat("Recheck prediction")[0])
        self.assertEqual(withdrawn["changed_sources"], [names[1]])
        self.assertEqual(withdrawn["outcome"], "unobserved")
        self.assertEqual(self.readers(TRACE), REFUSE)
        self.assertIn("need a verified", self.chat("Imagine: " + INVOICE)[0])
        self.assertEqual(self.journal(), after)
        self.chat("Rollback Pi")
        self.assertEqual(json.loads(self.readers(TRACE)), trace)
        self.assertEqual(self.journal(), before)

    def test_historical_answers_are_never_used_in_place_of_current_observations(self):
        self.chat(*seq.lesson())
        old = json.loads(self.readers("Recheck prediction"))
        self.assertEqual((old["status"], old["outcome"]), ("unchanged", "unobserved"))
        self.assertEqual(old["original"], old["current"])
        self.chat("Example: count 3 bags with 2 labels => 6")
        self.assertIn("263", self.one(ASK, "Imagine: " + INVOICE + " | set weigh = 12"))
        self.assertEqual(json.loads(self.chat("Recheck prediction")[0]), old)
        self.chat("Checkpoint Pi", "Example: " + INVOICE + " => 16907")
        same = json.loads(self.chat("Recheck prediction")[0])
        self.assertEqual((same["status"], same["outcome"]), ("refreshed", "confirmed"))
        self.assertEqual(same["original"], old["original"])
        self.assertNotEqual(same["original"]["sources"], same["current"]["sources"])
        self.chat("Rollback Pi", "Example: " + INVOICE + " => 19")
        now = json.loads(self.chat("Recheck prediction")[0])
        self.assertEqual((now["status"], now["outcome"], now["readings"]), ("withdrawn", "refuted", [19]))
        self.assertIsNone(now["current"])
        self.assertEqual(now["original"], old["original"])
        self.assertIn("recorded answer is 19", self.chat("What did you predict?")[0])
        self.chat("Rollback Pi")
        self.assertEqual(json.loads(self.chat("Recheck prediction")[0]), old)

    def test_fractional_lesson_does_not_erase_other_observations(self):
        prompt = seq.WEIGH.format(a=5, b=4)
        self.chat(*seq.examples(seq.WEIGH, seq.SOURCES, seq.weight), prompt,
                  "Example: " + prompt + " => 126", "Example: weigh 7 beams with 2 struts => 7 / 2")
        result = json.loads(self.chat("Recheck prediction")[0])
        self.assertEqual((result["status"], result["outcome"], result["readings"]),
                         ("withdrawn", "confirmed", [126]))
        self.chat("Example: " + prompt + " => 5 / 4")
        result = json.loads(self.chat("Recheck prediction")[0])
        self.assertEqual(result["outcome"], "conflicting")
        self.assertEqual(set(result["readings"]), {126, "5/4"})

    def test_terrain_can_block_a_calculation_without_erasing_a_reported_answer(self):
        points = [(5, 2), (8, 3), (4, 2), (9, 3), (6, 4), (7, 2)]
        self.chat("Body episode 4 0 1", *(f"Example: walk from {a} to {b} => {2 * (a-b)}" for a, b in points),
                  "walk from 15 to 13", "Example: walk from 15 to 13 => 4", "Body terrain ridge 1")
        result = json.loads(self.chat("Recheck prediction")[0])
        self.assertEqual((result["status"], result["outcome"], result["readings"]),
                         ("withdrawn", "confirmed", [4]))

    def test_archived_pages_recheck_in_order_and_damaged_page_is_isolated(self):
        prompts = [seq.WEIGH.format(a=a, b=4) for a in range(5, 31)]
        self.chat(*seq.examples(seq.WEIGH, seq.SOURCES, seq.weight), *prompts, prompts[-1])
        pages = self.chat("Prediction history", "Prediction history 2", "Prediction history 3",
                          "Prediction history 4")
        records = [r for page in pages for r in json.loads(page)]
        self.assertEqual([r["question"] for r in records], prompts[::-1])
        self.assertEqual([r["answer"] for r in records], [seq.weight(a, 4) for a in range(30, 4, -1)])
        self.assertEqual(json.loads(self.one(SELF, "ask", "Recheck prediction 26"))["original"], records[-1])
        self.assertIn("Choose a prediction", self.chat("Recheck prediction 27")[0])
        self.chat("Checkpoint Pi")
        (self.profile / "predictions-0.state").write_bytes(b"corrupt")
        self.assertIn("cannot verify", self.chat("Recheck prediction 26")[0])
        self.assertEqual(self.chat("Prediction history"), pages[:1])
        self.assertEqual(json.loads(self.chat("Trace prediction: " + prompts[0])[0]), records[-1])
        self.chat("Rollback Pi")
        self.assertEqual(self.chat("Prediction history 4"), pages[-1:])

    def test_direct_inventory_prediction_and_nested_ask_share_history(self):
        self.chat(*seq.examples(seq.WEIGH, seq.SOURCES, seq.weight), seq.WEIGH.format(a=5, b=4),
                  "Use weigh to estimate grams", "We have 9 beams", "We have 3 struts")
        asked = "weigh 8 beams with 3 struts"
        direct = "weigh 9 beams with 3 struts"
        self.one(ASK, asked)
        result = self.chat("Using our inventory, how many grams?", "Run program ask | Prediction history")
        self.assertIn("Estimated " + str(seq.weight(9, 3)), result[0])
        saved = json.loads(result[1])
        self.assertEqual([r["question"] for r in saved[:2]], [direct, asked])
        self.assertEqual(saved[0], json.loads(self.one(SELF, "ask", "Trace prediction: " + direct)))
        self.one(ASK, "Imagine: " + asked + " | set @a = 99")
        self.assertEqual(json.loads(self.chat("Prediction history")[0]), saved)

    def test_a_transferred_prediction_can_be_checked_and_then_withdrawn_from_action(self):
        # Teach the boundary on the first argument. The new task uses the
        # second argument for the boundary and learns two new responses.
        source = "charge {a} crates with {b} extras"
        target = "cool {a} units for {b} minutes"
        first = [(1,4),(2,7),(4,3),(5,9),(8,10),(7,6),(3,1),(6,8)]
        few = [(1,4),(6,3),(1,11),(6,8),(3,2),(3,10)]
        question = "cool 1 units for 2 minutes"
        self.chat(*seq.examples(source, first, lambda a,b: 3*b+7 if a < 5 else 2*b+11),
                  "charge 7 crates with 9 extras",
                  *seq.examples(target, few, lambda a,b: 5*a+1 if b < 5 else 7*a+2))
        self.assertEqual(self.one(ASK, question), "6")
        original = json.loads(self.one(SELF, "ask", "Recheck prediction"))["original"]
        self.assertEqual(original["sources"][target.format(a="@a", b="@b")]["basis_order"], [1, 0])

        # Supply a real measuring instrument only after the forecast has
        # survived a restart. A decoy first row must remain unmeasured.
        root = Path(__file__).resolve().parents[1]
        for folder in ("src", "examples/native"):
            shutil.copytree(root / folder, self.root / folder, dirs_exist_ok=True,
                            ignore=shutil.ignore_patterns("measurements", "golden"))
        compiler = "pic.exe" if sys.platform == "win32" else "pic"
        shutil.copy2(root / "seed" / compiler, self.root / "out")
        (self.profile / "pi.genome").write_bytes(b"days 1\nattempts 0\ncap 40\nshards 1\ndreams 0\nnightwords 0\n")
        folder = self.root / "examples/native/measurements"
        folder.mkdir()
        (folder / "cool.pair").write_bytes(b"cool @a units for @b minutes\n2 7 16\n1 2 6\n")
        with self.store.session():
            night = subprocess.check_output([CHAT], input="Sleep\n", cwd=self.root, text=True, timeout=120)
        self.assertIn("Measured pair/cool at 1 2: 6.", night)
        self.assertRegex(night, r"Job \d+ \(mind\) done\.")
        self.assertNotIn("cool 2 units for 7 minutes", (self.profile / "demonstrations.txt").read_text())
        checked = json.loads(self.one(SELF, "ask", "Recheck prediction"))
        self.assertEqual(checked["original"], original)
        self.assertEqual((checked["status"], checked["readings"]), ("refreshed", [6]))
        self.assertEqual(checked["changed_sources"], [target.format(a="@a", b="@b")])
        request = "route 6 2 for cool @station units for 2 minutes"
        self.chat("Body episode 1 0 1", "Checkpoint Pi")
        self.assertIn("job 1 of 6", self.inspect("Body plan " + request)[0])
        self.chat("Example: charge 1 crates with 4 extras => 500")
        self.assertIn("Task stopped.", self.inspect("Body act " + request)[0])
        withdrawn = json.loads(self.one(ASK, "Recheck prediction"))
        self.assertEqual((withdrawn["status"], withdrawn["outcome"]), ("withdrawn", "confirmed"))
        self.assertCountEqual(withdrawn["changed_sources"],
                              [p.format(a="@a", b="@b") for p in (source, target)])
        self.chat("Rollback Pi")
        self.assertIn("1 of 6", self.chat("Body act " + request)[0])

    def test_transfer_records_concept_origin_separately_from_calls(self):
        source = "charge {a} crates with {b} extras"
        target = "cool {a} units for {b} minutes"
        rows = [(1,4),(2,7),(5,3),(1,9),(2,10),(5,6),(3,1),(3,8)]
        few = [(1,4),(6,3),(1,11),(6,8),(3,2),(3,10)]
        ask = "cool 7 units for 9 minutes"
        self.chat(*seq.examples(source, rows, lambda a,b: 3*a+7 if a+b < 10 else 2*a+11),
                  "charge 7 crates with 9 extras",
                  *seq.examples(target, few, lambda a,b: 5*a+13 if a+b < 10 else 7*a+2), ask)
        trace = json.loads(self.chat("Trace prediction: " + ask)[0])
        a, b = [p.format(a="@a", b="@b") for p in (source, target)]
        self.assertEqual(trace["steps"], [[b, [7, 9], 51]])
        self.assertEqual(trace["sources"][b]["basis"], a)
        self.assertEqual(trace["sources"][a]["count"], 8)
        self.chat("Example: charge 7 crates with 9 extras => 90")
        self.assertEqual(self.chat("Trace prediction: " + ask), [REFUSE])


if __name__ == "__main__":
    unittest.main(verbosity=2)
