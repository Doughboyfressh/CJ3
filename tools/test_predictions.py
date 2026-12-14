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
