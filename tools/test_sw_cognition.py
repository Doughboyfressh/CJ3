"""Exercise compiled learned rules, guest failures and live managed predictions."""
from itertools import product
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import sequence_lessons as seq
from test_object_chat import ManagedChat
from test_shared_tasks import PACK, ROUTE

ROOT = Path(__file__).resolve().parents[1]
COMPILER = CHAT = None
if __name__ == "__main__" and len(sys.argv) >= 3:
    COMPILER, CHAT = (Path(sys.argv.pop(1)).resolve() for _ in range(2))

DRIVER = r'''
import "../../src/pi/mindcore.pi"

skill main() -> Any {
  let cases = json_parse(read_file(arg(1)))
  let lib = word_decode(read_file(arg(2)))
  let term = ["w",1,[["w",0,[["v","x"]]]]]
  let results = []
  for row in cases {
    let m = mark()
    let result = null
    if row[0] == "word" {
      let result = swc_word(term,lib,row[1],row[2])
    } else if row[0] == "callback" or row[0] == "reuse" {
      let words = word_decode(if row[0] == "callback" { row[3] } else { row[1] })
      if words == null { do fail("invalid callback test library") }
      let call = ["w",len(words)-1,[["v","x"]]]
      if row[0] == "callback" { let result = swc_word(call,words,row[1],row[2]) }
      else {
        let program = swc_word_compile(call,words)
        if program == null { do fail("expected a compiled word") }
        let result = []
        for test in row[2] {
          let result = append(result,swc_run(program,test[0],test[1],test[2]))
        }
      }
    } else if row[0] == "readings" {
      let result = swc_readings(row[1],row[2],row[3],row[4],row[5])
    } else {
      let result = swc_execute(row[0],row[1],row[2],row[3])
    }
    let results = append(results,release(m,result))
  }
  return json_text(results)
}
'''
A, B = ["v", 0], ["v", 1]
ZERO, ONE = ["k", 0], ["k", 1]


@unittest.skipUnless(COMPILER, "supply compiler and chat")
class CognitiveGuest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        (ROOT / "out").mkdir(exist_ok=True)
        temp = tempfile.TemporaryDirectory(dir=ROOT / "out")
        cls.addClassCleanup(temp.cleanup)
        cls.root = Path(temp.name)
        cls.binary = cls.root / ("cognitive" + COMPILER.suffix)
        source = cls.root / "cognitive.pi"
        source.write_bytes(DRIVER.encode())
        subprocess.check_output([COMPILER, source, cls.binary], cwd=ROOT, timeout=120)
        if not cls.binary.is_file():
            raise RuntimeError("cognitive guest driver did not compile")

    def evaluate(self, rows):
        data = self.root / "cases.json"
        data.write_text(json.dumps(rows, separators=(",", ":")))
        vocab = ROOT / "research/eating/pi-mind-reuse/measured/library-true.txt"
        return json.loads(subprocess.check_output([self.binary, data, vocab], cwd=self.root, timeout=120))

    def test_halt_budget_disagreement_dead_arm_and_unsupported(self):
        program = ["*", ["+", A, B], B]
        guarded = ["if", ["<", B, A], ["%", A, ["k", 3]], ["//", ONE, ZERO]]
        quotient = ["//", A, ["k", 2]]
        computed_divisor = ["//", A, ["+", B, ONE]]
        self.assertEqual(self.evaluate([
            [program, [4, 1], 5, 3], [program, [4, 1], 5, 2],
            [program, [4, 1], 6, 64], [program, [0, 0], 0, 3],
            [guarded, [8, 1], 2, 64], [guarded, [1, 8], 0, 64],
            [quotient, [-12, 1], -6, 64], [computed_divisor, [12, 2], 4, 64],
        ]), [[5, 2], None, None, [0, 2], [2, 4], None, [-6, 1], [4, None]])

    def test_point_and_target_require_complete_matching_guest_runs(self):
        first = ["op", "head", [["v", "x"]]]
        last = ["op", "last", [["v", "x"]]]
        tree = ["if", ["<", A, B], ["*", ["+", A, B], B], A]
        body = ["op", "ite", [["op", "<", [first, last]],
                              ["op", "*", [["op", "+", [first, last]], last]], first]]
        quick, slow = [5, 2], [1, 2]
        # The short branch needs four fetches. The longer one needs six.
        # Disagreeing only at the target must also withhold the test point.
        self.assertEqual(self.evaluate([
            ["readings", tree, body, quick, None, 4],
            ["readings", tree, body, quick, slow, 4],
            ["readings", tree, body, slow, quick, 4],
            ["readings", tree, body, quick, slow, 6],
            ["readings", tree, first, quick, slow, 6],
            ["readings", tree, first, slow, None, 6],
        ]), [[5, None], None, None, [5, 6], None, None])

    def test_compiled_map_reductions_and_guards_on_all_triples(self):
        triples = list(product(range(10), repeat=3))
        rows = self.evaluate([["word", xs, 64] for xs in triples])
        self.assertEqual(len(rows), len(triples))
        for (a, b, c), (answer, retired) in zip(triples, rows):
            h = (2*(a+1) + 8*(b+1) + 4) % 11
            self.assertEqual(answer, (7*h*h + 2*(c+1) + 5) % 11)
            self.assertTrue(0 < retired < 64)
        self.assertEqual(self.evaluate([["word", [10, 2, 5], 64], ["word", [4, 2, 5], 1]]),
                         [None, None])

    def test_forwarded_callbacks_keep_their_local_element_and_accumulator(self):
        # A wrapper swaps the two parameters. A literal fold's p0 belongs
        # to the accumulator even though the outer word takes a list at p0.
        mapped = "F,L L map p0 p1\nL,F L w0 p1 p0\nL I sum w1 p0 + e 1"
        folded = "F2,L I fold p0 7 p1\nL,F2 I w0 p1 p0\nL I w1 p0 - p0 e"
        filtered = "P,L L filter p0 p1\nL I sum w0 < e 5 p0"
        rows, expected = [], []
        for xs in ([1, 2, 3], [6, 4, 9], [0, 0, 0]):
            for wrapped, direct, steps, answer in (
                (mapped, "L I sum map + e 1 p0", 5, sum(xs) + 3),
                (folded, "L I fold - p0 e 7 p0", 3, 7 - sum(xs)),
            ):
                for words in (direct, wrapped):
                    rows.extend([["callback", xs, steps + 1, words], ["callback", xs, steps, words]])
                    expected.extend([[answer, steps], None])
        rows.extend([["callback", [6, 4, 9], 13, filtered], ["callback", [6, 4, 9], 12, filtered]])
        expected.extend([[4, 12], None])
        self.assertEqual(self.evaluate(rows), expected)

    def test_abbreviating_a_callback_does_not_bypass_the_guest_budget(self):
        # The scalar word adds a call boundary but no arithmetic. Twenty
        # reversals put the old projection just at its nesting limit.
        prefix = "I I + p0 1\nL I sum " + "rev " * 20 + "map "
        for body in ("+ e 1", "w0 e"):
            text = prefix + body + " p0"
            self.assertEqual(self.evaluate([["callback", [0, 2, 3], n, text] for n in (6, 5)]),
                             [[8, 5], None])
        # Projection is specific to triples and supported predicates.
        self.assertEqual(self.evaluate([
            ["callback", [2, 3], 1, "L I len p0"],
            ["callback", [6, 5, 9], 1, "L I sum filter isprime e p0"],
        ]), [[2, None], [5, None]])

    def test_filter_order_and_reductions_match_native_and_independent_answers(self):
        prefix = "P,L L filter p0 p1\nL,P L w0 p1 p0\nL I "
        rows, expected = [], []
        for xs in product((-2, 0, 1, 4), repeat=3):
            keep = [x for x in xs if x > 0]
            for op, answer in (
                ("sum", sum(keep)), ("len", len(keep)),
                ("head", keep[0] if keep else None), ("last", keep[-1] if keep else None),
                ("minl", min(keep, default=None)), ("maxl", max(keep, default=None)),
                ("fold - p0 e 7", 7 - sum(keep)), ("sum filter < e 3", sum(x for x in keep if x < 3)),
                ("head rev", keep[-1] if keep else None),
                ("len tail", len(keep) - 1 if keep else None),
                ("head tail", keep[1] if len(keep) > 1 else None),
                ("sum tail rev", sum(keep[:-1]) if keep else None),
                ("sum tail tail", sum(keep[2:]) if len(keep) > 1 else None),
                ("fold - p0 e 7 tail", 7 - sum(keep[1:]) if keep else None),
            ):
                rows.append(["callback", xs, 64, prefix + op + " w1 p0 < 0 e"])
                expected.append(answer)
        results = self.evaluate(rows)
        self.assertEqual(len(results), len(rows))
        for case, answer, result in zip(rows, expected, results):
            if answer is None:
                self.assertIsNone(result, case)
            else:
                self.assertEqual(result[0], answer, case)
                self.assertIsNotNone(result[1], case)
                self.assertTrue(0 < result[1] < 64, case)

    def test_filter_guards_survive_reuse_and_reject_disagreement_or_timeout(self):
        # Run one compiled program against different presence masks. An
        # excluded zero would divide by zero if the map were eager.
        squares = "L I sum map ite == e 0 // 1 0 * e e filter < 0 e p0"
        runs = [
            [[0, 2, 3], 13, 18], [[0, 2, 3], 13, 17], [[0, 2, 3], 14, 64],
            [[0, 0, 0], 0, 12], [[0, 0, 0], 0, 11], [[9, 1, 7], 131, 21],
        ]
        self.assertEqual(self.evaluate([["reuse", squares, runs]]),
                         [[[13, 17], None, None, [0, 11], None, [131, 20]]])
        # No item survived. Even a forged native zero or fold seed cannot
        # justify a selected empty read, but a guard may skip it.
        for op in ("head", "last", "minl", "maxl", "sum tail", "len tail", "fold + p0 e 7 tail"):
            expr = op + " filter < 0 e p0"
            guarded = "L I ite == len filter < 0 e p0 0 99 " + expr
            empty = 7 if op.startswith("fold") else 0
            absent, skipped = self.evaluate([
                ["reuse", "L I " + expr, [[[0, 0, 0], empty, 64]]],
                ["callback", [0, 0, 0], 64, guarded],
            ])
            self.assertEqual(absent, [None])
            self.assertEqual(skipped, [99, 9])

    def test_filter_and_equivalent_numeric_tree_share_execution_counts(self):
        terms = [["if", ["<", ZERO, x], x, ZERO] for x in (A, B, ["v", 2])]
        tree = ["+", ["+", terms[0], terms[1]], terms[2]]
        word = "L I sum filter < 0 e p0"
        rows, expected = [], []
        for xs in product((0, 3), repeat=3):
            # A surviving item executes one more jump. HALT is fetched
            # after all retired instructions in both execution paths.
            steps = 11 + xs.count(3)
            for budget in (steps, steps + 1):
                rows.extend([[tree, xs, sum(xs), budget], ["callback", xs, budget, word]])
                expected.extend([None if budget == steps else [sum(xs), steps]] * 2)
        self.assertEqual(self.evaluate(rows), expected)


@unittest.skipUnless(CHAT, "supply compiler and chat")
class CognitiveDecision(ManagedChat):
    binary = CHAT

    def test_filtered_job_count_agrees_in_conversation_and_action(self):
        self.state.with_name("pi_vocab.txt").write_bytes(
            b"P,L L filter p0 p1\nL I sum tail w0 < 0 e p0\n")
        train = [(1, 2, 3), (0, 3, 4), (6, 0, 2), (1, 2, 0),
                 (2, 0, 0), (0, 5, 0), (0, 0, 6), (1, 4, 5)]
        samples = []
        for a, b, c in train:
            keep = [x for x in (a, b, c) if x > 0]
            samples.append(f"Example: batch {a} with {b} plus {c} => {sum(keep[1:])}")
        self.chat(*samples, "Body episode 4 0 1")
        route = "route 6 2 for batch @station with 2 plus 5"
        answer, why, plan, blocked = self.inspect(
            "Batch 4 with 2 plus 5", "Why?", "Body plan " + route,
            "Body act route 6 2 for batch 0 with 0 plus 0")
        self.assertEqual(answer, "7")
        self.assertIn("w1(x)", why)
        self.assertIn("1 of 7", plan)
        self.assertIn("No changes made", blocked)
        self.assertIn("1 of 7", self.chat("Body act " + route)[0])

    def test_later_explanation_blocks_disputed_deliveries_until_measured(self):
        pattern = "charge {a} beams with {b} struts"
        goal = pattern.format(a=1, b=0)
        route = "route 6 2 for charge @station beams with 0 struts"
        # The first five charges fit either weight - 7 or score - 7.
        # At station one the candidates would open 3 and 10 jobs.
        first = self.chat(*seq.examples(seq.WEIGH, seq.SOURCES, seq.weight),
                          seq.WEIGH.format(a=5, b=4),
                          *seq.examples(pattern, [(i, i) for i in range(1, 6)],
                                        lambda a, b: seq.weight(a, b) - 7), goal,
                          "Body episode 1 0 1", "Body plan " + route)
        self.assertEqual(first[-3], "3")
        self.assertIn("job 1 of 3", first[-1])
        self.chat(*seq.examples("score {a} beams with {b} struts", seq.SOURCES,
                                lambda a, b: seq.weight(a, b) + 7 * (a - b)),
                  "score 5 beams with 4 struts", "Checkpoint Pi")
        imagined, plan, action, same, question = self.inspect(
            "Imagine: " + goal, "Body plan " + route, "Body act " + route,
            "Body plan route 6 2 for charge 1 beams with 1 struts", goal)
        self.assertNotIn("Simulated prediction", imagined)
        for refusal in (plan, action):
            self.assertIn("Task stopped.", refusal)
        self.assertIn("job 1 of 6", same)
        self.assertIn("charge 0 beams with 1 struts?", question)
        self.assertEqual(self.chat("Discovery answer: 1"), ["3"])
        self.assertIn("1 of 3", self.chat("Body act " + route)[0])
        self.chat("Rollback Pi")
        self.assertIn("Task stopped.", self.inspect("Body act " + route)[0])

    def test_disputed_input_to_a_nested_rule_blocks_every_prediction(self):
        # Both charge laws fit every charge and square observation. At
        # (1, 0) the two charges are 3 and 4, so charge² - 4 is 5 or 12.
        diagonal = [(i, i) for i in range(1, 6)]
        goal = "square 1 beams with 0 struts"
        route = "route 6 2 for square @station beams with 0 struts"
        estimate = ("Assume 1 beams", "Assume 0 struts", "How many parcels?")
        queries = (goal, "Imagine: " + goal, *estimate)
        self.chat(*seq.examples(seq.WEIGH, seq.SOURCES, seq.weight),
                  seq.WEIGH.format(a=5, b=4),
                  *seq.examples("charge {a} beams with {b} struts", diagonal,
                                lambda a, b: seq.weight(a, b) - 7),
                  "charge 1 beams with 0 struts",
                  *seq.examples("square {a} beams with {b} struts", diagonal,
                                lambda a, b: (seq.weight(a, b) - 7)**2 - 4),
                  goal, "Use square to estimate parcels", "Body episode 1 0 1")
        before = self.inspect(*queries, "Body plan " + route)
        self.assertEqual(before[0], "5")
        self.assertIn("prediction: 5", before[1])
        self.assertIn("Estimated 5 parcels", before[-2])
        self.assertIn("job 1 of 5", before[-1])

        self.chat(*seq.examples("score {a} beams with {b} struts", seq.SOURCES,
                                lambda a, b: seq.weight(a, b) + a - b),
                  "score 5 beams with 4 struts")
        blocked = self.inspect(*queries, "Body act " + route)
        self.assertIn("I need", blocked[0])
        self.assertNotIn("Simulated prediction", blocked[1])
        self.assertNotIn("Estimated", blocked[-2])
        self.assertIn("Task stopped.", blocked[-1])
        models, futures = self.inspect(
            "Compare models: " + goal,
            "Compare futures: square 1 beams with 0 to 1 struts | 1 step | budget 1 | minimize")
        self.assertIn("cannot verify", models)
        self.assertIn("No recommendation", futures)

        # Only the intermediate result is supplied, never the requested answer.
        self.chat("Example: charge 0 beams with 1 struts => 1")
        # The pending estimate can answer as soon as an assumption is
        # repeated. Compare the four decisions, not acknowledgements.
        after = self.inspect(*queries, "Body plan " + route)
        self.assertEqual(after[:2] + after[-2:], before[:2] + before[-2:])
        self.assertIn("1 of 5", self.chat("Body act " + route)[0])

    def test_ordinary_prediction_and_delivery_use_the_same_calculation(self):
        first = self.chat(*PACK, "pack 11 crates with 7 extras", "Why?")
        self.assertEqual(first[-2], "126")
        self.assertIn("Softwell retired 2 instructions", first[-1])
        self.chat("Body episode 4 0 1")
        answer, why, imagined, plan = self.inspect(
            "pack 4 crates with 1 extras", "Why?", "Imagine: pack 4 crates with 1 extras",
            "Body plan " + ROUTE)
        self.assertEqual(answer, "5")
        self.assertIn("Softwell retired 2 instructions", why)
        self.assertIn("prediction: 5", imagined)
        self.assertIn("job 1 of 5", plan)
        self.assertIn("1 of 5", self.chat("Body act " + ROUTE)[0])

    def test_seventeenth_source_can_veto_a_delivery(self):
        route = "route 6 2 for charge @station beams with 0 struts"
        baseline = self.chat(*seq.examples(seq.WEIGH, seq.SOURCES, seq.weight),
                             seq.WEIGH.format(a=5, b=4),
                             *seq.examples("charge {a} beams with {b} struts", [(i, i) for i in range(1, 6)],
                                           lambda a, b: seq.weight(a, b) - 7),
                             "charge 1 beams with 0 struts", "Body episode 1 0 1", "Body plan " + route)
        self.assertIn("job 1 of 3", baseline[-1])

        # Build a larger saved library without training 16 polynomials in
        # separate conversations. Pi must still verify each representation
        # against its eight journal rows and the five charge examples.
        journal = self.state.with_name("demonstrations.txt")
        cache = self.state.with_name("cognition.txt")
        state = json.loads(cache.read_bytes().strip().splitlines()[-1][:-4])
        lib = state["library"]
        weight = lib[seq.WEIGH.format(a="@a", b="@b")]
        head, last = (["op", op, [["v", "x"]]] for op in ("head", "last"))
        lines = []
        for i, letter in enumerate("abcdefghijklmnop", 1):
            # At (1, 0) weight and fifteen variants agree. The last source
            # in name order alone implies eight jobs instead of three.
            name = "weight" + letter + " {a} beams with {b} struts"
            scale, axis = (5, 0) if i == 16 else (-i, 1)
            tree = ["+", weight["tree"], ["*", ["k", scale], ["*", ["-", A, B], [A, B][axis]]]]
            diff = ["op", "-", [head, last]]
            term = ["op", "*", [["q", scale], ["op", "*", [diff, [head, last][axis]]]]]
            mind = ["op", "+", [weight["mind"], term]]
            examples = []
            for a, b in seq.SOURCES:
                y = seq.weight(a, b) + scale * (a-b) * (a, b)[axis]
                examples.append([[a, b], y])
                lines.append(f"answer|{name.format(a=a, b=b)}||{y}|end")
            lib[name.format(a="@a", b="@b")] = dict(weight, tree=tree, mind=mind, examples=examples)
        journal.write_bytes(journal.read_bytes() + ("\n" + "\n".join(lines) + "\n").encode())
        cache.write_bytes(cache.read_bytes() + json.dumps(state, separators=(",", ":")).encode() + b"|end\n")

        before = self.state.read_bytes()
        agreed, disputed, action = self.chat("Body plan route 6 2 for charge 1 beams with 1 struts",
                                             "Body plan " + route, "Body act " + route)
        self.assertIn("job 1 of 6", agreed)
        self.assertIn("Task stopped.", disputed)
        self.assertIn("Task stopped.", action)
        self.assertEqual(self.state.read_bytes(), before)


if __name__ == "__main__":
    unittest.main(verbosity=2)
