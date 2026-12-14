"""Drive physical walks, ordinary numeric discovery and rollback through native chat."""
import json
from pathlib import Path
import subprocess
import sys
import unittest

from test_object_chat import ManagedChat, STATIONS
from test_station_chat import LESSONS


CHAT = Path(sys.argv.pop(1)).resolve() if __name__ == "__main__" and len(sys.argv) > 1 else None
RECORD = "Body record energy"


@unittest.skipUnless(CHAT, "supply native chat")
class WalkEnergy(ManagedChat):
    binary = CHAT

    def setUp(self):
        super().setUp()
        self.examples = self.state.with_name("demonstrations.txt")

    def rows(self):
        return [line for line in self.examples.read_text().splitlines() if line]

    def ask_many(self, prompts):
        # Comparisons and interventions return multiline explanations.
        with self.store.session():
            return [subprocess.check_output([CHAT, "ask", prompt], cwd=self.root,
                                            encoding="utf-8", timeout=90) for prompt in prompts]

    @staticmethod
    def measured(frames, start, end):
        # An independent forward scan. Do not assume a cost per step.
        return sum(frames[i - 1]["sense"]["energy"] - frames[i]["sense"]["energy"]
                   for i in range(start + 1, end + 1)
                   if frames[i - 1]["sense"]["x"] != frames[i]["sense"]["x"])

    def test_six_measured_walks_teach_a_new_pair_across_restarts_and_rollback(self):
        start = json.loads(self.chat("Body episode 4 0 1", "Body sense")[-1])
        commands = [f"Body visit {n}" for n in (6, 3, 7, 1, 8, 2)]
        stations, trace = map(json.loads, self.chat(*commands, STATIONS, "Body trace")[-2:])
        self.assertEqual(len(stations["visits"]), 6)
        self.assertFalse(self.examples.exists())
        self.assertIn("Pi checkpoint saved", self.chat("Checkpoint Pi")[0])
        body = self.state.read_bytes()
        reply, reason = self.inspect(RECORD, "Why?")
        self.assertIn("Recorded 6", reply)
        self.assertIn("steps", reason)
        previous = start["tick"]
        expected = []
        for visit in stations["visits"]:
            cost = self.measured(trace["frames"], previous, visit["tick"])
            previous = visit["tick"]
            lo, hi = sorted((visit["from"], visit["to"]))
            expected.append(f"answer|walk from {lo} to {hi}|body-energy|{cost}|end")
        self.assertEqual(self.rows(), expected)
        saved = self.examples.read_bytes()
        answer, why = self.inspect("walk from 2 to 9", "Why?")
        self.assertEqual(answer, "14")
        self.assertIn("6 recorded examples", why)
        self.assertIn("last two reserved", why)
        reverse, imagined = self.inspect("walk from 9 to 2?", "Imagine: walk from 9 to 2")
        self.assertEqual(reverse, answer)
        self.assertIn("Simulated prediction: 14.", imagined)
        self.assertIn("Verified demonstration programs: 1", self.inspect("Cognition status")[0])
        self.assertIn("already recorded", self.inspect(RECORD)[0])
        actual = json.loads(self.chat("Body visit 9", "Body trace")[-1])["frames"]
        self.assertEqual(actual[-1]["sense"]["x"] + 1, 9)
        self.assertEqual(self.measured(actual, previous, len(actual) - 1), int(answer))
        self.assertEqual(self.examples.read_bytes(), saved)
        self.chat("Rollback Pi")
        self.assertEqual(self.state.read_bytes(), body)
        self.assertFalse(self.examples.exists())
        self.assertIn("Verified demonstration programs: 0", self.inspect("Cognition status")[0])
        self.inspect(RECORD)
        self.assertEqual(self.examples.read_bytes(), saved)

    def test_explicit_export_adopts_matching_user_examples_without_counting_them_twice(self):
        path = (4, 6, 3, 7, 1, 8, 2)
        examples = [f"Example: walk from {min(a, b)} to {max(a, b)} => {2*abs(b-a)}"
                    for a, b in zip(path, path[1:])]
        self.chat(*examples, "Body episode 4 0 1", *(f"Body visit {n}" for n in path[1:]))
        # The numerical lesson is directional until an explicit physical
        # export corroborates every example. The evidence has six inputs.
        self.assertEqual(self.inspect("walk from 9 to 2"), ["-14"])
        prefix = self.examples.read_bytes()
        self.chat("Checkpoint Pi")
        export, forward, reverse, reason = self.inspect(RECORD, "walk from 2 to 9", "walk from 9 to 2", "Why?")
        self.assertIn("Recorded 6", export)
        self.assertEqual((forward, reverse), ("14", "14"))
        self.assertIn("6 recorded examples", reason)
        body_rows = [line for line in self.rows() if "|body-energy|" in line]
        self.assertEqual(len(body_rows), 6)
        saved = self.examples.read_bytes()
        self.assertTrue(saved.startswith(prefix))
        self.assertIn("already recorded", self.inspect(RECORD)[0])
        utterance = "How much energy to walk from 7 to 2?"
        task = "route 6 2 for walk from 7 to @station"
        spoken, plan = self.inspect(utterance, "Body plan " + task)
        self.assertIn("10 walking energy units", spoken)
        self.assertIn("job 1 of 10", plan)
        self.assertIn("1 of 10", self.chat("Body act " + task)[0])
        self.assertEqual(self.examples.read_bytes(), saved)
        self.chat("Rollback Pi")
        self.assertEqual(self.examples.read_bytes(), prefix)
        self.assertEqual(self.inspect("walk from 9 to 2"), ["-14"])

    def test_physical_questions_and_comparisons_share_the_walk_domain(self):
        self.chat("Body episode 4 0 1", "Body study 6", "Checkpoint Pi")
        files = self.state, self.examples, self.examples.with_name("cognition.txt")
        before = [p.read_bytes() for p in files]
        direct = ("walk from 9 to 2??", "walk from 9 to 2 ? ?", "walk\tfrom 9 to 2?.")
        self.assertEqual(self.inspect(*direct), ["14"] * len(direct))
        self.assertIn("Simulated prediction: 14.", self.inspect("Imagine: walk from 9 to 2??")[0])
        # Model comparisons produce multiple lines. Compare the same
        # physical pair in both directions without admitting any new fit.
        comparisons = self.ask_many("Compare models: walk from " + pair for pair in ("2 to 9", "9 to 2"))
        self.assertIn("Prediction 14 ", comparisons[0])
        self.assertEqual(comparisons[0], comparisons[1])
        for answer in self.inspect("walk from 0 to 3", "walk from 2 to 15?", "walk from 2 to 2",
                                   "Imagine: walk from 13 to 12", "Compare models: walk from 12 to 13"):
            self.assertIn("two different stations from 1 to 12", answer)
        self.assertEqual([p.read_bytes() for p in files], before)

    def test_walk_interventions_edit_spoken_endpoints_before_pricing_each_trip(self):
        self.chat("Body episode 4 0 1", "Body study 6", "Checkpoint Pi")
        files = self.state, self.examples, self.examples.with_name("cognition.txt")
        before = [p.read_bytes() for p in files]
        # A no-op, either endpoint moved, and each endpoint crossing the
        # other must all compare against the original cost of 14.
        cases = {"@a = 9": 14, "@a = 7": 10, "@b = 5": 8, "@a = 1": 2, "@b = 11": 4,
                 "@a = 2 | set @b = 9": 14}
        replies = self.ask_many("Imagine: walk from 9 to 2 | set " + edit for edit in cases)
        for (edit, cost), reply in zip(cases.items(), replies):
            with self.subTest(edit=edit):
                self.assertIn(f"Simulated prediction: {cost}. Change: {cost - 14}.", reply)
        # A valid changed trip cannot repair an invalid baseline, or vice versa.
        invalid = ("13 to 2 | set @a = 9", "2 to 2 | set @a = 9",
                   "9 to 2 | set @a = 0", "9 to 2 | set @b = 13", "9 to 2 | set @b = 9")
        for case, reply in zip(invalid, self.ask_many("Imagine: walk from " + q for q in invalid)):
            with self.subTest(case=case):
                self.assertIn("two different stations from 1 to 12", reply)
                self.assertNotIn("Simulated prediction:", reply)
        self.assertEqual([p.read_bytes() for p in files], before)

    def test_user_walk_interventions_preserve_direction(self):
        pairs = ((9, 4), (5, 3), (7, 2), (8, 5), (12, 6), (4, 3))
        self.chat(*(f"Example: walk from {a} to {b} => {a - b}" for a, b in pairs),
                  "Body episode 4 0 1", "walk from 9 to 2")
        reply, = self.ask_many(["Imagine: walk from 9 to 2 | set @b = 11"])
        self.assertIn("Simulated prediction: -2. Change: -9.", reply)

    def test_only_direct_visits_count_and_reverse_pairs_count_once(self):
        self.assertIn("direct walk", self.chat(RECORD)[0])
        self.chat("Body episode 4 0 1", *LESSONS)
        self.inspect(RECORD)
        self.assertEqual(self.rows(), ["answer|walk from 4 to 6|body-energy|4|end",
                                       "answer|walk from 3 to 6|body-energy|6|end"])
        saved = self.examples.read_bytes()
        self.chat("Body episode 9 1 3", "Body follow nera miro")
        self.assertIn("direct walk", self.inspect(RECORD)[0])
        self.assertEqual(self.examples.read_bytes(), saved)
        history = self.chat("Body call luna", "Body visit 11", "Body visit 10", "Body find luna", STATIONS)
        self.assertEqual([v["to"] for v in json.loads(history[-1])["visits"]], [7, 11, 10, 7])
        self.inspect(RECORD)
        self.assertTrue(self.examples.read_bytes().startswith(saved))
        self.assertEqual(self.rows()[2:], ["answer|walk from 7 to 11|body-energy|8|end",
                                           "answer|walk from 10 to 11|body-energy|2|end"])

    def test_conflict_at_last_pair_rejects_entire_batch_and_keeps_other_examples(self):
        self.chat("Example: pack 2 crates with 3 extras => 15", "Example: walk from 4 to 6 => 4",
                  "Body episode 4 0 1", "Body visit 6", "Body visit 3", "Body visit 7")
        prefix = self.examples.read_bytes()
        self.chat("Checkpoint Pi", "Example: walk from 3 to 7 => 3 + 7")
        conflict = self.examples.read_bytes()
        self.assertNotEqual(prefix, conflict)
        self.assertIn("conflict", self.inspect(RECORD)[0])
        self.assertEqual(self.examples.read_bytes(), conflict)
        self.chat("Rollback Pi")
        self.assertEqual(self.examples.read_bytes(), prefix)
        self.assertIn("Recorded 2", self.inspect(RECORD)[0])
        self.assertTrue(self.examples.read_bytes().startswith(prefix))
        self.assertEqual(self.rows()[2:], ["answer|walk from 3 to 6|body-energy|6|end",
                                           "answer|walk from 3 to 7|body-energy|8|end"])

    def test_directional_user_lessons_are_preserved(self):
        self.chat("Example: walk from 9 to 4 => 9 - 4", "Example: walk from 5 to 3 => 5 - 3",
                  "Body episode 4 0 1", "Body visit 6")
        before = self.examples.read_bytes()
        self.assertEqual(self.inspect("walk from 9 to 2"), ["7"])
        self.assertIn("conflict", self.inspect(RECORD)[0])
        self.assertEqual(self.examples.read_bytes(), before)
        self.assertEqual(self.inspect("walk from 9 to 2"), ["7"])

    def test_distinct_lower_first_user_program_cannot_be_claimed_by_the_body(self):
        self.chat("Example: walk from 2 to 9 => 9 - 2", "Example: walk from 1 to 8 => 8 - 1",
                  "Body episode 4 0 1", "Body visit 6")
        before = self.examples.read_bytes()
        self.assertIn("conflict", self.inspect(RECORD)[0])
        self.assertEqual(self.examples.read_bytes(), before)
        self.assertEqual(self.inspect("walk from 9 to 2"), ["-7"])

    def test_tag_does_not_redirect_corrections_or_other_programs(self):
        self.chat("Body episode 4 0 1", "Body visit 6", RECORD,
                  "Example: walk back 9 to 4 => 9 - 4", "Example: walk back 5 to 3 => 5 - 3")
        self.assertEqual(self.inspect("walk back 9 to 2"), ["7"])
        self.inspect("Example: walk from 9 to 2 => 7")
        self.assertEqual(self.rows()[-1], "answer|walk from 9 to 2||7|end")

    def test_invalid_body_cannot_supply_a_demonstration(self):
        self.chat("Body episode 4 0 1", "Body visit 6")
        self.state.write_bytes(self.state.read_bytes() + b"bad")
        self.assertIn("could not verify", self.inspect(RECORD)[0])
        self.assertFalse(self.examples.exists())


if __name__ == "__main__":
    unittest.main()
