"""Exercise answer follow-ups through the native chat and managed launcher."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]
CHAT = Path(sys.argv.pop(1)).resolve()
JOBS = "rota dispatch | wrap stack load"
SCHEDULE = "Scheduled 58 minutes. wrap=cal stack=ben load=dee."
LUMS = ("The sum of lums for 2 and 3 is 10.", "24",
        "What is the product of lums for 2 and 3?")
SEATS = ("I counted 5 seats in 1 vans", "I counted 10 seats in 2 vans",
         "I counted 15 seats in 3 vans")
LIFT = "Please raise the platform | minimize joules | 2 steps"
PRICED_LIFT = (LIFT + " | boost = 4 amps for 3 ticks | prime = 2 amps for 2 ticks"
               " | lift = 3 amps for 2 ticks")


class AnswerMemory(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.profile = self.root / ".pi-profile"
        for name in ("src", "examples", "tools"):
            shutil.copytree(ROOT / name, self.root / name)
        shutil.copy(ROOT / "pi", self.root)
        (self.root / "out").mkdir()
        shutil.copy(CHAT, self.root / "out" / ("pi-chat.exe" if os.name == "nt" else "pi-chat"))

    def chat(self, *lines):
        command = [sys.executable, self.root / "pi"]
        if len(lines) == 1:
            command.extend(["ask", lines[0]])
        result = subprocess.run(command, input="" if len(lines) == 1 else "\n".join(lines) + "\n",
                                cwd=self.root, text=True, capture_output=True, timeout=60)
        self.assertEqual(result.returncode, 0, result.stderr + result.stdout)
        return result.stdout.strip()

    def notes(self):
        path = self.profile / "brain_memory.txt"
        if not path.exists():
            return []
        return [s for s in path.read_text().splitlines() if s and not s.startswith("#")]

    def standalone(self, line):
        # An independent entry can update the shared evidence without
        # consuming the managed conversation's current answer.
        return subprocess.check_output([CHAT, "ask", line], cwd=self.root,
                                       text=True, timeout=60).strip()

    def test_upgrade_keeps_replayable_queries_and_drops_unbound_results(self):
        self.chat("Cohort bench | flagged | 5 | signal, fault",
                  "Probability of fault given signal in bench?")
        path = self.profile / "pi_chat.state"
        # Reproduce both legacy formats with valid checkpoint checksums.
        header, _, payload = path.read_bytes().splitlines()
        data = json.loads(payload)
        answer = next(v for k, v in data[1] if bytes(k[1]) == b"current_answer")
        answer[1] = [pair for pair in answer[1] if bytes(pair[0][1]) != b"format"]
        query = next(v for k, v in answer[1] if bytes(k[1]) == b"profile_request")
        self.assertTrue(query[1])
        for bound in (True, False):
            if not bound:
                query[1] = []
            raw = json.dumps(data, separators=(",", ":")).encode()
            digest = list(struct.unpack(">8I", hashlib.sha256(raw).digest()))
            path.write_bytes(b"\n".join((header, str(digest).encode(), raw)))
            self.assertIn("5 recorded cases" if bound else "Which result", self.chat("Why?"))

    def test_quantity_replay_after_independent_observations_and_rollback(self):
        answer = "Estimated 35 seats from the assumptions."
        result = self.chat(*SEATS, "Run program ask | How many seats from 7 vans?",
                           "Checkpoint Pi")
        self.assertIn(answer, result)
        self.standalone("I counted 9 wheels in 3 carts")
        self.assertIn("= 35 seats.", self.chat("How did you get that number?"))
        self.standalone("I counted 9 seats in 1 vans")
        self.assertIn("Which result", self.chat("Run program ask | Why?"))
        self.assertIn("ask for a result first", self.chat("Remember that result"))
        self.assertEqual(self.notes(), [])
        self.assertIn("restored", self.chat("Rollback Pi"))
        self.assertIn("= 35 seats.", self.chat("Why?"))
        self.chat("Remember that result")
        self.assertEqual(self.notes(), [answer])

    def test_same_rate_and_count_with_replaced_evidence_need_a_fresh_answer(self):
        self.chat(*SEATS, "Teach language calc => calculate")
        path = self.profile / "quantity_observations.txt"
        for question in ("Explain relationship vans to seats",
                         "Differentiate relationship vans to seats",
                         "How many seats from seven vans?", "Calculate seats(7)",
                         "Differentiate seats_from_vans(x)", "calc seats(7)"):
            with self.subTest(question=question):
                before = path.read_bytes()
                reply = self.chat(question)
                self.assertIn("3 distinct observed", self.chat("Why?"))
                path.write_bytes(before.replace(b"5 seats in 1 vans", b"20 seats in 4 vans"))
                self.assertIn("ask for a result first", self.chat("Remember that result"))
                self.assertEqual(self.notes(), [])
                self.assertEqual(self.chat(question), reply)
                path.write_bytes(before)

    def test_symbolic_quantity_rejects_a_withdrawn_law_across_entries(self):
        self.chat(*SEATS)
        question = "Run program ask | Calculate seats(7)"
        self.assertIn("35", self.chat(question))
        self.assertIn("seats(7) = 35", self.chat("Why?"))
        self.standalone("I counted 9 seats in 1 vans")
        self.assertIn("Which calculation", self.chat("How did you get that number?"))
        self.assertIn("ask for a result first", self.chat("Remember that result"))
        self.assertIn("do not yet establish", self.chat(question))
        self.assertEqual(self.notes(), [])

    def test_priced_action_plan_rechecks_rules_and_every_cheaper_reading(self):
        self.assertIn("26 joules.", self.chat("Use meter to estimate joules", PRICED_LIFT))
        probes = self.profile / "probes_cargo-lift.txt"
        files = [self.profile / name for name in ("demonstrations.txt", "cognition.txt")]
        before = [path.read_bytes() for path in files]
        recorded = probes.read_bytes()
        self.assertIn("8 + 18 = 26 joules.", self.chat("Why?"))
        self.assertEqual(probes.read_bytes(), recorded)
        self.assertEqual([path.read_bytes() for path in files], before)
        self.standalone("Forget estimate joules")
        self.assertIn("ask for a result first", self.chat("Remember that result"))
        self.assertIn("Which result", self.chat("Why?"))
        self.chat("Use meter to estimate joules")
        self.assertIn("26 joules.", self.chat("Imagine: " + PRICED_LIFT))
        shortened = recorded.replace(b"\n0 prime\n", b"\n")
        self.assertNotEqual(recorded, shortened)
        probes.write_bytes(shortened)
        self.assertIn("Which result", self.chat("Why?"))
        self.assertIn("ask for a result first", self.chat("Remember that result"))
        self.assertEqual(probes.read_bytes(), shortened)
        self.assertEqual(self.notes(), [])

    def test_sequence_meter_plan_does_not_relearn_on_followup(self):
        self.assertIn("17 joules.", self.chat(LIFT))
        record = self.profile / "cost_cargo-lift.state"
        before = record.read_bytes()
        self.assertIn("4 + 13 = 17 joules.", self.chat("Why?"))
        self.assertEqual(record.read_bytes(), before)
        record.unlink()
        self.assertIn("ask for a result first", self.chat("Remember that result"))
        self.assertFalse(record.exists())
        self.assertEqual(self.notes(), [])

    def test_measurement_replay_never_samples_a_replacement_table(self):
        result = self.chat("How many impressions in 7 cycles?")
        self.assertIn("Measured ", result)
        self.assertIn("Estimated 63 impressions", result)
        cache = self.profile / "measurement_press.measure.txt"
        before = cache.read_bytes()
        self.assertIn("press.measure", self.chat("Why?"))
        self.chat("Remember that result")
        self.assertEqual(self.notes(), ["Estimated 63 impressions from the assumptions."])
        table = self.root / "examples/native/measurements/press.measure"
        table.write_bytes(table.read_bytes().replace(b"1 3", b"1 9", 1))
        self.assertIn("Which calculation", self.chat("How did you get that number?"))
        self.assertEqual(cache.read_bytes(), before)

    def test_inventory_rechecks_the_assignment_and_retains_prediction_history(self):
        result = self.chat("Use pack to estimate parcels", "I have 11 crates", "I have 7 extras",
                           "Using my inventory, how many parcels?")
        self.assertIn("Estimated 126 parcels from inventory.", result)
        history = json.loads(self.chat("Prediction history"))
        self.assertEqual([row["question"] for row in history], ["pack 11 crates with 7 extras"])
        files = [self.profile / name for name in ("demonstrations.txt", "cognition.txt")]
        before = [path.read_bytes() for path in files]
        self.assertIn("You reported 7 extras on hand.", self.chat("Why?"))
        self.assertEqual([path.read_bytes() for path in files], before)
        self.assertIn("Removed the estimate", self.standalone("Forget estimate parcels"))
        self.assertIn("ask for a result first", self.chat("Remember that result"))
        self.assertEqual(json.loads(self.chat("Prediction history")), history)
        self.assertEqual(self.notes(), [])

    def test_indirect_estimate_rechecks_sources_when_number_and_reason_match(self):
        question = "How many labels from 11 crates and 7 extras?"
        answer = "Estimated 252 labels from the assumptions."
        result = self.chat("Use pack to estimate parcels", "Assume 2 labels per 1 parcels",
                           question)
        self.assertIn("Measured pair/packing at 10 6: 96.", result)
        self.assertIn(answer, result)
        reason = self.chat("Why?")
        self.assertIn("gives 126 parcels", reason)
        # A matching report changes the provenance of an existing point.
        self.standalone("Example: pack 10 crates with 6 extras => 96")
        self.assertIn("Which result", self.chat("Why?"))
        self.assertEqual(self.chat(question), answer)
        self.assertEqual(self.chat("Why?"), reason)

    def test_indirect_inventory_and_minimum_replay_without_new_predictions(self):
        self.chat("Assume 2 labels per 1 parcels", "We have 11 crates", "We have 7 extras")
        for request, expected in (("how many labels?", "Estimated 252 labels"),
                                  ("find the fewest crates from 1 to 20 for at least 240 labels",
                                   "11 crates, yielding 252 labels"),
                                  ("find the fewest crates from 1 to 20 for at least 280 labels",
                                   "No modeled setting up to 11 crates")):
            with self.subTest(request=request):
                self.chat("Use pack to estimate parcels")
                self.assertIn(expected, self.chat("Using our inventory, " + request))
                self.assertNotIn("Which result", self.chat("Why?"))
                self.assertEqual(json.loads(self.chat("Prediction history")), [])
                self.standalone("Forget estimate parcels")
                self.assertIn("Which result", self.chat("Why?"))
                self.assertIn("ask for a result first", self.chat("Remember that result"))
                self.assertEqual(self.notes(), [])

    def test_grid_and_rota_followups_use_the_latest_result(self):
        result = self.chat("Learn grid search from panels",
                           "Research methods from rota/workshop | grid/boards",
                           "Study grid boards", "Study rota dispatch", "Calculate 999+1",
                           "Predict grid boards | slim ecru")
        self.assertIn("1000\nEstimated 44 cm2.", result)
        self.assertIn("= 44 cm2.", self.chat("Why?"))
        self.chat("Remember that result")
        self.assertEqual(self.notes(), ["Estimated 44 cm2."])

        self.assertEqual(self.chat("Imagine: Predict grid boards | slim cream"), "Measured 32 cm2.")
        self.assertIn("slim cream", self.chat("How did you get that number?"))
        self.chat("Remember that result")
        self.assertEqual(self.chat("Schedule " + JOBS), SCHEDULE)
        self.assertIn("= 58 minutes.", self.chat("Why?"))
        self.chat("Remember that result")
        self.assertEqual(self.notes(), ["Estimated 44 cm2.", "Measured 32 cm2.", SCHEDULE])

    def test_solve_on_a_fresh_profile_keeps_the_schedule_and_proof(self):
        self.assertEqual(self.chat("Solve " + JOBS), SCHEDULE)
        self.assertIn("= 58 minutes.", self.chat("Why?"))
        self.chat("Remember that result")
        self.assertEqual(self.notes(), [SCHEDULE])

    def test_agreeing_rules_and_list_answers_have_separate_results(self):
        result = self.chat(LUMS[0], "What is the sum of lums for 5 and 4?", "Why?",
                           "Remember that result", "Apply reverse to list 4,9,1.",
                           "Remember that result", "The correct answer is 12.")
        self.assertIn("agree on the sum for 5,4 and give 18.", result)
        self.assertIn("Which result?", result)
        self.assertEqual(self.notes(), ["18", "[1, 9, 4]"])

    def test_correction_target_and_result_roll_back_together(self):
        result = self.chat("Learn grid search from studio", "Learn grid search from lofts",
                           "Study grid rentals", *LUMS, "Checkpoint Pi")
        self.assertIn("Pi checkpoint saved.", result)
        lessons = self.profile / "chat_lessons.txt"
        before = lessons.read_bytes()
        self.assertEqual(self.chat("Predict grid rentals | maple friday"), "Estimated 67 credits.")
        self.assertIn("= 67 credits.", self.chat("Why?"))
        self.assertIn("Which result?", self.chat("No, it should be 68."))
        self.assertEqual(lessons.read_bytes(), before)
        self.chat("Remember that result")
        self.assertEqual(self.notes(), ["Estimated 67 credits."])

        self.assertIn("restored", self.chat("Rollback Pi"))
        self.assertIn("product is 24", self.chat("Why?"))
        self.chat("Remember that result")
        self.assertEqual(len(self.notes()), 1)
        self.assertTrue(self.notes()[0].startswith("24."))
        self.assertIn("whole-number", self.chat("No, it should be twelve."))
        self.assertIn("after reduction", self.chat("No, it should be 12."))
        self.assertTrue(self.chat("What is the product of lums for 4 and 5?").startswith("40."))
        self.assertIn("gives 40.", self.chat("Why?"))

    def test_refusals_leave_no_result_or_correction_target(self):
        self.chat("Curiosity off", *LUMS)
        lessons = self.profile / "chat_lessons.txt"
        before = lessons.read_bytes()
        for request in ("Predict grid boards | slim ecru", "Schedule " + JOBS):
            result = self.chat(LUMS[-1], request, "Why?", "How did you get that number?",
                               "Remember that result", "It should be 12.")
            self.assertIn("I cannot", result)
            self.assertIn("Which result do you mean?", result)
            self.assertIn("Which calculation do you mean?", result)
            self.assertIn("ask for a result first", result)
            self.assertIn("Which result?", result)
            self.assertEqual(self.notes(), [])
            self.assertEqual(lessons.read_bytes(), before)


if __name__ == "__main__":
    unittest.main()
