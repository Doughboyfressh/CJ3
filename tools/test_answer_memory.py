"""Exercise answer follow-ups through the native chat and managed launcher."""
import os
from pathlib import Path
import shutil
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
