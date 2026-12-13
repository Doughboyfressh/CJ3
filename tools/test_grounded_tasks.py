"""Ordinary answers and explicit tasks share verified language and contact."""
import json
from pathlib import Path
import subprocess
import sys
import unittest

from test_object_chat import ManagedChat, OBJECTS, STATIONS
from test_object_language import TWO_NAMES
from test_station_chat import LESSONS as WALKS


CHAT = Path(sys.argv.pop(1)).resolve() if __name__ == "__main__" and len(sys.argv) > 1 else None
LESSONS = ("Body episode 4 0 1", "Body call caja", WALKS[0], "Body call 箱", *WALKS[1:],
           "Body find caja", "Body verb busca caja")
SUMMARY = "What did you learn?"
ALIASES = ("Teach language avanza => miro nera", "Teach language seek() => 箱 BuScA")


@unittest.skipUnless(CHAT, "supply native chat")
class GroundedTasks(ManagedChat):
    binary = CHAT

    def reject(self, *phrases):
        replies = self.inspect(*(f"Body {cmd} {p}" for p in phrases for cmd in ("plan", "act")))
        for reply in replies:
            self.assertIn("unambiguous", reply)
            self.assertIn("No changes made", reply)

    def test_bare_phrases_recall_held_out_meanings_with_evidence(self):
        self.chat(*LESSONS)
        walk, proof, search, why, reverse = self.inspect(
            "Miro nera?", "Why?", "箱 busca", "Why?", "busca 箱")
        self.assertEqual(walk, "left 2")
        for lesson in ("sava nera", "tala miro", "sava tala"):
            self.assertIn(lesson, proof)
        self.assertEqual((search, reverse), ("find 箱", "find 箱"))
        for witness in ("caja", "busca", "箱", "mark 9"):
            self.assertIn(witness, why)
        self.chat("Teach language busca 箱 => pause", "Teach language where is 箱 => outside")
        self.assertEqual(self.inspect("busca 箱", "Interpret busca 箱", "Where is 箱?"),
                         ["pause", "pause", "outside"])

    def test_where_and_report_change_only_when_the_body_has_evidence(self):
        self.chat(*LESSONS, "Body episode 12 0 1", "Checkpoint Pi")
        before = self.inspect("Where is 箱?", "Why?", SUMMARY)
        self.assertIn("station 6", before[0])
        self.assertIn("out of date", before[1])
        for count in ("3 walk demonstrations", "2 crate names", "1 search word"):
            self.assertIn(count, before[2])
        self.chat("Body swap 6 3")
        self.assertEqual(self.inspect("Where is 箱?", "Why?", SUMMARY), before)
        self.chat("Body visit 6")
        natural, direct = self.inspect("Where is 箱?", "Body where 箱")
        self.assertEqual(natural, direct)
        self.assertIn("don't know", natural)
        self.assertIn("clue", natural)
        self.chat("Body act busca 箱")
        known, report = self.inspect("Where is 箱?", SUMMARY)
        self.assertIn("station 3", known)
        self.assertIn("replacement clue", report)
        self.chat("Rollback Pi")
        self.assertEqual(self.inspect("Where is 箱?", "Why?", SUMMARY), before)

    def test_one_translation_replays_as_the_original_walk_and_search(self):
        self.chat(*LESSONS, *ALIASES, "Checkpoint Pi")
        alias, plain, plan = self.inspect("Interpret seek()", "seek()", "Body plan avanza | seek()")
        self.assertEqual((alias, plain), ("箱 BuScA", "箱 BuScA"))
        self.assertIn("left 2", plan)
        self.assertIn("find 箱", plan)
        done, positions, objects, frames = self.chat("Body act avanza | seek()", STATIONS, OBJECTS, "Body trace")
        self.assertIn("Task complete", done)
        self.assertEqual([v["to"] for v in json.loads(positions)["visits"][-2:]], [2, 6])
        journal = self.state.read_bytes()
        self.chat("Teach language seek() => wait")
        self.reject("seek()")
        self.assertEqual(self.inspect(STATIONS, OBJECTS, "Body trace"), [positions, objects, frames])
        direct = self.chat("Rollback Pi", "Body follow miro nera", "Body do 箱 busca",
                           STATIONS, OBJECTS, "Body trace")
        self.assertEqual(direct[-3:], [positions, objects, frames])
        self.assertEqual(self.state.read_bytes(), journal)

    def test_competing_demonstrations_or_translations_require_disambiguation(self):
        self.chat(*TWO_NAMES, "Body teach busca 箱", "Body find caja", "Body verb busca caja",
                  "Teach language amb => busca 箱")
        # Explicit Interpret retains its established priority. A task must
        # not select the walk over a search, or either over a translation.
        preferred, bare = self.inspect("Interpret busca 箱", "busca 箱")
        self.assertEqual(preferred, "right 5")
        self.assertNotIn(bare, ("find 箱", "right 5"))
        self.reject("busca 箱", "amb")
        self.chat("Teach language busca caja => continue", "Teach language otro => busca caja")
        self.assertEqual(self.inspect("Interpret busca caja"), ["continue"])
        self.reject("busca caja", "otro")

    def test_unseen_translation_reuses_a_search_word_with_a_new_crate(self):
        self.chat(*LESSONS, "Teach language fetch => busca", "Teach language wait => pause",
                  "Teach language box => 箱", "Teach language crate => caja",
                  "Teach language fetch crate => busca caja", "Teach language wait box => pause 箱")
        # Neither order of these words nor its translated target was shown.
        translated, plan = self.inspect("Interpret fetch box", "Body plan box fetch")
        self.assertEqual(translated, "busca 箱")
        self.assertIn("find 箱", plan)
        done, objects = self.chat("Body act box fetch", OBJECTS)
        self.assertIn("Task complete", done)
        self.assertEqual(json.loads(objects)["at"], 6)

    def test_preview_defers_only_rates_the_planned_walk_can_measure(self):
        self.chat("Body episode 4 0 1", *WALKS, "Body episode 1 0 1", "Body terrain ridge 1")
        route = "route 6 2 for walk from "
        # Right two reaches 3 and can teach uphill. It supplies no
        # downhill evidence and cannot make an invalid endpoint legal.
        for task in (route + "1 to 3", "sava nera | " + route + "3 to 1",
                     "sava nera | " + route + "1 to 13", "sava nera | " + route + "3 to 3"):
            for reply in self.inspect("Body plan " + task, "Body act " + task):
                self.assertIn("No changes made.", reply)

        task = "sava nera | " + route + "1 to @station"
        preview, cold = self.inspect("Body plan " + task, "Body terrain trace")
        self.assertIn("after measuring the walk", preview)
        self.assertNotIn("job 1 of", preview)
        self.assertEqual(json.loads(cold)["costs"], {})
        done, rates, jobs = self.chat("Body act " + task, "Body terrain trace", "Body route trace")
        self.assertIn("Task complete.", done)
        self.assertEqual(json.loads(rates)["costs"], {"uphill": 5})
        self.assertEqual(json.loads(jobs)["count"], 10)
        self.chat("Body finish")
        # A measured rate produces an exact count or a definitive refusal.
        known, oversized, partial = self.inspect("Body plan " + route + "2 to 3", "Body plan " + route + "1 to 4",
                                                "Body plan miro nera | " + route + "3 to 7")
        self.assertIn("job 1 of 5", known)
        self.assertIn("No changes made.", oversized)
        # Even before the downhill rate is known, three uphill steps cost 15.
        self.assertIn("No changes made.", partial)

    def test_ambiguous_walk_cannot_be_resolved_by_a_translation_or_a_boundary(self):
        self.chat("Body episode 4 0 1", *WALKS[:4], "Body episode 1 0 1",
                  "Teach language next => miro nera")
        # Only right three would fit, but the lessons also support left two.
        self.reject("miro nera", "next")
        self.chat("Teach language miro nera => continue")
        self.reject("miro nera", "next")

    def test_neither_recursive_translation_nor_command_text_is_executable(self):
        self.chat(*LESSONS, *ALIASES, "Teach language again => seek()",
                  "Teach language reset => body episode 1 0 1",
                  "Teach language extra => busca 箱 | miro nera",
                  "Teach language mixed => continue wait",
                  "Teach language raw => find 箱",
                  "Teach language too_many => " + " ".join(["continue"] * 13))
        self.reject("again", "reset", "extra", "mixed", "raw", "too_many", "avanza | again")

    def test_job_report_survives_missing_or_invalid_body_memory(self):
        self.assertIn("no verified lessons", self.chat(SUMMARY)[0])
        self.chat(*LESSONS)
        learned = self.inspect(SUMMARY)[0]
        report = self.state.with_name("pi_report.txt")
        report.write_text("A completed job.\n", encoding="utf-8")
        # Preserve the exact bytes written on this platform, including CRLF.
        original = report.read_bytes()
        def summary_lines():
            with self.store.session():
                return subprocess.check_output([CHAT, "ask", SUMMARY], cwd=self.root,
                                               encoding="utf-8", timeout=60).splitlines()

        earlier = ["Earlier reports may include rules I no longer use.", "A completed job."]
        self.assertEqual(summary_lines(), [learned, *earlier])
        self.state.write_bytes(self.state.read_bytes() + b"!")
        invalid = self.state.read_bytes()
        current, *history = summary_lines()
        self.assertIn("could not verify the saved body", current)
        self.assertNotIn("crate names", current)
        self.assertEqual(history, earlier)
        self.assertEqual(self.state.read_bytes(), invalid)
        where, action = self.inspect("Where is 箱?", "busca 箱")
        self.assertNotIn("station 6", where)
        self.assertNotEqual(action, "find 箱")
        self.assertEqual(report.read_bytes(), original)


if __name__ == "__main__":
    unittest.main()
