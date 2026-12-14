"""Ordinary chat and the native self-check share verified profile evidence."""
import json
from pathlib import Path
import shutil
import subprocess
import sys
import unittest

import sequence_lessons as seq
from test_object_chat import ManagedChat
from test_station_chat import LESSONS as WALKS
from test_trust_chat import MISSES, ROTATE, SETUP


CHAT = SELF = None
if __name__ == "__main__" and len(sys.argv) >= 3:
    CHAT, SELF = (Path(sys.argv.pop(1)).resolve() for _ in range(2))

WHO = "Who are you?"
WHERE = "Where are you?"
HOW = "How are you feeling?"
LEARNING = "What are you learning right now?"
MEMORY = "What do you remember?"
NAME = "What do you remember about Nova?"
WALK = "How much energy would it take to walk from station 5 to station 11?"
RECENT = "What did you learn recently?"
TODAY = "What did you learn today?"


@unittest.skipUnless(CHAT and SELF, "supply native chat and self")
class Situated(ManagedChat):
    binary = CHAT

    def shared(self, *questions):
        saved = self.state.read_bytes() if self.state.exists() else None
        replies = self.chat(*questions)
        with self.store.session():
            output = subprocess.check_output(
                [SELF, "talk"], input="\n".join((*questions, "bye")) + "\n",
                cwd=self.root, encoding="utf-8", timeout=120)
        self.assertEqual(output.splitlines()[1:-1], ["Pi: " + r for r in replies])
        self.assertEqual(self.state.read_bytes() if self.state.exists() else None, saved)
        return replies

    def evidence(self):
        files, dirs = self.store.inventory()
        # Self logs diagnostic runs. Chat persists its conversation.
        return dirs, {name: p.read_bytes() for name, p in files.items()
                      if name not in ("pi_chat.state", "self.mem")}

    def test_self_counts_research_in_the_active_profile(self):
        def report():
            return subprocess.check_output([SELF, "ask", "What is in your memory?"],
                                           cwd=self.root, encoding="utf-8", timeout=120)

        rows = [f"question {i} ||| answer ||| source ||| evidence" for i in range(3)]
        (self.root / "out" / "research.kb").write_text("\n".join(rows))
        with self.store.session():
            self.assertNotIn("entries in my research memory", report())
            self.state.with_name("research.kb").write_text("\n".join(rows[:2]))
            self.assertIn("2 entries in my research memory", report())

        # Standalone Self still uses the original notebook.
        self.state.with_name("active").unlink()
        self.assertIn("3 entries in my research memory", report())

    def test_learning_history_uses_profile_even_with_benchmark_installed(self):
        sample = Path("examples/native/golden/mind.out")
        (self.root / sample.parent).mkdir(parents=True)
        shutil.copyfile(Path(__file__).resolve().parents[1] / sample, self.root / sample)
        self.state.with_name("pi_report.txt").write_text("Old job said I learned 999 tasks.\n")
        questions = (RECENT, TODAY, "What have you learned lately?", "When did you learn to walk?")
        for reply in self.shared(*questions):
            self.assertIn("no verified lessons", reply)
            self.assertNotIn("999", reply)
            self.assertNotIn("101/101", reply)
        points = [(2, 3), (3, 4), (4, 2), (5, 3), (6, 4), (7, 2)]
        lessons = [f"Example: pack {a} crates with {b} extras => {(a+b)*b}" for a, b in points]
        self.assertEqual(self.chat(*lessons, "pack 11 crates with 7 extras")[-1], "126")
        self.chat("Body episode 4 0 1", "Body visit 6", "Checkpoint Pi")
        initial = self.shared(*questions)
        for reply in initial:
            self.assertIn("pack @a crates with @b extras", reply)
            self.assertIn("4 walking energy units from station 4 to 6", reply)
            self.assertNotIn("999", reply)
            self.assertNotIn("101/101", reply)
        self.assertIn("no calendar dates", initial[1])
        with self.store.session():
            reply = subprocess.check_output([SELF, "ask", TODAY], cwd=self.root,
                                            encoding="utf-8", timeout=120)
        self.assertEqual(reply.strip(), initial[1])
        self.chat("Example: pack 2 crates with 3 extras => 777", "Body visit 8")
        changed = self.shared(RECENT)[0]
        self.assertNotIn("pack", changed)
        self.assertIn("from station 6 to 8", changed)
        self.chat("Rollback Pi")
        self.assertEqual(self.shared(*questions), initial)

    def test_practice_history_reverifies_programs_and_word_references(self):
        vocab = self.state.with_name("pi_vocab.txt")
        journal = self.state.with_name("pi_episodes.txt")
        vocab.write_text("L I sum p0\n")
        journal.write_text('["sum",["w",0,[["v","x"]]],"lists",1,1,0,0]\n'
                           '["length",["q",99],"lists",1,1,0,0]\n'
                           '["reverse",["w",1,[]],"lists",1,1,0,0]\n'
                           '["truncated",["q",0]')
        before = journal.read_bytes()
        reply = self.shared(RECENT)[0]
        self.assertIn("sum", reply)
        self.assertNotIn("length", reply)
        self.assertNotIn("reverse", reply)
        self.assertEqual(journal.read_bytes(), before)
        for stale in ("L I len p0\n", "L I sum\n"):
            vocab.write_text(stale)
            self.assertIn("no verified lessons", self.shared(TODAY)[0])
        self.state.write_bytes(b"incomplete")
        self.assertIn("could not verify the saved body", self.shared(RECENT)[0])

    def test_disputed_walk_cannot_authorize_a_budgeted_visit(self):
        forecast = "How much energy to walk from station 1 to station 3?"
        visit = "Body visit 3 within 12"
        # Weight and score agree on every taught walk. At (1, 3) their
        # predictions of 12 and 13 fall on opposite sides of the budget.
        first = self.chat(*seq.examples(seq.WEIGH, seq.SOURCES, seq.weight),
                          seq.WEIGH.format(a=5, b=4),
                          *seq.examples("walk from {a} to {b}", [(i, i+1) for i in range(1, 6)],
                                        lambda a, b: seq.weight(a, b) - 7),
                          "walk from 1 to 3", "Body episode 1 0 1", forecast)
        self.assertEqual(first[-3], "12")
        self.assertIn("12 walking energy units", first[-1])
        self.chat(*seq.examples("score {a} beams with {b} struts", seq.SOURCES,
                                lambda a, b: seq.weight(a, b) - a + b - 1),
                  "score 5 beams with 4 struts")

        before = self.evidence()
        spoken, = self.shared(forecast)
        refused, location = self.chat(visit, "Where are you?")
        self.assertIn("need a verified", spoken)
        self.assertIn("Task stopped.", refused)
        self.assertIn("station 1.", location)
        self.assertEqual(self.evidence(), before)

        # A different walk distinguishes the sources without revealing
        # the answer for the requested trip. Only an actual visit moves Pi.
        self.inspect("Example: walk from 1 to 4 => 15")
        spoken, = self.shared(forecast)
        moved, location = self.chat(visit, "Where are you?")
        self.assertEqual(spoken, first[-1])
        self.assertIn("Predicted 12 walking energy units. Spent 4 of 12.", moved)
        self.assertIn("station 3.", location)

    def test_walk_rechecks_an_updated_source_without_a_warmup_question(self):
        self.chat("Body episode 4 0 1", *WALKS, "Body episode 1 0 1")
        for commands in seq.competing_rate_lessons():
            self.chat(*commands)
        pair = "walk from 1 to 3"
        speech = "How much energy to walk from station 1 to station 3?"
        path = "to 3 within 12 using sava nera"
        route = "route 6 2 for " + pair
        visit = "Body visit 3 within 12"
        initial = self.chat(*seq.examples("walk from {a} to {b}", [(i, i+1) for i in range(1, 6)],
                                         lambda a, b: seq.weight(a, b) - 7), pair)
        self.assertEqual(initial[-1], "12")
        cache = self.state.with_name("cognition.txt")
        saved = json.loads(cache.read_bytes().strip().splitlines()[-1][:-4])
        self.assertIsNotNone(saved["solver"]["rates"])
        self.assertTrue(saved["library"][seq.WEIGH.format(a="@a", b="@b")]["rate_check"])
        history = self.shared("Prediction history")[0]
        original = json.loads(history)[0]
        self.assertEqual(original["question"], pair)

        # This matching observation changes the evidence hash for the
        # source of the walk. A preview must not persist a new stamp.
        self.chat("Example: weigh 3 beams with 0 struts => 34", "Checkpoint Pi")
        before = self.evidence()
        self.assertIn("12 walking energy units", self.shared(speech)[0])
        trace = "Trace prediction: " + pair
        current, check, unchanged = self.shared(trace, "Recheck prediction", "Prediction history")
        self.assertEqual(unchanged, history)
        check = json.loads(check)
        self.assertEqual(check["status"], "refreshed")
        self.assertEqual(check["original"], original)
        self.assertEqual(check["current"], json.loads(current))
        self.assertEqual(check["current"]["answer"], 12)
        preview = ("Imagine: " + pair, "Body plan " + path, "Body plan " + route)
        imagined, walk, delivery = self.inspect(*preview)
        self.assertIn("prediction: 12.", imagined)
        self.assertIn("Predicted 12 walking energy units", walk)
        self.assertIn("job 1 of 12", delivery)
        self.assertEqual(self.evidence(), before)

        for command, expected in [(visit, "Spent 4 of 12"), ("Body act " + path, "Spent 4 of 12"),
                                  ("Body act " + route, "1 of 12 deliveries")]:
            with self.subTest(command=command):
                self.assertIn(expected, self.chat(command)[0])
                self.chat("Rollback Pi")
                self.assertEqual(self.evidence(), before)

        self.chat("Example: weigh 3 beams with 0 struts => 999")
        before = self.evidence()
        refused, blocked, rechecked = self.shared(speech, trace, "Recheck prediction")
        self.assertIn("need a verified", refused)
        self.assertIn("cannot verify", blocked)
        self.assertEqual(json.loads(rechecked)["status"], "withdrawn")
        results = self.inspect(*preview, visit, "Body act " + path, "Body act " + route)
        self.assertNotIn("Simulated prediction", results[0])
        for reply in results[1:]:
            self.assertIn("No changes made.", reply)
        self.assertEqual(self.evidence(), before)

    def test_saved_language_applies_to_recall_without_changing_the_scene(self):
        self.chat("Body episode 4 0 1", "Body call Nova", "Body study 6")
        where = "Where is Nova?"
        energy = "How much energy to walk from 9 to 2?"
        spaced = "How\tmuch energy to walk from 9 to 2?"
        scene = self.state.read_bytes()
        def ask(question):
            with self.store.session():
                return subprocess.check_output([SELF, "ask", question], cwd=self.root,
                                               encoding="utf-8", timeout=60).strip()
        self.assertEqual(ask(spaced), self.chat(energy)[0])
        self.assertIn("14 walking energy units", ask(spaced))
        self.chat("Teach language where is nova => outside",
                  "Teach language how much energy to walk from 9 to 2 => a long way",
                  "Teach language softwell clock => outside")
        self.assertEqual(self.chat(where, energy), ["outside", "a long way"])
        self.assertEqual([ask(where), ask(energy), ask(spaced)], ["outside", "a long way", "a long way"])
        self.assertEqual(ask("Softwell clock"), self.chat("Softwell clock")[0])
        self.assertIn("simulation is at tick", ask("Softwell clock"))
        self.chat("Teach language where is nova => on the hill")
        self.assertEqual(ask(where), "on the hill")
        self.assertEqual(self.state.read_bytes(), scene)
        self.assertFalse(self.state.with_name("self.mem").exists())

    def test_flat_estimate_rechecks_current_evidence_without_learning(self):
        forward = "How much energy would it take to walk from station 2 to station 9?"
        backward = "How much energy does walking from station 9 to station 2 cost?"
        observations = self.state.with_name("demonstrations.txt")
        programs = self.state.with_name("cognition.txt")
        self.chat("Body episode 4 0 1")
        self.assertIn("need a verified", self.shared(forward)[0])
        self.chat("Body study 6", "Checkpoint Pi")
        self.assertNotIn(b"walk from 2 to 9|", observations.read_bytes())
        evidence = observations.read_bytes(), programs.read_bytes()
        predictions = self.shared(forward, backward)
        for reply in predictions:
            self.assertIn("14 walking energy units", reply)
        self.assertEqual((observations.read_bytes(), programs.read_bytes()), evidence)
        self.chat("Example: walk from 3 to 4 => 99")
        for reply in self.shared(forward, backward):
            self.assertIn("need a verified", reply)
        self.chat("Rollback Pi")
        self.assertEqual(self.shared(forward, backward), predictions)
        self.chat("Body episode 4 0 1", "Body terrain ridge 1")
        self.assertIn("need a measured", self.shared(forward)[0])
        self.state.write_bytes(b"incomplete")
        self.assertIn("could not verify", self.shared(forward)[0])

    def test_disagreeing_saved_programs_cannot_guide_action_or_claim_credit(self):
        self.chat("Body episode 4 0 1", "Body study 6")
        path = self.state.with_name("cognition.txt")
        saved = path.read_bytes()
        pattern = "walk from @a to @b"
        original = self.shared(RECENT, WALK)
        self.assertIn(pattern, original[0])
        self.assertIn("12 walking energy units", original[1])
        self.chat("Checkpoint Pi")

        # Each replacement still fits every example. Only one side now
        # claims the trip to station 11 costs eight instead of twelve.
        for side in ("tree", "mind"):
            state = json.loads(saved.strip().splitlines()[-1][:-4])
            rule = state["library"][pattern]
            self.assertTrue(all(11 not in pair for pair, _ in rule["examples"]))
            if side == "tree":
                rule[side] = ["if", ["=", ["v", 1], ["k", 11]], ["k", 8], rule[side]]
            else:
                last = ["op", "last", [["v", "x"]]]
                test = ["op", "==", [last, ["q", 11]]]
                rule[side] = ["op", "ite", [test, ["q", 8], rule[side]]]
            damaged = saved + json.dumps(state, separators=(",", ":")).encode() + b"|end\n"
            path.write_bytes(damaged)
            history, answer = self.shared(RECENT, WALK)
            self.assertNotIn(pattern, history)
            self.assertIn("need a verified", answer)
            query = "walk from 5 to 11"
            for refusal in self.inspect("Imagine: " + query, "Body plan route 6 2 for " + query,
                                        "Body act route 6 2 for " + query, "Body visit 11 within 99"):
                self.assertIn("verified", refusal)
            self.assertEqual(path.read_bytes(), damaged)
            self.chat("Rollback Pi")
            self.assertEqual(path.read_bytes(), saved)
            self.assertEqual(self.shared(RECENT, WALK), original)

    def test_route_explains_original_decision_and_later_contact(self):
        question = "Why did you choose that route?"
        self.chat(*SETUP, *MISSES, "Checkpoint Pi", "Body terrain ridge 0",
                  *ROTATE, "Can you find Luna?")
        reply = self.shared(question)[0]
        for detail in ("0 out of 1", "I started nearby", "4089", "4065", "disproved"):
            self.assertIn(detail, reply)
        self.chat("Rollback Pi")
        self.assertIn("no search route", self.shared(question)[0])

    def test_hidden_swap_rewrites_memory_only_on_contact(self):
        self.chat("Body episode 4 0 1", "Body terrain ridge 1", "Body call nova")
        before, need = self.shared(LEARNING, WALK)
        self.assertIn("No steps measured", before)
        self.assertIn("need a measured", need)
        self.chat("Body study 4", "Checkpoint Pi")
        questions = (WHO, WHERE, HOW, LEARNING, MEMORY, NAME, "Do you remember nova", WALK)
        initial = self.shared(*questions)
        self.assertIn("station 7", initial[0])
        self.assertIn(initial[1], initial[0])
        self.assertIn("fatigue", initial[2])
        self.assertIn("predicted 13 and measured 13", initial[3])
        self.assertIn(initial[5], initial[4])
        self.assertEqual(initial[5], initial[6])
        self.assertIn("station 4", initial[5])
        self.assertIn("20 walking energy units", initial[7])
        self.chat("Body visit 12", "Body swap 4 3")
        self.assertEqual(self.shared(NAME, "Where did you last touch Nova?"), [initial[5]] * 2)
        self.assertIn("found nova at station 3", self.chat("Can you find Nova?")[0])
        after = self.shared(*questions)
        self.assertIn("station 3", after[1])
        self.assertIn("station 3", after[5])
        self.assertIn(after[5], after[4])
        self.assertEqual(after[3], initial[3])
        self.assertEqual(after[7], initial[7])
        with self.store.session():
            reply = subprocess.check_output([SELF, "ask", NAME], cwd=self.root,
                                            encoding="utf-8", timeout=120)
        self.assertEqual(reply.strip(), after[5])
        self.chat("Rollback Pi")
        self.assertEqual(self.shared(*questions), initial)

    def test_lost_location_preserves_the_last_touch_without_revealing_a_swap(self):
        questions = ("Where did you last touch Nova?", "Where did you last see Nova?", NAME)
        self.chat("Body episode 2 0 1", "Body call nova", "Body visit 12", "Checkpoint Pi")
        for restart_episode in (False, True):
            if restart_episode:
                self.chat("Body episode 12 0 1")
            before = self.shared(*questions)
            self.chat("Body swap 2 4")
            self.assertEqual(self.shared(*questions), before)
            # The replacement has never been touched. Its station is no
            # clue to Nova's location, even though the simulator knows it.
            self.chat("Body visit 2")
            lost = self.shared(*questions)
            for answer in lost:
                self.assertIn("last touched nova (mark 3) at station 2", answer)
                self.assertIn("don't know", answer)
                self.assertNotIn("station 4", answer)
            self.assertEqual(self.shared(*questions), lost)
            view = json.loads(self.inspect("Body objects trace")[0])
            self.assertNotIn(view["names"]["nova"], view["seen"])
            self.assertEqual(view["hints"][2], 0)
            self.chat("Body visit 4")
            for answer in self.shared(*questions):
                self.assertIn("station 4", answer)
                self.assertNotIn("don't know", answer)
            self.chat("Rollback Pi")
            self.assertEqual(self.shared(*questions), before)

    def test_empty_default_and_invalid_body_are_distinct(self):
        for reply in self.shared(WHO, WHERE, HOW, LEARNING):
            self.assertIn("no active simulated body", reply)
        self.chat("Body episode 1 0 1", "Body visit 4")
        self.assertIn("6 walking energy units", self.shared(LEARNING)[0])
        self.state.write_bytes(b"incomplete")
        for reply in self.shared(WHO, WHERE, HOW, LEARNING, MEMORY):
            self.assertIn("could not verify", reply)


if __name__ == "__main__":
    unittest.main()
