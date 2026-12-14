"""Ordinary chat and the native self-check share verified profile evidence."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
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


@unittest.skipUnless(CHAT, "supply native chat")
class Research(ManagedChat):
    binary = CHAT

    @classmethod
    def setUpClass(cls):
        root = Path(__file__).resolve().parents[1]
        folder = tempfile.TemporaryDirectory()
        cls.addClassCleanup(folder.cleanup)
        cls.research = Path(folder.name) / ("research" + CHAT.suffix)
        compiler = root / "out" / ("t_g2" + CHAT.suffix)
        if not compiler.exists():
            compiler = root / "seed" / ("pic" + CHAT.suffix)
        subprocess.check_output([compiler, "examples/native/research.pi", cls.research],
                                cwd=root, timeout=120)

    def invoke(self, question, cli=False):
        command = [self.research, "--question"] if cli else [CHAT, "ask"]
        with self.store.session():
            return subprocess.check_output([*command, question], cwd=self.root,
                                           encoding="utf-8", timeout=60).strip()

    def cached_search(self):
        # The native fast search's url_key for the terms "juniper founded".
        # Exercise real evidence extraction and persistence without a request.
        page = {"pageid": 1, "index": 1, "title": "Juniper",
                "extract": "Juniper was founded in 1987 as a small observatory dedicated to studying the night sky."}
        (self.root / "out/wc_644921557.html").write_text(
            json.dumps({"query": {"pages": {"1": page}}}, separators=(",", ":")))
        return [self.research, "--question", "When was Juniper founded?", "fast"]

    def test_native_research_appends_only_after_reading_the_notebook(self):
        command = self.cached_search()
        book = self.state.with_name("research.kb")
        original = b"Original? ||| Cedar ||| log ||| Old entry"
        book.write_bytes(original)
        lock = book.with_name("pi_research.lock")
        lock.mkdir()
        failure = subprocess.check_output(command, cwd=self.root, text=True, timeout=30)
        self.assertIn("could not verify", failure)
        self.assertEqual(book.read_bytes(), original)
        lock.rmdir()
        fresh = subprocess.check_output(command, cwd=self.root, text=True, timeout=30)
        self.assertIn("A: 1987", fresh)
        saved = book.read_bytes()
        self.assertTrue(saved.startswith(original + b"\nWhen was Juniper founded? ||| 1987 ||| "))
        self.assertIn("from memory", self.invoke(command[2], cli=True))
        self.assertEqual(book.read_bytes(), saved)
        book.unlink()
        book.mkdir()
        (book / "prior").write_bytes(original)
        failed = subprocess.run(command, cwd=self.root, text=True, capture_output=True, timeout=30)
        self.assertNotEqual(failed.returncode, 0)
        self.assertIn("Could not read", failed.stdout + failed.stderr)
        self.assertEqual((book / "prior").read_bytes(), original)

    @unittest.skipUnless(sys.platform == "linux" and os.geteuid() != 0, "requires Unix file permissions")
    def test_write_only_notebook_cannot_be_replaced_on_a_failed_read(self):
        book = self.state.with_name("research.kb")
        original = b"Original? ||| Cedar ||| log ||| Old entry"
        book.write_bytes(original)
        book.chmod(0o200)
        try:
            failed = subprocess.run(self.cached_search(), cwd=self.root, text=True,
                                    capture_output=True, timeout=30)
        finally:
            book.chmod(0o600)
        self.assertNotEqual(failed.returncode, 0)
        self.assertIn("Could not read", failed.stdout + failed.stderr)
        self.assertEqual(book.read_bytes(), original)

    @unittest.skipUnless(sys.platform == "linux", "requires Linux file size limits")
    def test_native_research_reports_a_failed_append_without_replacing_prior_rows(self):
        import resource
        import signal

        book = self.state.with_name("research.kb")
        original = b"Original? ||| Cedar ||| log ||| Old entry\r\n"
        book.write_bytes(original)

        def block_growth():
            signal.signal(signal.SIGXFSZ, signal.SIG_IGN)
            resource.setrlimit(resource.RLIMIT_FSIZE, (len(original), len(original)))

        failure = subprocess.check_output(self.cached_search(), cwd=self.root, text=True,
                                          preexec_fn=block_growth, timeout=30)
        self.assertIn("could not verify", failure)
        self.assertNotIn("A: 1987", failure)
        self.assertEqual(book.read_bytes(), original)

    def test_sourced_recall_rechecks_conflicts_after_restart(self):
        book = self.state.with_name("research.kb")
        valid = "Demo? ||| Juniper ||| local ||| Telescope log"
        alternate = "Demo? ||| Juniper ||| second ||| Second citation"
        disagreement = " DEMO. ||| Cedar ||| catalog ||| Survey"
        rows = [valid, alternate, valid, "Demo? ||| Cedar |||   ||| Survey",
                "Demo? ||| Cedar ||| book |||   ", "Demo? |||  ||| book ||| Survey",
                "Demo? ||| Cedar ||| book ||| Survey ||| extra"]
        for order in (rows, rows[::-1]):
            book.write_bytes("\r\n".join(order).encode())
            self.assertEqual(self.invoke("Demo?"), "Juniper\nevidence: Telescope log\nsource: local")
            self.assertEqual(self.invoke("Research Demo?"), self.invoke("Demo?", cli=True))
            self.assertIn("source: local", self.invoke("Run program research | --question | Demo?"))
            book.write_text("\n".join([*order[:1], disagreement, *order[1:]]))
            before = book.read_bytes()
            self.assertIn("ask for a result first", self.invoke("Remember that result"))
            for command in ("Demo?", "Research Demo?", "Run program research | Demo?",
                            "Run program research | Demo"):
                self.assertEqual(self.invoke(command), "Sources disagree: " + command.split()[-1])
            self.assertEqual(self.invoke("Demo?", cli=True), "Sources disagree: Demo?")
            self.assertIn("ask for a result first", self.invoke("Remember that result"))
            self.assertEqual(book.read_bytes(), before)
            self.assertFalse(self.state.with_name("brain_memory.txt").exists())

    def test_planner_uses_the_same_binary_evidence_in_either_order(self):
        book = self.state.with_name("research.kb")
        q = "For lamp A, starting from reset, what is the outcome before any events?"
        zero = q + " ||| 0 ||| log ||| Measured dark"
        one = q + " ||| 1 ||| manual ||| Expected light"
        for first, second in ((zero, one), (one, zero)):
            book.write_text("\n".join([first, second, first]))
            self.assertEqual(self.invoke(q), "Sources disagree: " + q)
            self.assertEqual(self.invoke(q, cli=True), "Sources disagree: " + q)
            self.assertIn("Sources disagree: " + q, self.invoke("Plan goal 1 for lamp A using events on"))
            self.assertIn("ask for a result first", self.invoke("Remember that result"))
            self.assertIn("Sources disagree: " + q, self.invoke("Research plan"))
            self.assertEqual(self.invoke("What do you need?"), q)
            self.invoke("Cancel plan")
        missing = q + " ||| unknown ||| log ||| No reading"
        for order in ([missing, zero], [zero, missing]):
            book.write_text("\n".join(order))
            self.assertIn("evidence: Measured dark", self.invoke(q))
            self.assertIn("evidence: Measured dark", self.invoke("Plan goal 1 for lamp A using events on"))
            self.invoke("Cancel plan")
        self.invoke("Plan goal 1 using events on")
        self.assertIn("evidence: Measured dark", self.invoke("Research plan for lamp A"))
        book.write_text("\n".join([zero, one]))
        self.assertIn("ask for a result first", self.invoke("Remember that result"))

    def test_direct_recall_checks_the_same_saved_bench_as_the_planner(self):
        sample = Path("examples/native/benches/studio-lamp.bench")
        (self.root / sample.parent).mkdir(parents=True)
        shutil.copyfile(Path(__file__).resolve().parents[1] / sample, self.root / sample)
        self.assertIn("plan brighten", self.invoke("Find a way to turn on studio lamp."))
        probes = self.state.with_name("probes_studio-lamp.txt")
        before = probes.read_bytes()
        q = "For studio lamp, starting from reset, what is the outcome after brighten?"
        self.assertIn("with measured outcome 1.", self.invoke(q, cli=True))
        self.state.with_name("research.kb").write_text(q + " ||| 0 ||| manual ||| Expected dark")
        self.assertEqual(self.invoke(q), "Sources disagree: " + q)
        self.assertEqual(self.invoke(q, cli=True), "Sources disagree: " + q)
        self.assertIn("Sources disagree: " + q, self.invoke("Find a way to turn on studio lamp."))
        self.assertIn("Sources disagree: " + q, self.invoke("Research plan"))
        self.assertEqual(probes.read_bytes(), before)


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
