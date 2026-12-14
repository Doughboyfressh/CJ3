"""One physical lesson carried through both workers and an actual delivery."""
import json
from pathlib import Path
import subprocess
import sys
import unittest

from test_object_chat import ManagedChat, STATIONS


CHAT = SELF = MIND = SERVICE = ASK = None
if __name__ == "__main__":
    if len(sys.argv) < 5:
        raise SystemExit("usage: test_profile_unity.py CHAT SELF MIND MINDSVC")
    CHAT, SELF, MIND, SERVICE = (Path(p).resolve() for p in sys.argv[1:5])
    del sys.argv[1:5]
    if sys.argv[1:2] == ["--ask"]:
        ASK = Path(sys.argv[2]).resolve()
        del sys.argv[1:3]

PATTERN = "walk from @a to @b"
EPISODE = "chat:" + PATTERN
WALK = "How much energy would it take to walk from station 6 to station 2?"
RECENT = "What did you learn recently?"
TASK = "route 6 2 for walk from 6 to @station | entrega"


def programs(records):
    return {row[0]: row[1] for row in records if row[0].startswith("chat:")}


@unittest.skipUnless(CHAT and SELF and MIND and SERVICE, "supply all four native programs")
class ProfileUnity(ManagedChat):
    binary = CHAT

    def setUp(self):
        super().setUp()
        self.profile = self.state.parent
        self.genome = self.profile / "pi.genome"
        self.genome.write_bytes(b"days 1\nattempts 0\ncap 40\nshards 1\ndreams 0\nnightwords 0\n")

    @unittest.skipUnless(ASK, "supply --ask with the one-shot native reader")
    def test_taught_task_history_uses_the_current_lesson_before_practice(self):
        lesson = self.profile / "chat_lessons.txt"
        lesson.write_bytes(b"task numbers parcel count := n\n")
        self.genome.write_bytes(self.genome.read_bytes().replace(b"attempts 0", b"attempts 64"))
        with self.store.session():
            subprocess.check_output([SERVICE], cwd=self.root, timeout=120)
        rows = (self.root / "out" / "mindsvc-final-episodes.txt").read_text().splitlines()
        solved = {json.loads(row)[0] for row in rows}
        self.assertIn("taught: parcel count", solved)
        image = self.profile / "pi_softwell.swssd"
        original = image.read_bytes()

        def readers(count):
            response = self.chat(RECENT)[0]
            self.assertIn(f"for {count} practice tasks including ", response)
            for command in ([CHAT, "ask", RECENT], [ASK, RECENT], [SELF, "ask", RECENT]):
                with self.store.session():
                    output = subprocess.check_output(command, cwd=self.root, text=True, timeout=90)
                self.assertEqual(output.strip(), response)
            self.assertEqual(image.read_bytes(), original)
            return response

        initial = readers(len(solved))
        self.chat("Checkpoint Pi")
        lesson.write_bytes(b"task numbers parcel count := + n n\n")
        readers(len(solved) - 1)
        self.chat("Rollback Pi")
        self.assertEqual(readers(len(solved)), initial)

    def test_host_history_tracks_the_resume_checkpoint(self):
        journal = self.profile / "pi_episodes.txt"
        checkpoint = self.profile / "pi_mind.state"
        vocab = self.profile / "pi_vocab.txt"

        def history():
            before = self.chat(RECENT)[0]
            with self.store.session():
                reply = subprocess.check_output([SELF, "ask", RECENT], cwd=self.root,
                                                encoding="utf-8", timeout=90)
            self.assertEqual(reply.strip(), before)
            return before

        settings = self.genome.read_bytes()

        def practice(attempts):
            self.genome.write_bytes(settings.replace(b"attempts 0", f"attempts {attempts}".encode()))
            with self.store.session():
                subprocess.check_output([MIND, vocab, "full", "nodream", self.genome, "-"],
                                        cwd=self.root, timeout=120)

        baseline = history()
        practice(4)
        saved = checkpoint.read_bytes()
        original = journal.read_bytes()
        names = [json.loads(row)[0] for row in original.splitlines()]
        self.assertEqual(len(names), 3)
        expected = history()
        self.assertIn("3 practice tasks including " + min(names), expected)
        self.chat("Checkpoint Pi")

        # The journal may lag behind a completed run. Even a perfectly
        # valid solution in that file is not a replacement for the snapshot.
        journal.write_bytes(original.splitlines()[0] + b"\n")
        self.assertEqual(history(), expected)
        journal.unlink()
        self.assertEqual(history(), expected)
        self.assertFalse(journal.exists())
        self.assertEqual(checkpoint.read_bytes(), saved)
        practice(0)
        self.assertEqual(history(), expected)

        # An intact journal must not disguise a damaged managed checkpoint.
        journal.write_bytes(original)
        checkpoint.write_bytes(saved[:-1])
        self.assertEqual(history(), baseline)
        self.chat("Rollback Pi")
        self.assertEqual(checkpoint.read_bytes(), saved)
        self.assertEqual(journal.read_bytes(), original)
        self.assertEqual(history(), expected)

    def test_vm_only_practice_is_verified_in_shared_history(self):
        import hashlib
        import struct
        from test_profile_checkpoint import native_value

        def history():
            before = self.chat(RECENT)[0]
            with self.store.session():
                checked = subprocess.check_output([SELF, "ask", RECENT], cwd=self.root,
                                                  encoding="utf-8", timeout=90)
            self.assertEqual(checked.strip(), before)
            return before

        self.genome.write_bytes(self.genome.read_bytes().replace(b"attempts 0", b"attempts 4"))
        baseline = history()
        self.chat("Checkpoint Pi")
        with self.store.session():
            subprocess.check_output([SERVICE], cwd=self.root, timeout=120)
        host = self.profile / "pi_episodes.txt"
        self.assertFalse(host.exists())
        diag = self.root / "out" / "mindsvc-final-episodes.txt"
        rows = [json.loads(line) for line in diag.read_text().splitlines()]
        self.assertEqual(len(rows), 3)
        diag.unlink()
        words = self.profile / "pi_softwell.words"
        original = words.read_bytes()
        self.assertEqual(native_value(original.decode())["practice"], rows)
        report = history()
        self.assertIn("3 practice tasks including " + min(r[0] for r in rows), report)

        # A valid outer checksum does not make an edited practice record
        # part of the saved machine. The whole projection must be ignored.
        header, digest, payload = original.split(b"\n")
        changed = payload.replace(b'["t",[120,94,50]]', b'["t",[120,94,51]]')
        self.assertNotEqual(changed, payload)
        checksum = str(list(struct.unpack(">8I", hashlib.sha256(changed).digest()))).encode()
        words.write_bytes(b"\n".join((header, checksum, changed)))
        self.assertEqual(history(), baseline)
        words.write_bytes(original)
        # A task seen on both backends must be counted once.
        host.write_text(json.dumps(rows[0]) + "\n")
        self.assertEqual(history(), report)
        self.chat("Rollback Pi")
        self.assertFalse(words.exists())
        self.assertEqual(history(), baseline)

    def readers(self):
        answers = self.inspect(WALK, RECENT, "Where are you?")
        with self.store.session():
            output = subprocess.check_output(
                [SELF, "talk"], cwd=self.root, encoding="utf-8", timeout=90,
                input="\n".join((WALK, RECENT, "Where are you?", "bye", "")))
        self.assertEqual(output.splitlines()[1:-1], ["Pi: " + line for line in answers])
        return answers

    def workers(self, expected, service_first):
        # Reopen both independent checkpoints in a different order after a
        # correction. Remove the diagnostics first so stale output cannot pass.
        body = self.state.read_bytes()
        for worker in ([SERVICE, MIND] if service_first else [MIND, SERVICE]):
            with self.store.session():
                if worker == MIND:
                    trace = self.root / "out/wake.trace"
                    trace.unlink(missing_ok=True)
                    subprocess.check_output(
                        [MIND, self.profile / "pi_vocab.txt", "full", "nodream", self.genome, "-", trace],
                        cwd=self.root, timeout=120)
                    first = json.loads(trace.read_text().splitlines()[0])
                    self.assertEqual(programs(first["epi0"]), expected)
                    journal = self.profile / "pi_episodes.txt"
                else:
                    journal = self.root / "out/mindsvc-final-episodes.txt"
                    journal.unlink(missing_ok=True)
                    subprocess.check_output([SERVICE], cwd=self.root, timeout=120)
                self.assertEqual(programs(map(json.loads, journal.read_text().splitlines())), expected)
            self.assertEqual(self.state.read_bytes(), body)

    @unittest.skipUnless(ASK, "supply --ask with the one-shot native reader")
    def test_rate_recheck_preserves_the_source_and_its_callers_before_chat_revisits(self):
        import sequence_lessons as seq

        self.chat("Body episode 4 0 1")
        for commands in seq.competing_rate_lessons():
            self.chat(*commands)
        cache = self.profile / "cognition.txt"
        journal = self.profile / "demonstrations.txt"
        snapshot = cache.read_bytes()
        saved = json.loads(snapshot.strip().splitlines()[-1][:-4])
        source = seq.WEIGH.format(a="@a", b="@b")
        caller = seq.INVOICE.format(a="@a", b="@b")
        self.assertTrue(saved["solver"]["rates"])
        self.assertTrue(saved["library"][source]["rate_check"])
        self.assertIn(source, saved["library"][caller]["call"][1])
        all_rules = {"chat:" + k: v["mind"] for k, v in saved["library"].items()}
        independent = {k: v for k, v in all_rules.items() if k not in ("chat:" + source, "chat:" + caller)}
        question = seq.INVOICE.format(a=5, b=4)

        def check(rules, service_first):
            evidence = journal.read_bytes()
            self.workers(rules, service_first)
            history, imagined = self.inspect(RECENT, "Imagine: " + question)
            self.assertIn(f"{len(rules)} rules from examples", history)
            if "chat:" + caller in rules:
                self.assertIn(f"Simulated prediction: {seq.invoice(5, 4)}.", imagined)
            else:
                self.assertIn("need a verified program", imagined)
            with self.store.session():
                for cmd in ([ASK, RECENT], [SELF, "ask", RECENT]):
                    reply = subprocess.check_output(cmd, cwd=self.root, text=True, timeout=90)
                    self.assertEqual(reply.strip(), history)
            self.assertEqual(journal.read_bytes(), evidence)
            self.assertEqual(cache.read_bytes(), snapshot)

        # Keep two independent practice checkpoints. Change the source's
        # evidence without asking chat to save a fresh comparison.
        check(all_rules, False)
        self.inspect("Example: weigh 3 beams with 0 struts => 34", "Checkpoint Pi")
        check(all_rules, True)
        self.inspect("Example: weigh 3 beams with 0 struts => 999")
        check(independent, False)
        self.chat("Rollback Pi")
        check(all_rules, True)

    @unittest.skipUnless(ASK, "supply --ask with the one-shot native reader")
    def test_prediction_survives_worker_restarts_correction_and_rollback(self):
        import sequence_lessons as seq

        self.genome.write_bytes(self.genome.read_bytes().replace(b"attempts 0", b"attempts 1"))
        question = seq.INVOICE.format(a=5, b=4)
        answer = seq.invoice(5, 4)
        replies = self.chat("Body episode 4 0 1", *seq.lesson())
        self.assertEqual(replies[-1], str(answer))
        history = json.loads(self.inspect("Prediction history")[0])
        original = history[0]
        self.assertEqual((original["question"], original["answer"]), (question, answer))
        names = [p.format(a="@a", b="@b") for p in (seq.WEIGH, seq.RATE, seq.INVOICE)]
        self.assertEqual([step[0] for step in original["steps"]], names)
        self.assertEqual(set(original["sources"]), set(names))
        journal = self.profile / "demonstrations.txt"
        self.assertNotIn(question.encode() + b"|", journal.read_bytes())
        cognition = self.profile / "cognition.txt"
        library = json.loads(cognition.read_bytes().strip().splitlines()[-1][:-4])["library"]
        rules = {"chat:" + name: library[name]["mind"] for name in names}
        host_rows = self.profile / "pi_episodes.txt"
        saved = [journal, cognition, host_rows, self.profile / "pi_mind.state", self.profile / "pi_softwell.swssd"]

        def check(status):
            # A history read or recheck must not add an observation, teach
            # the old answer to a worker or advance its practice schedule.
            before = [path.read_bytes() for path in saved]
            log, recheck, practice = self.inspect("Prediction history", "Recheck prediction", RECENT)
            self.assertEqual(json.loads(log), history)
            result = json.loads(recheck)
            self.assertEqual(result["status"], status)
            self.assertEqual((result["outcome"], result["readings"]), ("unobserved", []))
            self.assertEqual(result["original"], original)
            self.assertEqual(result["current"], original if status == "unchanged" else None)
            with self.store.session():
                for request, expected in [("Prediction history", history), ("Recheck prediction", result)]:
                    reply = subprocess.check_output([ASK, request], cwd=self.root, text=True, timeout=60)
                    self.assertEqual(json.loads(reply), expected)
            self.assertEqual([path.read_bytes() for path in saved], before)
            return practice

        self.workers(rules, service_first=True)
        for rows in (host_rows, self.root / "out/mindsvc-final-episodes.txt"):
            self.assertEqual({json.loads(row)[0] for row in rows.read_text().splitlines()},
                             {"x^2", *rules})
        self.assertIn("3 rules from examples", check("unchanged"))
        self.inspect("Checkpoint Pi")
        anchor = [path.read_bytes() for path in saved]

        # Challenge the second operation, leaving only the first usable.
        self.inspect(f"Example: rate 1 grams with 1 struts => {seq.rate(1, 1) + 1}")
        self.assertIn("1 rule from examples", check("withdrawn"))
        first = "chat:" + names[0]
        self.workers({first: rules[first]}, service_first=False)
        self.assertIn("1 rule from examples", check("withdrawn"))

        # Make the most recent prediction different before rolling back.
        fresh = seq.WEIGH.format(a=2, b=6)
        prediction, changed = self.inspect(fresh, "Prediction history")
        self.assertEqual(prediction, str(seq.weight(2, 6)))
        self.assertEqual(json.loads(changed)[0]["question"], fresh)
        self.chat("Rollback Pi")
        self.assertEqual([path.read_bytes() for path in saved], anchor)
        self.assertIn("3 rules from examples", check("unchanged"))

    def test_compound_skill_is_rebuilt_from_examples_in_both_workers(self):
        from test_word_transfer import FIXTURE, QUESTION, ROUTE, examples

        (self.profile / "pi_vocab.txt").write_bytes((FIXTURE / "library-true.txt").read_bytes())
        lesson = examples("increment")
        pattern = "batch @a with @b plus @c"
        tree = ["w", 1, [["w", 0, [["v", "x"]]]]]
        self.chat("Body episode 4 0 1", "Teach language entrega => continue", *lesson)
        self.assertIn(pattern, self.readers()[1])
        self.workers({"chat:" + pattern: tree}, service_first=True)
        self.assertEqual(self.inspect(QUESTION)[0], "5")
        self.inspect("Checkpoint Pi")
        self.inspect(lesson[0].split(" =>")[0] + " => 99")
        self.assertNotIn(pattern, self.readers()[1])
        self.workers({}, service_first=False)
        self.assertIn("No changes made", self.inspect("Body act " + ROUTE)[0])
        self.chat("Rollback Pi")
        self.workers({"chat:" + pattern: tree}, service_first=False)
        self.assertIn("2 of 5", self.chat("Body act " + ROUTE)[0])

    def test_transferred_formula_withdraws_a_conflicting_worker_word(self):
        # All eight training sums equal three times the first input. A
        # worked sum taught under a different name takes precedence in
        # chat, so the competing word must leave both workers' memories.
        (self.profile / "pi_vocab.txt").write_bytes(b"L I * 3 head p0")
        pattern = "batch @a with @b plus @c"
        word = {"chat:" + pattern: ["w", 0, [["v", "x"]]]}
        question = "batch 2 with 3 plus 5"
        route = "Body plan route 6 2 for " + question
        self.chat("Body episode 4 0 1",
                  *(f"Example: batch {i} with {i-1} plus {i+1} => {3*i}" for i in range(2, 10)))
        self.assertEqual(self.inspect(question)[0], "6")
        self.assertIn("job 1 of 6", self.inspect(route)[0])
        self.workers(word, service_first=True)

        self.chat("Example: mix 2 with 3 plus 4 => 2 + 3 + 4")
        self.assertEqual(self.inspect(question)[0], "10")
        self.assertIn("No changes made", self.inspect(route)[0])
        self.assertNotIn(pattern, self.readers()[1])
        self.workers({}, service_first=False)

        # The formula still exists but no longer fits this target.
        self.chat("Example: batch 3 with 1 plus 2 => 9")
        self.assertEqual(self.inspect(question)[0], "6")
        self.assertIn("job 1 of 6", self.inspect(route)[0])
        self.workers(word, service_first=False)

    def test_two_slot_formula_takes_priority_over_a_saved_route(self):
        # Training differences are 1 or 2, so 2*d and d*(d-1)+2 agree.
        # The first request saves the former before chat sees the latter.
        points = [(3, 2), (5, 3), (4, 2), (4, 3), (6, 4), (5, 4)]
        pattern = "price @a beams with @b struts"
        question = "price 5 beams with 2 struts"
        route = "route 6 2 for " + question
        self.chat("Body episode 4 0 1",
                  *(f"Example: price {a} beams with {b} struts => {2*(a-b)}" for a, b in points))
        self.assertEqual(self.inspect(question)[0], "6")
        self.assertIn("job 1 of 6", self.inspect("Body plan " + route)[0])
        record = (self.profile / "cognition.txt").read_bytes().strip().splitlines()[-1]
        tree = json.loads(record[:-4])["library"][pattern]["mind"]
        self.workers({"chat:" + pattern: tree}, service_first=False)

        self.chat("Example: mix 6 and 3 => (6-3)*(6-3-3/3) + (3+3)/3")
        self.assertEqual(self.inspect(question)[0], "8")
        for refusal in self.inspect("Body plan " + route, "Body act " + route):
            self.assertIn("No changes made", refusal)
        self.assertNotIn(pattern, self.readers()[1])
        self.workers({}, service_first=True)

        self.chat("Example: price 6 beams with 3 struts => 6")
        self.assertEqual(self.inspect(question)[0], "6")
        self.assertIn("job 1 of 6", self.inspect("Body plan " + route)[0])
        self.assertIn(pattern, self.readers()[1])

    def test_one_observation_controls_reports_practice_and_physical_actions(self):
        self.chat("Teach language entrega => continue", "Body episode 4 0 1", "Body call luna")
        self.workers({}, service_first=False)
        self.assertIn("verified", self.chat("Body study 6")[0])
        observations = self.profile / "demonstrations.txt"
        examples = observations.read_bytes()
        self.assertNotIn(b"walk from 2 to 6|", examples)
        record = (self.profile / "cognition.txt").read_bytes().strip().splitlines()[-1]
        expected = {EPISODE: json.loads(record[:-4])["library"][PATTERN]["mind"]}
        self.workers(expected, service_first=True)
        initial = self.readers()
        self.assertIn("8 walking energy units", initial[0])
        self.assertIn(PATTERN, initial[1])
        self.assertIn("station 2", initial[2])
        self.assertIn("job 1 of 8", self.inspect("Body plan " + TASK)[0])
        self.inspect("Checkpoint Pi")
        files = [self.state, observations, self.profile / "pi_mind.state", self.profile / "pi_softwell.swssd"]
        before = [path.read_bytes() for path in files]

        self.inspect("Example: walk from 2 to 5 => 99")
        challenged = self.readers()
        self.assertIn("need a verified", challenged[0])
        self.assertNotIn(PATTERN, challenged[1])
        self.workers({}, service_first=False)
        self.assertEqual(self.readers(), challenged)
        for refusal in self.inspect("Body plan " + TASK, "Body act " + TASK, "Body visit 6 within 8"):
            self.assertIn("No changes made.", refusal)

        self.chat("Rollback Pi")
        self.assertEqual([path.read_bytes() for path in files], before)
        self.workers(expected, service_first=True)
        self.assertEqual(self.readers(), initial)
        result, why, route = self.chat("Body act " + TASK, "Why?", "Body route trace")
        self.assertIn("2 of 8", result)
        self.assertIn("walk from 2 to 6", why)
        count = json.loads(route)["count"]
        self.assertEqual(json.loads(route)["remaining"], count - 2)

        # Replay the alternative physical walk. Its independent sensor deltas
        # should justify the earlier job count, with no extra training pair.
        self.chat("Rollback Pi")
        answer, stations, trace = self.chat("Body visit 6 within 8", STATIONS, "Body trace")
        self.assertIn("Spent 8 of 8", answer)
        prev, last = json.loads(stations)["visits"][-2:]
        self.assertEqual((prev["to"], last["to"]), (2, 6))
        frames = json.loads(trace)["frames"]
        spent = sum(frames[i - 1]["sense"]["energy"] - frames[i]["sense"]["energy"]
                    for i in range(prev["tick"] + 1, last["tick"] + 1)
                    if frames[i]["sense"]["event"] == "walked")
        self.assertEqual(spent, count)
        self.assertEqual(observations.read_bytes(), examples)

    def test_current_history_precedes_a_superseded_job_report(self):
        question = "What did you learn?"
        current, recent = self.chat(question, RECENT)
        self.assertEqual(current, recent)
        self.assertIn("no verified lessons", current)
        self.chat("Body episode 4 0 1", "Body study 6", "Checkpoint Pi")
        report = self.profile / "pi_report.txt"
        previous = report.read_bytes()
        self.assertIn(b"verified walk from @a to @b", previous)
        self.inspect("Example: walk from 2 to 5 => 99")
        for supported in (False, True):
            if supported:
                self.chat("Rollback Pi")
            with self.store.session():
                answer, check = (subprocess.check_output(
                    [binary, "ask", question], cwd=self.root, encoding="utf-8", timeout=90).strip()
                    for binary in (CHAT, SELF))
            current, earlier = answer.split("\nEarlier reports may include rules I no longer use.\n")
            self.assertTrue(current.startswith(check), current)
            self.assertEqual(self.inspect(RECENT), [check])
            self.assertEqual(PATTERN in current, supported)
            self.assertEqual(earlier, previous.decode().strip())
            self.assertEqual(report.read_bytes(), previous)

    def test_physical_endpoint_limits_apply_in_both_directions(self):
        self.chat("Body episode 4 0 1", "Body study 6", "Body episode 2 0 1")
        for pair in ("0 to 2", "2 to 0", "15 to 13", "13 to 15", "12 to 13",
                     "13 to 12", "@visits to @station", "@station to @visits"):
            task = "route 6 2 for walk from " + pair
            for refusal in self.inspect("Body plan " + task, "Body act " + task):
                self.assertIn("No changes made.", refusal, pair)
        # The last physical station remains available in either order.
        for pair in ("11 to 12", "12 to 11"):
            self.assertIn("job 1 of 2", self.inspect("Body plan route 6 2 for walk from " + pair)[0])

    def test_user_calculation_with_the_same_name_retains_its_domain(self):
        points = [(5, 2), (8, 3), (4, 2), (9, 3), (6, 4), (7, 2)]
        self.chat("Body episode 4 0 1", *(f"Example: walk from {a} to {b} => {2 * (a-b)}"
                                          for a, b in points))
        self.assertEqual(self.inspect("walk from 15 to 13", "walk from 13 to 15"), ["4", "-4"])
        task = "route 6 2 for walk from 15 to 13"
        self.assertIn("job 1 of 4", self.inspect("Body plan " + task)[0])
        self.assertIn("1 of 4", self.chat("Body act " + task)[0])


if __name__ == "__main__":
    unittest.main(verbosity=2)
