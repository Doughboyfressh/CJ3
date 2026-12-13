"""Study walking energy in a real managed chat and replay its measurements."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import unittest

import sequence_lessons as seq
from test_object_chat import ManagedChat, OBJECTS, STATIONS


ROOT = Path(__file__).resolve().parents[1]
CHAT = Path(sys.argv.pop(1)).resolve() if __name__ == "__main__" and len(sys.argv) > 1 else None
START = "Body episode 4 0 1"
STUDY = "Body study trace"
TRACES = (STUDY, STATIONS, OBJECTS, "Body trace")
PATTERN = "walk from @a to @b"


def energy(frames, start, end):
    # Scan forward, counting a step only when the body's position changes.
    return sum(frames[i - 1]["sense"]["energy"] - frames[i]["sense"]["energy"]
               for i in range(start + 1, end + 1)
               if frames[i - 1]["sense"]["x"] != frames[i]["sense"]["x"])


@unittest.skipUnless(CHAT, "supply native chat")
class WalkStudy(ManagedChat):
    binary = CHAT

    def setUp(self):
        super().setUp()
        self.journal = self.state.with_name("demonstrations.txt")
        self.cognition = self.state.with_name("cognition.txt")

    def evidence(self):
        return tuple(p.read_bytes() if p.exists() else None
                     for p in (self.state, self.journal, self.cognition))

    def unchanged(self, *commands):
        before = self.evidence()
        result = self.chat(*commands)
        self.assertEqual(self.evidence(), before)
        return result

    def check_batch(self, expected, size, verified):
        status, stations, objects, trace = map(json.loads, self.unchanged(*TRACES))
        visits = stations["visits"]
        trials = status["trials"]
        self.assertEqual([v["to"] for v in visits], expected)
        self.assertEqual(len(trials), size)
        self.assertEqual(status["observations"], len(expected))
        self.assertEqual(status["verified"], verified)
        self.assertEqual((stations["lessons"], stations["teachable"]), ([], 0))
        frames = trace["frames"]
        observations = objects["observations"]
        self.assertEqual(len(observations), len(visits) + 1)
        rows = []
        first_trial = len(visits) - size
        for i, visit in enumerate(visits):
            start, origin, _ = observations[i]
            end, target, _ = observations[i + 1]
            self.assertEqual((visit["from"], visit["to"], visit["tick"]), (origin, target, end))
            sense = frames[end]["sense"]
            self.assertEqual((sense["x"] + 1, sense["contact"], sense["raised"]), (target, 1, 1))
            spent = energy(frames, start, end)
            lo, hi = sorted((origin, target))
            rows.append(f"answer|walk from {lo} to {hi}|body-energy|{spent}|end")
            if i >= first_trial:
                trial = trials[i - first_trial]
                self.assertEqual((trial["from"], trial["to"], trial["spent"]), (origin, target, spent))
                self.assertTrue(trial["reason"])
                self.assertIsInstance(trial["forecasts"], list)
        self.assertEqual(len(set(rows)), len(rows))
        self.assertEqual([r for r in self.journal.read_text().splitlines() if r], rows)
        return status, stations, objects, trace

    def test_two_batches_restart_verify_a_new_walk_and_roll_back_together(self):
        self.chat(START, "Body call luna", "Body study 2")
        first = self.check_batch([3, 1], 2, False)
        self.assertEqual([t["forecasts"] for t in first[0]["trials"]], [[], []])
        self.assertIn("checkpoint saved", self.unchanged("Checkpoint Pi")[0])
        saved = self.evidence()

        # A new process continues the same experiment. Six is a ceiling.
        self.chat("Body study 6")
        second = self.check_batch([3, 1, 2, 3, 5, 2], 4, True)
        status, stations, _, trace = second
        old = first[-1]["frames"]
        self.assertEqual(trace["frames"][:len(old)], old)
        last = status["trials"][-1]
        self.assertIn(last["spent"], last["forecasts"])
        learned = self.evidence()
        self.assertTrue(all(a != b for a, b in zip(saved, learned)))
        self.assertIn(PATTERN, self.cognition.read_text())
        self.unchanged("Body teach invented steps")
        self.assertEqual(self.check_batch([3, 1, 2, 3, 5, 2], 4, True), second)

        # Use the new rule before any ordinary question could train it.
        self.assertNotIn(b"walk from 2 to 9|", self.journal.read_bytes())
        self.unchanged("Body visit 9 within 13")
        after = json.loads(self.chat("Body visit 9 within 14", "Body trace")[-1])["frames"]
        self.assertEqual(after[-1]["sense"]["x"] + 1, 9)
        self.assertEqual(energy(after, stations["tick"], len(after) - 1), 14)
        self.assertEqual(self.evidence()[1:], learned[1:])

        self.chat("Rollback Pi")
        self.assertEqual(self.evidence(), saved)
        self.assertEqual(self.check_batch([3, 1], 2, False), first)
        self.unchanged("Body visit 9 within 14")
        self.chat("Body study 8")
        self.assertEqual(self.check_batch([3, 1, 2, 3, 5, 2], 4, True), second)
        self.assertEqual(self.evidence(), learned)

    def test_a_worked_formula_cannot_erase_measured_observations(self):
        self.chat(START, "Body study 6")
        before = json.loads(self.unchanged(STUDY)[0])
        self.assertTrue(before["verified"])
        self.chat("Example: mix 2 with 3 => (3-2)+(3-2)")
        after = json.loads(self.unchanged(STUDY)[0])
        self.assertEqual(after["observations"], before["observations"])
        self.assertFalse(after["verified"])

    def test_nested_source_must_agree_beyond_the_last_measured_walk(self):
        def examples(pattern, points, fn):
            with self.journal.open("ab") as f:
                for a, b in points:
                    prompt = pattern.format(a=a, b=b)
                    f.write(f"answer|{prompt}||{fn(a,b)}|end\n".encode())

        charge = "charge {a} beams with {b} struts"
        tax = "tax {a} beams with {b} struts"
        points = [(i, i) for i in range(1, 6)] + [(2, 5)]
        self.chat(START, "Body study 6")
        examples(seq.WEIGH, seq.SOURCES, seq.weight)
        examples(charge, points, lambda a,b: seq.weight(a,b)-7)
        examples(tax, seq.SOURCES, lambda a,b: seq.weight(a,b)-7+2*(a-b))
        self.chat("weigh 5 beams with 4 struts", "charge 1 beams with 0 struts", "tax 5 beams with 4 struts")
        # Replace the short distance formula with an equivalent saved
        # composition. The body readings and trial log stay unchanged.
        state = json.loads(self.cognition.read_bytes().strip().splitlines()[-1][:-4])
        lib = state["library"]
        names = [name.format(a="@a", b="@b") for name in (charge, tax)]
        a, b = (lib[name] for name in names)
        self.assertEqual(a["call"][0], "use")
        tree = ["-", a["tree"], b["tree"]]
        lib[PATTERN].update(method="operation composition", call=["-", names, 1, 0], depth=2,
                            tree=tree, mind=["op", "-", [a["mind"], b["mind"]]])
        state["walk_study"]["tree"] = tree
        with self.cognition.open("ab") as f:
            f.write(json.dumps(state, separators=(",", ":")).encode() + b"|end\n")
        self.assertTrue(json.loads(self.unchanged(STUDY)[0])["verified"])
        # The new source agrees on the diagonal and on (2,5), the
        # final test. It disagrees at the unmeasured pair (3,6).
        examples("score {a} beams with {b} struts", seq.SOURCES,
                 lambda a,b: seq.weight(a,b)+(a-b)*(a-2))
        self.chat("score 5 beams with 4 struts")
        status, known, disputed = self.unchanged(STUDY, "walk from 2 to 5", "walk from 3 to 6")
        self.assertEqual(known, "6")
        self.assertIn("I need", disputed)
        self.assertFalse(json.loads(status)["verified"])
        self.chat("Example: charge 1 beams with 0 struts => 3")
        self.assertTrue(json.loads(self.unchanged(STUDY)[0])["verified"])

    def test_user_examples_and_conflicting_measurements_are_never_overwritten(self):
        self.chat(START, "Checkpoint Pi", "Example: walk from 1 to 5 => 5 - 1",
                  "Example: walk from 3 to 8 => 8 - 3")
        self.unchanged("Body study 8")
        self.assertEqual(self.chat("walk from 9 to 2"), ["-7"])
        # Even an accurate example is still the user's, without a source tag.
        self.chat("Rollback Pi", "Example: walk from 3 to 4 => 2")
        self.unchanged("Body study 2")
        self.chat("Rollback Pi", "Body study 2", "Example: walk from 3 to 4 => 99")
        self.assertIn(b"walk from 3 to 4|body-energy|2|end", self.journal.read_bytes())
        self.assertIn(b"walk from 3 to 4||99|end", self.journal.read_bytes())
        self.unchanged("Body study 6")

    def test_only_a_replayable_pair_reading_can_block_a_walking_study(self):
        self.chat(START)
        source = self.root / "examples/native/measurements/steps.pair"
        source.parent.mkdir(parents=True, exist_ok=True)
        source.write_bytes(b"walk from @a to @b\n3 4 2\n")
        stamp = "steps:" + hashlib.sha256(source.read_bytes()).hexdigest()
        row = f"instrument|walk from 3 to 4|{stamp}|2|end\n"
        self.journal.write_bytes(row.encode())
        self.assertIn("conflict", self.unchanged("Body study 1")[0])
        self.journal.write_bytes(row.replace("|2|", "|99|").encode())
        self.assertIn("1 trip", self.chat("Body study 1")[0])
        self.assertEqual(json.loads(self.unchanged(STUDY)[0])["observations"], 1)
        self.assertIn("walk from 3 to 4|body-energy|2|end", self.journal.read_text())

    def test_invalid_counts_pending_cargo_and_corrupt_records_never_move(self):
        self.chat(START)
        self.unchanged(*("Body study " + n for n in ("0", "9", "01", "-1", "1.5", "3 4")))
        self.chat("Body route 3 6 2")
        report = json.loads(self.unchanged("Body study 2", "Body route trace")[-1])
        self.assertEqual(report["remaining"], 2)
        self.chat("Body finish", "Body study 1")
        self.assertEqual(json.loads(self.unchanged(STUDY)[0])["observations"], 1)
        saved = self.journal.read_bytes()
        self.journal.write_bytes(saved + b"answer|walk from 1 to 5|body-energy|bad|end\n")
        self.unchanged("Body study 2")
        self.journal.write_bytes(saved)
        self.state.write_bytes(self.state.read_bytes() + b"bad")
        self.unchanged("Body study 2")

    def test_the_visit_limit_spans_manual_and_experimental_actions(self):
        self.chat(START, *(("Body visit 3", "Body visit 4") * 5), "Body visit 3")
        reply, status, stations = self.chat("Body study 8", STUDY, STATIONS)
        self.assertIn("1 trip", reply)
        self.assertEqual(json.loads(status)["observations"], 1)
        self.assertEqual(len(json.loads(stations)["visits"]), 12)
        self.unchanged("Body study 1", "Body teach made up")

    def test_unmanaged_session_cannot_change_the_profile(self):
        self.chat(START)
        before = self.evidence()
        subprocess.run([CHAT], cwd=self.root, input="Body study 2\n", text=True,
                       capture_output=True, check=True, timeout=30)
        self.assertEqual(self.evidence(), before)

    def test_interrupted_publication_recovers_the_last_turn_not_the_older_anchor(self):
        self.chat(START, "Checkpoint Pi", "Body study 2")
        anchor = self.store.read("ANCHOR")
        status = self.unchanged(STUDY)
        saved = self.evidence()
        # Deny each append in turn, after the new body has been installed.
        # Let the process failure escape the session just as ./pi does.
        for path in (self.journal, self.cognition):
            with self.subTest(path=path.name):
                mode = path.stat().st_mode
                try:
                    path.chmod(0o400)
                    if os.access(path, os.W_OK):
                        self.skipTest("read-only files are writable by this account")
                    with self.assertRaises(subprocess.CalledProcessError):
                        self.chat("Body study 6", "Body visit 12")
                finally:
                    path.chmod(mode)
                self.assertTrue(self.store.read("SESSION"))
                self.assertNotEqual(self.state.read_bytes(), saved[0])
                self.assertEqual(self.journal.read_bytes() == saved[1], path == self.journal)
                self.assertEqual(self.cognition.read_bytes(), saved[2])
                self.assertEqual(self.chat(STUDY), status)
                self.assertEqual(self.evidence(), saved)
                self.assertEqual(self.store.read("ANCHOR"), anchor)

    def test_study_waits_for_a_real_background_worker(self):
        # The native worker waits for our signal. Avoid racing a fixed sleep.
        suffix = ".exe" if os.name == "nt" else ""
        compiler = ROOT / "out" / ("t_g2" + suffix)
        if not compiler.exists():
            compiler = ROOT / "out" / ("pic" + suffix)
        shutil.copy2(compiler, self.root / "out" / ("pic" + suffix))
        native = self.root / "examples/native"
        native.mkdir(parents=True)
        for name in ("examples/native/rt.pi", "examples/pic.pi", "examples/grown.pi"):
            shutil.copy2(ROOT / name, self.root / name)
        (native / "langgrow.pi").write_text("""skill main() -> Any {
  let start = ticks()
  while ticks()-start < 10000 {
    let m = mark()
    if release(m,rt_file_size("out/release") > 0) { return "released" }
  }
  return "timed out"
}
""")
        self.chat(START)
        before = self.evidence()
        with self.store.session():
            with subprocess.Popen([CHAT], cwd=self.root, stdin=subprocess.PIPE,
                                  stdout=subprocess.PIPE, encoding="utf-8") as child:
                child.stdin.write("Grow the language\nWhat's running?\nBody study 2\n")
                child.stdin.flush()
                try:
                    child.stdout.readline()
                    self.assertIn("| running |", child.stdout.readline())
                    child.stdout.readline()
                finally:
                    (self.root / "out/release").write_text("go")
                    child.communicate(timeout=30)
                self.assertEqual(child.returncode, 0)
        self.assertIn("released", self.state.with_name("pi_report.txt").read_text())
        self.assertEqual(self.evidence(), before)
        self.chat("Body study 2")
        self.assertEqual(json.loads(self.unchanged(STUDY)[0])["observations"], 2)


if __name__ == "__main__":
    unittest.main()
