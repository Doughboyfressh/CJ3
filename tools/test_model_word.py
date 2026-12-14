"""A frozen arithmetic word, a real Mind checkpoint and a profile rollback.

The transfer search reopens dormant words from an isolated Mind profile.
Only the negative controls supply activation flags.
"""
import hashlib
from importlib.util import find_spec
import itertools
import json
import os
from pathlib import Path
import runpy
import shutil
import subprocess
import sys
import tempfile
import unittest

from test_object_chat import ManagedChat


ROOT = Path(__file__).resolve().parents[1]
STUDY = ROOT / "research/eating/pi-mind-reuse"
ROUND7 = STUDY.parent / "pi-eat-weights-novel-6"
COMPILER = CHAT = MIND = None
if __name__ == "__main__" and len(sys.argv) >= 4:
    COMPILER, CHAT, MIND = (Path(sys.argv.pop(1)).resolve() for _ in range(3))


class FrozenEvidence(unittest.TestCase):
    def test_model_agreement_is_separate_from_accuracy_and_parseability(self):
        score = runpy.run_path(str(ROUND7 / "r7_scores.py"))["fresh_scores"]
        study = json.loads((ROUND7 / "r7_warm2.json").read_bytes())
        recorded = study["by10_fresh_model"]
        last = range(30, 640, 10)
        self.assertEqual(study["by10_clean"]["found"]["program"], "(last + 10)")
        self.assertEqual(score(recorded["model_outputs"], list(range(40, 650, 10)),
                               [x + 10 for x in last]), recorded)
        # The first two numeric answers are wrong for the task. The proposed
        # program reproduces those errors, misses the third and cannot match None.
        report = score([41, 52, 60, None], [40, 50, 60, 70], [41, 52, 61, 70])
        self.assertEqual((report["model_correct"], report["program_matches_model"]), (1, 2))
        with self.assertRaises(ValueError):
            score([40, 50], [40, 50], [40])

    def test_reuse_checks_source_bytes_and_all_eight_proposals(self):
        research = runpy.run_path(str(STUDY / "run.py"))
        verify = research["verified_words"]
        record = json.loads((STUDY / "frozen-words.json").read_bytes())
        frozen = research["COMMITMENT"].read_bytes()
        self.assertEqual(verify(record, frozen), record["words"])
        with self.assertRaisesRegex(ValueError, "checksum"):
            verify(record, frozen + b" ")
        # A refreshed checksum cannot hide a missing or disagreeing donor.
        for damage in ("missing", "different"):
            donors = json.loads(frozen)
            if damage == "missing":
                del donors["9"]
            else:
                donors["9"]["words"][1][0] += 1
            changed = json.dumps(donors).encode()
            source = dict(record, source_sha256=hashlib.sha256(changed).hexdigest())
            with self.assertRaisesRegex(ValueError, "seeds|disagree"):
                verify(source, changed)

    @unittest.skipUnless(COMPILER, "supply native compiler")
    def test_native_forced_labels_match_every_frozen_donor(self):
        study = STUDY.parent / "pi-cold-interventions"
        donors = json.loads((study / "frozen-interventions.json").read_bytes())
        self.assertEqual(set(donors), {str(seed) for seed in range(2, 10)})
        # Execute the published two-argument program once per input.
        # Compare the entire table independently with each donor's labels.
        with tempfile.TemporaryDirectory() as folder:
            binary = Path(folder) / ("force-hidden" + COMPILER.suffix)
            subprocess.check_output([COMPILER, study / "force-hidden.pi", binary], cwd=ROOT, timeout=90)
            observed = []
            for h in range(11):
                row = []
                for c in range(11):
                    result = subprocess.check_output([binary, str(h), str(c)], cwd=folder, timeout=10)
                    row.append(int(result))
                observed.append(row)
        for seed, donor in donors.items():
            with self.subTest(seed=seed):
                self.assertEqual(observed, donor["forced_y"])

    @unittest.skipUnless(find_spec("numpy") and find_spec("scipy"), "requires the donor study dependencies")
    def test_audit_rejects_stale_words_and_predictions_before_scoring(self):
        with tempfile.TemporaryDirectory() as folder:
            stage = Path(folder) / "audit"
            shutil.copytree(STUDY.parent / "pi-cold-interventions", stage)
            source = stage / "frozen-interventions.json"
            frozen = source.read_bytes()
            results = stage / "intervention-results.json"
            results.unlink()
            for field in ("words", "natural_h", "forced_y"):
                with self.subTest(field=field):
                    donors = json.loads(frozen)
                    donors["2"][field][0][0] += 1
                    source.write_text(json.dumps(donors))
                    run = subprocess.run([sys.executable, "-O", "interventions.py", "audit"],
                                         cwd=stage, capture_output=True, text=True, timeout=60)
                    self.assertNotEqual(run.returncode, 0)
                    self.assertIn("disagrees with weights-only proposal", run.stderr)
                    self.assertFalse(results.exists())


@unittest.skipUnless(COMPILER and CHAT and MIND, "supply compiler, chat and Mind")
class ModelWord(ManagedChat):
    binary = CHAT

    def test_standalone_vocabulary_cannot_replace_locks_or_research(self):
        self.state.with_name("active").unlink()
        output = self.root / "out"
        genome = output / "job.genome"
        genome.write_bytes(b"days 1\nattempts 0\ncap 40\nshards 1\ndreams 0\nnightwords 0\n")
        for name in ("pi_observations.lock", "pi_deploy.lock", "pi_research.lock", "pi_m5.lock", "research.kb"):
            target = output / name
            target.write_bytes(b"original\n")
            with target.open("rb") as held:
                if sys.platform == "linux":
                    import fcntl
                    fcntl.flock(held, fcntl.LOCK_EX | fcntl.LOCK_NB)
                for alias in (target, "out/./" + name.upper() + "."):
                    with self.subTest(alias=alias):
                        run = subprocess.run([MIND, alias, "half", "nodream", genome], cwd=self.root,
                                             capture_output=True, timeout=30)
                        self.assertIn(b"invalid experiment vocabulary path", run.stdout + run.stderr)
                        self.assertTrue(os.path.samestat(os.fstat(held.fileno()), target.stat()))
                        self.assertEqual(target.read_bytes(), b"original\n")

    def test_trace_and_shard_paths_keep_the_journals_intact(self):
        output = self.root / "out"
        profile = self.state.parent
        genome = output / "job.genome"
        genome.write_bytes(b"days 1\nattempts 0\ncap 40\nshards 1\ndreams 0\nnightwords 0\ntiming 1\n")
        args = [output / "local-vocab.txt", "half", "nodream", genome]
        trace = output / "local.trace"
        subprocess.check_output([MIND, *args, "-", trace], cwd=self.root, timeout=90)
        self.assertEqual(json.loads(trace.read_text().splitlines()[0])["k"], "meta")
        state = output / "mind-state.txt"
        units = output / "units"
        units.write_bytes(b"")
        shard = output / "result.json"
        reply = subprocess.check_output([MIND, "shard", state, units, shard], cwd=self.root, timeout=30)
        self.assertIn(b"shard done", reply)
        self.assertEqual(json.loads(shard.read_bytes())["units"], 0)

        for name in ("demonstrations.txt", "cognition.txt"):
            journal = profile / name
            journal.write_bytes(b"saved evidence\n")
            alias = "out/../.pi-profile/" + name
            for argv, message in (([*args, "-", alias], b"invalid trace path"),
                                  ([journal, *args[1:]], b"invalid experiment vocabulary path"),
                                  ([*args, journal], b"invalid lesson path"),
                                  (["shard", state, units, journal], b"shard failed: invalid file path"),
                                  (["shard", state, alias, shard], b"shard failed: invalid file path"),
                                  (["shard", alias, units, shard], b"shard failed: invalid file path")):
                with self.subTest(argv=argv):
                    result = subprocess.run([MIND, *argv], cwd=self.root, capture_output=True, timeout=30)
                    self.assertIn(message, result.stdout + result.stderr)
                    self.assertEqual(journal.read_bytes(), b"saved evidence\n")

    def test_trace_and_shard_reject_an_existing_alias_of_a_journal(self):
        journal = self.state.with_name("cognition.txt")
        journal.write_bytes(b"saved evidence\n")
        alias = self.root / "out" / "different-name.trace"
        try:
            os.link(journal, alias)
        except OSError as exc:
            self.skipTest(f"Hard links unavailable on this volume ({exc})")
        commands = [([MIND, "trial.txt", "half", "nodream", "-", "-", alias], b"invalid trace path"),
                    ([MIND, "shard", "state", "units", alias], b"shard failed: invalid file path")]
        for cmd, message in commands:
            with self.subTest(cmd=cmd):
                result = subprocess.run(cmd, cwd=self.root, capture_output=True, timeout=30)
                self.assertIn(message, result.stdout + result.stderr)
                self.assertEqual(journal.read_bytes(), b"saved evidence\n")

    def test_shard_state_preserves_solved_calls_and_colour_tables(self):
        # Exercise the production writer and reader in the same source
        # layout as the native driver, without exposing a new CLI command.
        with tempfile.TemporaryDirectory(dir=ROOT / "out") as folder:
            stage = Path(folder)
            native = ROOT / "examples/native"
            for name in ("mindcore.pi", "judge.pi"):
                shutil.copyfile(native / name, stage / name)
            source = (native / "mind.pi").read_text(encoding="utf-8")
            driver = stage / "roundtrip.pi"
            driver.write_text(source.replace("skill main()", "skill original_main()", 1) + """
skill main() -> Any {
  if arg(1) == "inspect" {
    let state = read_mind_state(arg(2))
    return if state == null { "null" } else { json_text(state["solved"]) }
  }
  let life = json_parse(read_file(arg(1)))
  let active = {}
  let counts = {}
  let consts = {}
  for d in mind_domains() {
    let active = put(active,d,all_awake(life["lib"]))
    let counts = put(counts,d,{"len":2})
    let consts = put(consts,d,[3])
  }
  let life = put(put(put(life,"active",active),"counts",counts),"consts",consts)
  let g = put(default_genome(),"analogy",1)
  do write_mind_state(arg(2),g,life)
  let saved = read_mind_state(arg(2))
  for field in ["lib","solved","active","counts","consts"] {
    if saved[field] != life[field] { return field }
  }
  return if saved["g"]["analogy"] == 1 { "ok" } else { "genome" }
}
""", encoding="utf-8")
            binary = stage / ("roundtrip" + MIND.suffix)
            subprocess.check_output([COMPILER, driver, binary], cwd=ROOT, timeout=90)
            data = self.root / "life.json"
            lib = [[["op", "map", [["p", 0], ["p", 1]]], "F,L", "L"]]
            plus = ["op", "+", [["v", "e"], ["q", 1]]]
            solved = [
                ["lists", "add one to each", ["w", 0, [plus, ["v", "x"]]], ""],
                ["grids", "recolour", ["op", "lrule", [["v", "g"], ["q", [[2, 5], [6, 1]]]]], ""],
            ]
            data.write_text(json.dumps(dict(lib=lib, solved=solved)))
            state = self.root / "state.txt"
            reply = subprocess.check_output([binary, data, state], cwd=self.root, timeout=30)
            self.assertEqual(reply.strip(), b"ok")

            def inspect(contents):
                state.write_bytes(contents)
                return json.loads(subprocess.check_output([binary, "inspect", state], cwd=self.root, timeout=30))

            # One whole, well-formed row lost from the end must still be
            # detected. Older states used prefix syntax with library arity.
            header, marker, rows = state.read_bytes().replace(b"\r\n", b"\n").partition(b"--solved--\n")
            self.assertTrue(marker)
            self.assertIsNone(inspect(header.rstrip()+b"junk\n"+marker+rows))
            self.assertIsNone(inspect(header+header.splitlines()[-1]+b"\n"+marker+rows))
            self.assertIsNone(inspect(header+marker+rows.rstrip()+b"junk\n"))
            self.assertIsNone(inspect(header + marker + rows.splitlines(keepends=True)[0]))
            legacy = header.replace(b"state v2", b"state v1") + marker
            call = b"lists|add one to each||w0 + e 1 x"
            self.assertEqual(inspect(legacy + call + b"\n"), solved[:1])
            self.assertIsNone(inspect(legacy + call + b" x\n"))

    def test_two_shards_and_failed_shard_match_sequential_mind(self):
        profile = self.state.parent
        vocab = profile / "pi_vocab.txt"
        lessons = profile / "chat_lessons.txt"
        episodes = profile / "pi_episodes.txt"
        genome = profile / "pi.genome"
        output = self.root / "out"
        report = output / "mind-shard-report.txt"
        # This two-argument word solves a text lesson. Analogy can then
        # transport it to the never-practised list task "three smallest".
        def run(shards, fail=-1):
            vocab.write_bytes(b"I,L L take p0 sort p1\n")
            lessons.write_bytes(b"task text first three := take 3 sort x\n")
            episode = ["taught: first three", ["w", 0, [["q", 3], ["v", "x"]]], "text", 1, 1, 0, 0]
            episodes.write_bytes((json.dumps(episode) + "\n").encode())
            genome.write_text("days 1\nattempts 0\ncap 40\nmaxsize 3\nnightwords 0\nanalogy 1\n"
                              f"shards {shards}\nshardfail {fail}\n")
            report.unlink(missing_ok=True)
            diary = subprocess.check_output([MIND, vocab, "full", "nodream", genome, lessons],
                                            cwd=self.root, text=True, timeout=90)
            return diary, (output / "analogy-report.txt").read_text()

        sequential = run(1)
        self.assertIn("three smallest:", sequential[0])
        self.assertIn("eval lists: transported 1 of", sequential[1])
        parallel = run(2)
        self.assertTrue(report.is_file(), "Two-shard evaluation unexpectedly fell back to sequential")
        self.assertIn("shards 2", report.read_text())
        self.assertEqual(parallel, sequential)
        # A failed worker produces no fresh report. Its previous result
        # must not prevent the all-or-nothing sequential fallback.
        self.assertGreater((output / "mind-shard-0.json").stat().st_size, 0)
        self.assertEqual(run(2, fail=0), sequential)
        self.assertFalse(report.exists())

    def wake(self, day, settings="attempts 0\ncap 40", trace=None, lessons="-"):
        from test_profile_checkpoint import native_value

        profile = self.state.parent
        genome = profile / "pi.genome"
        with self.store.session():
            genome.write_bytes((f"days 1\n{settings}\nshards 1\ndreams 0\nnightwords 0\n").encode())
            command = [MIND, profile / "pi_vocab.txt", "full", "nodream", genome, lessons]
            if trace is not None:
                command.append(trace)
            subprocess.check_output(command, cwd=self.root, timeout=90)
            saved = native_value((profile / "pi_mind.state").read_text())
            self.assertEqual((saved["day"], saved["phase"]), (day, "day"))
            return saved["state"]

    def test_local_growth_past_exchange_limit_survives_restart(self):
        # A new Heed word can cross the projection limit mid-session.
        # Its host address must survive even with an old export on disk.
        vocab = self.state.with_name("pi_vocab.txt")
        projection = self.state.with_name("pi_host.words")
        with self.store.session():
            vocab.write_bytes("\n".join(f"I I + p0 {50000+i}" for i in range(128)).encode())
        initial = self.wake(2)
        exported = projection.read_bytes()
        grown = self.wake(3, lessons=STUDY / "heed-lessons.txt")
        self.assertEqual(grown["lib"][:128], initial["lib"])
        self.assertEqual(len(grown["lib"]), 129)
        self.assertEqual(grown["active"]["lists"], [0] * 129)
        self.assertIn("129 saved words from Mind", self.chat("What skills can you reuse?")[0])
        settings = "rot 1\nattempts 6\nmaxsize 3\ncap 10000\nfallback 0"
        resumed = self.wake(4, settings)
        self.assertEqual(resumed["lib"], grown["lib"])
        self.assertEqual(resumed["episodes"].get("add one to each"), ["w", 128, [["v", "x"]]])
        self.assertEqual(resumed["active"]["lists"], [0] * 128 + [1])
        self.assertEqual(projection.read_bytes(), exported)

    def test_regular_practice_recovers_only_the_useful_dormant_words(self):
        # The sixth and seventh list tasks need larger primitive expressions
        # than the three-node limit permits. One word can increment. Two
        # compose to square via an offset. The unrelated +57 stays dormant.
        self.chat("Checkpoint Pi")
        settings = "rot 1\nattempts 7\nmaxsize 3\ncap 10000\nfallback 0"
        with self.store.session():
            self.state.with_name("pi_vocab.txt").write_bytes(
                b"L L map + e 57 p0\nL L map + e 91 p0\n"
                b"L L map + e 1 p0\nL L map * - e 91 - e 91 p0")
        self.assertEqual(self.wake(2)["active"]["lists"], [0, 0, 0, 0])
        trace = self.root / "out" / "practice.jsonl"
        practice = self.wake(3, settings, trace)
        rows = [json.loads(line) for line in trace.read_text().splitlines()]
        recalls = [(r["domain"], r["task"], r["words"]) for r in rows if r["k"] == "recall"]
        self.assertEqual(recalls, [("lists", "add one to each", [2]), ("lists", "square each", [1, 3])])
        for saved in (practice, self.wake(4)):
            self.assertEqual(saved["tried"]["lists"], 7)
            self.assertEqual(saved["episodes"].get("add one to each"), ["w", 2, [["v", "x"]]])
            self.assertEqual(saved["episodes"].get("square each"), ["w", 3, [["w", 1, [["v", "x"]]]]])
            self.assertEqual(saved["active"]["lists"], [0, 1, 1, 1])
        self.chat("Rollback Pi")
        control = self.wake(2, settings)
        self.assertEqual(control["tried"]["lists"], 7)
        self.assertNotIn("add one to each", control["episodes"])
        self.assertNotIn("square each", control["episodes"])

    def build_driver(self):
        # Same relative imports as examples/native, with no production job.
        folder = tempfile.TemporaryDirectory(dir=ROOT / "out")
        self.addCleanup(folder.cleanup)
        stage = Path(folder.name)
        shutil.copyfile(ROOT / "examples/native/mindcore.pi", stage / "mindcore.pi")
        shutil.copyfile(STUDY / "mind-reuse.pi", stage / "reuse.pi")
        driver = stage / ("reuse" + MIND.suffix)
        subprocess.check_output([COMPILER, stage / "reuse.pi", driver], cwd=ROOT, timeout=90)
        return stage, driver

    def test_round7_replays_the_saved_next_number_study_without_the_model(self):
        stage, driver = self.build_driver()
        output = stage / "round7"
        subprocess.check_output([sys.executable, "-S", "-O", ROUND7 / "r7_minduse.py",
                                 "--binary", driver, output], cwd=self.root, timeout=120)
        rows = json.loads((output / "results.json").read_bytes())
        measured = json.loads((ROUND7 / "r7_minduse_out/results.json").read_bytes())
        self.assertEqual(len(rows), 25)
        self.assertEqual([(row["task"], row["arm"], row["audit_correct"]) for row in rows],
                         [(row["task"], row["arm"], row["audit_correct"]) for row in measured])
        domain = json.loads((output / "domain.json").read_bytes())
        self.assertEqual(domain, [list(range(i, i + 4)) for i in range(62)])
        for row in rows:
            self.assertEqual(row["audit_size"], 34)

    def test_verified_composition_survives_restart_and_respects_rollback(self):
        stage, driver = self.build_driver()
        research = runpy.run_path(str(STUDY / "run.py"))
        record = json.loads((STUDY / "frozen-words.json").read_text())
        words = research["verified_words"](record, research["COMMITMENT"].read_bytes())
        call = research["invoke"]
        predict = research["predictions"]
        examples = STUDY / "measured/increment-examples.json"
        domain = list(itertools.product(range(11), repeat=3))
        truth = [research["law"](xs) for xs in domain]
        self.chat("Body episode 1 0 1", "Checkpoint Pi")
        body = self.state.read_bytes()
        profile = self.state.parent
        vocab = profile / "pi_vocab.txt"
        checkpoint = profile / "pi_mind.state"
        genome = profile / "pi.genome"

        # Run the decoy in an isolated profile and restore the empty vocabulary
        # before the real test. Both branches must use the saved activation state.
        for decoy in (True, False):
            word = stage / "word.txt"
            word.write_bytes(research["prefix_word"](words, decoy=decoy).encode())
            trial = stage / "pair.txt"
            call(driver, "prepare", STUDY / "heed-lessons.txt", word, trial)
            answers = predict(driver, trial, ["w", 1, [["v", "x"]]], 11, stage)
            self.assertEqual(answers == truth, not decoy)
            self.assertFalse(vocab.exists())
            with self.store.session():
                vocab.write_bytes(trial.read_bytes())
            saved = self.wake(2)
            self.assertEqual(saved["active"]["lists"], [0, 0])
            if decoy:
                tree, _, recalled = json.loads(call(driver, "recall", checkpoint, examples))
                self.assertIsNone(tree)
                self.assertEqual(recalled, [])
                self.chat("Rollback Pi")
                self.assertFalse(checkpoint.exists())

        saved = self.wake(3)
        self.assertEqual(saved["active"]["lists"], [0, 0])
        self.assertEqual(len(saved["lib"]), 2)
        self.assertEqual(vocab.read_bytes(), trial.read_bytes())

        # Test the same budget without recall. Neither individual word
        # suffices. The positive case receives no activation flags.
        with self.store.session():
            before = checkpoint.read_bytes()
            for flags in (("off", "off"), ("on", "off"), ("off", "on")):
                self.assertIsNone(json.loads(call(driver, "search", vocab, examples, *flags))[0])

            # A proposed use must survive validation on independent inputs.
            train, held = json.loads(examples.read_text())
            self.assertEqual((len(train), len(held)), (16, 12))
            self.assertEqual(len({tuple(x) for x, _ in train + held}), 28)
            changed = [[held[0][0], held[0][1] + 1], *held[1:]]
            for validation in (changed, [], train[:12]):
                correction = stage / "changed.json"
                correction.write_text(json.dumps([train, validation]))
                tree, _, recalled = json.loads(call(driver, "recall", checkpoint, correction))
                self.assertIsNone(tree)
                self.assertEqual(recalled, [])

            # An unrelated task that the base language solves stays independent.
            other = STUDY / "measured/unrelated-examples.json"
            tree, _, recalled = json.loads(call(driver, "recall", checkpoint, other))
            self.assertIsNotNone(tree)
            self.assertEqual(recalled, [])

            tree, effort, recalled = json.loads(call(driver, "recall", checkpoint, examples))
            self.assertEqual(tree, ["w", 1, [["w", 0, [["v", "x"]]]]])
            self.assertEqual(sorted(recalled), [0, 1])
            self.assertLessEqual(effort, 20000)
            actual = predict(driver, vocab, tree, 10, stage)
            expected = [research["task_answer"]("increment", xs)
                        for xs in itertools.product(range(10), repeat=3)]
            self.assertEqual(actual, expected)
            self.assertEqual(checkpoint.read_bytes(), before)
        self.chat("Rollback Pi")
        self.assertEqual(self.state.read_bytes(), body)
        self.assertFalse(vocab.exists())
        self.assertFalse(checkpoint.exists())
        self.assertFalse(genome.exists())


if __name__ == "__main__":
    unittest.main(verbosity=2)
