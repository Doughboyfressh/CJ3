"""Native experiment controls share evidence checks without learning audit labels."""
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]
STUDY = ROOT / "research/eating/pi-mind-reuse"
PIC = Path(sys.argv.pop(1)).resolve() if __name__ == "__main__" and len(sys.argv) > 1 else None
SHORT = b"days 1\nattempts 2\ncap 40\nmaxsize 4\nnightwords 0\ndreams 0\nshards 1\n"


@unittest.skipUnless(PIC, "supply the native compiler")
class ExperimentUnity(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        folder = tempfile.TemporaryDirectory(dir=ROOT / "out")
        cls.addClassCleanup(folder.cleanup)
        stage = Path(folder.name)
        native = ROOT / "examples/native"
        shutil.copyfile(native / "mindcore.pi", stage / "mindcore.pi")
        shutil.copyfile(STUDY / "mind-reuse.pi", stage / "reuse.pi")
        (stage / "batch.pi").write_text(
            'import "../../src/pi/populationgenomes.pi"\n'
            'skill main() -> Any { return json_text(population_indices()) }\n')
        cls.workers = {}
        for src in (native / "frontier.pi", native / "population.pi", stage / "reuse.pi", stage / "batch.pi"):
            target = stage / (src.stem + PIC.suffix)
            subprocess.check_output([PIC, src, target], cwd=ROOT, timeout=120)
            cls.workers[src.stem] = target

    def setUp(self):
        tmp = tempfile.TemporaryDirectory(dir=ROOT / "out")
        self.addCleanup(tmp.cleanup)
        self.home = Path(tmp.name)
        self.profile = self.home / ".pi-profile"
        self.profile.mkdir()
        (self.profile / "active").write_bytes(b"1\n")
        for arm in ("single", "control", "lp"):
            (self.home / "out/frontier" / arm).mkdir(parents=True)
        self.genome = self.profile / "pi.genome"
        self.genome.write_bytes(SHORT)
        self.locked = self.home / "locked.txt"

    def invoke(self, worker, *args):
        return subprocess.check_output([self.workers[worker], *map(str, args)], cwd=self.home,
                                       text=True, timeout=60).strip()

    def test_golden_trial_cannot_read_or_write_the_callers_memory(self):
        scripts = self.home / "tools"
        scripts.mkdir()
        runner = scripts / "run_golden.py"
        shutil.copyfile(ROOT / "tools" / runner.name, runner)
        golden = self.home / "examples/native/golden"
        golden.mkdir(parents=True)
        personal = self.profile / "pi_episodes.txt"
        legacy = self.home / "out/pi_episodes.txt"
        expected = golden / "mind.out"
        for path in (personal, legacy, expected):
            path.write_bytes(b"private")
        (golden / "mind.in").write_bytes(b"fresh\n")
        code = self.home / "probe.pi"
        code.write_text(
            'import "../../src/pi/chatprofile.pi"\n'
            'skill main() -> Any {\n'
            '  let path = chat_data("pi_episodes.txt")\n'
            '  if profile_active() or read_file(path) != null { return "inherited memory" }\n'
            '  if read_file("examples/native/golden/mind.out") != null { return "seen target" }\n'
            '  do write_file(path,input())\n'
            '  return read_file(path)\n'
            '}\n')
        target = self.home / "out" / ("t_mind" + PIC.suffix)
        subprocess.check_output([PIC, code, target], cwd=ROOT, timeout=60)
        for _ in range(2):
            reply = subprocess.check_output([sys.executable, runner, "mind"], cwd=self.home,
                                            text=True, timeout=60)
            self.assertEqual(reply.strip(), "fresh")
            self.assertFalse(list((self.home / "out").glob("golden-*")))
            for path in (personal, legacy, expected):
                self.assertEqual(path.read_bytes(), b"private")

    def test_population_uses_distinct_policies_from_one_profile(self):
        self.genome.unlink()
        default = json.loads(self.invoke("batch"))
        self.assertEqual([row[1] for row in default], ["0", "3", "5", "6"])
        self.assertEqual(len({row[2] for row in default}), 1)
        self.assertIn("8 genomes", self.invoke("population", "list"))
        self.genome.write_bytes(SHORT)
        self.assertIn("baseline changed", self.invoke("population", *default[0]))
        # Standalone controls remain available for paired measurements.
        scores = []
        for i in range(3):
            answer = self.invoke("population", "val", i)
            scores.append(answer.split(" solved=")[1].splitlines()[0])
        self.assertEqual(len(set(scores)), 1)
        self.assertIn(scores[0], self.invoke("population", *json.loads(self.invoke("batch"))[0]))
        self.genome.write_bytes(SHORT.replace(b"nightwords 0", b"nightwords 5") + b"monotropic 0\n")
        self.assertEqual([row[1] for row in json.loads(self.invoke("batch"))], ["0", "6", "7"])
        self.assertIn("Invalid population index", self.invoke("population", "val", 8))

    def test_independent_trials_leave_live_timing_log_intact(self):
        settings = SHORT + b"timing 1\n"
        self.genome.write_bytes(settings)
        log = self.home / "out/mind-timing.txt"
        log.write_bytes(b"live timing\n")
        self.assertIn(" solved=", self.invoke("population", "val", 0))
        self.assertEqual(log.read_bytes(), b"live timing\n")
        self.locked.write_text("task numbers synthetic := n\n")
        self.assertIn("Frontier score recorded", self.invoke("frontier", "single", self.locked, 1))
        self.assertEqual(log.read_bytes(), b"live timing\n")
        self.assertEqual(self.genome.read_bytes(), settings)

    def test_invalid_settings_never_start_trials_or_publish_scores(self):
        self.locked.write_text("task numbers first := n\n")
        for bad in (b"days 0", b"days\t1", b"days 1 incomplete"):
            self.genome.write_bytes(SHORT.replace(b"days 1", bad))
            self.assertEqual(self.invoke("batch"), "null")
            for worker, args in (("population", ("list",)), ("frontier", (self.locked, 1)),
                                 ("frontier", ("single", self.locked, 1))):
                with self.subTest(bad=bad, worker=worker, args=args):
                    self.assertIn("invalid profile genome", self.invoke(worker, *args).lower())
        self.genome.write_bytes(SHORT)
        self.assertIn("Invalid frontier duration", self.invoke("frontier", self.locked, 0))
        self.assertFalse(list(self.profile.glob("pi_trace*")))
        self.assertFalse((self.profile / "pi_locked.txt").exists())

    def test_invalid_suites_cannot_change_the_denominator_or_receive_a_verdict(self):
        for source in ("task numbers undefined := // n 0\n",
                       "task numbers good := n\ntask lists repeated := sum x\ntask lists repeated := len x\n"):
            self.locked.write_text(source)
            for args in ((self.locked, 1), ("single", self.locked, 1)):
                with self.subTest(source=source, args=args):
                    report = self.invoke("frontier", *args)
                    self.assertIn("No deployment verdict", report)
                    self.assertNotIn("LOCKED VERDICT", report)
                    self.assertNotIn("  LOCKED (", report)
        self.assertFalse((self.profile / "pi_locked.txt").exists())

    def test_held_out_labels_never_enter_a_trial_or_overwrite_an_earlier_trial(self):
        trace = lambda i: self.profile / f"pi_trace_{i}.trace"
        self.locked.write_text("task time audit-only := head x\n")
        report = self.invoke("frontier", "single", self.locked, 1)
        self.assertIn("Frontier score recorded", report)
        self.assertNotIn("audit-only", report)
        self.assertNotIn("audit-only", self.invoke("frontier", "check", self.locked))
        original = [trace(i).read_bytes() for i in (1, 2)]
        self.assertTrue(all(b"audit-only" not in trial for trial in original))
        (self.profile / "pi_trace_seq.txt").write_bytes(b"0")
        self.locked.write_text("task time second-label := last x\n")
        self.assertIn("Frontier score recorded", self.invoke("frontier", "single", self.locked, 1))
        self.assertEqual([trace(i).read_bytes() for i in (1, 2)], original)
        self.assertEqual([trace(i).read_bytes() for i in (3, 4)], original)
        self.assertEqual(self.genome.read_bytes(), SHORT)
        self.assertFalse((self.profile / "pi_vocab.txt").exists())

    def test_paired_search_requires_independent_validation_even_without_recall(self):
        path = self.home / "lesson.json"
        lib = STUDY / "measured/library-true.txt"
        train = [[[1, 2], 3], [[2, 3], 5]]
        held = [[[4, 5], 9]]
        for lesson in ([train, []], [train, train], [train, held, held]):
            path.write_text(json.dumps(lesson))
            self.assertEqual(json.loads(self.invoke("reuse", "search", lib, path, "off", "off")),
                             [None, 0, None])
        path.write_text(json.dumps([train, held]))
        answer = json.loads(self.invoke("reuse", "search", lib, path, "off", "off"))
        self.assertEqual(answer[2], "sum(x)")

    def test_donor_and_audit_programs_cannot_borrow_missing_addresses(self):
        source = self.home / "donor.txt"
        saved = self.home / "pair.txt"
        saved.write_bytes(b"unchanged")
        for invalid in ("L I last p0 trailing", "L I w0 p0", "L L last p0"):
            source.write_text(invalid)
            self.assertIn("invalid imported word",
                          self.invoke("reuse", "prepare", STUDY / "heed-lessons.txt", source, saved))
            self.assertEqual(saved.read_bytes(), b"unchanged")
        lib = STUDY / "measured/library-true.txt"
        tree = self.home / "tree.json"
        tree.write_text(json.dumps(["w", 2, [["v", "x"]]]))
        self.assertIn("invalid evaluation program", self.invoke("reuse", "evaluate", lib, tree, 2))
        tree.write_text(json.dumps(["w", 0, [["v", "x"]]]))
        inputs = self.home / "inputs.json"
        inputs.write_text("[[[1, 2], 3]]")
        self.assertIn("invalid audit inputs", self.invoke("reuse", "evaluate-inputs", lib, tree, inputs))
        inputs.write_text("[[1, 2]]")
        self.assertEqual(self.invoke("reuse", "evaluate-inputs", lib, tree, inputs), "[2,3]\ndone")


if __name__ == "__main__":
    unittest.main(verbosity=2)
