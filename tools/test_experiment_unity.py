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
class HeedService(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        folder = tempfile.TemporaryDirectory()
        cls.addClassCleanup(folder.cleanup)
        cls.worker = Path(folder.name) / ("heedsvc" + PIC.suffix)
        subprocess.check_output([PIC, "examples/native/heedsvc.pi", cls.worker], cwd=ROOT, timeout=120)

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.home = Path(folder.name)
        (self.home / "out").mkdir()
        self.paths = ["out/m5-" + name for name in ("heed.txt", "tongue.txt", "ctx.json", "lib.txt", "out.json")]
        heed, self.tongue, self.ctx, self.lib, self.output = [self.home / name for name in self.paths]
        # md_m5_lessons and a real episode in the driver's wire format.
        heed.write_bytes(b"heed1 sumsq sum 1,2,3 14\nheed1 sumsq sum 4 16\nheed1 sumsq sum 0 0\n"
                         b"heed1 sumsq sum 2,3 13\nheed1 sumsq sum 1 1\nheed1 sumsq sum 5 25\n")
        self.pair = [["count"], ["op", "len", [["v", "x"]]]]
        self.tongue.write_text(json.dumps(self.pair) + "\n")
        self.context = {"genome": "days 1\nattempts 1\ncap 5000", "tried": {"x^2": 1}, "domain": "lists"}
        self.ctx.write_text(json.dumps(self.context, separators=(",", ":")))
        self.lib.write_bytes(b"")
        self.output.write_bytes(b"previous")

    def invoke(self, paths=None, **options):
        return subprocess.run([self.worker, *(paths or self.paths)], cwd=self.home,
                              capture_output=True, text=True, timeout=60, **options)

    def rejected(self, paths=None, **options):
        response = self.invoke(paths, **options)
        self.assertNotEqual(response.returncode, 0, response.stdout)
        self.assertNotIn("heedsvc packages", response.stdout)
        self.assertEqual(self.output.read_bytes(), b"previous")

    def test_packages_round_trip_new_and_legacy_driver_contexts(self):
        response = self.invoke()
        self.assertEqual(response.returncode, 0, response.stdout + response.stderr)
        self.assertIn("heedsvc packages 1 skipped 0", response.stdout)
        output = json.loads(self.output.read_bytes())
        self.assertEqual(output["packages"][0][0], "L L map * e e p0")
        self.assertEqual(output["rules"], [self.pair])
        self.ctx.write_bytes(self.ctx.read_bytes().replace(b"\\n", b"\n"))
        self.assertEqual(self.invoke().returncode, 0)
        self.assertEqual(json.loads(self.output.read_bytes()), output)
        self.assertEqual(self.invoke(["-", "-", *self.paths[2:]]).returncode, 0)
        self.assertEqual(json.loads(self.output.read_bytes()), {"packages": [], "rules": [], "skipped": 0})

    def test_driver_admits_the_same_word_and_rules_in_both_modes(self):
        shutil.copy2(self.worker, self.home / "out" / self.worker.name)
        with tempfile.TemporaryDirectory(dir=ROOT / "out") as folder:
            source = Path(folder) / "night.pi"
            driver = source.with_suffix(PIC.suffix)
            source.write_text('''import "../../src/pi/minddriver.pi"
skill main() -> Any {
  do sys_boot()
  let g = default_genome()
  if md_seed(genome_text(g)) != 0 { do fail("seed failed") }
  let st = md_build_state(g,all_tasks(false))
  let st = md_set_induction(st,read_file("out/m5-heed.txt"),arg(1))
  let st = put(st,"episodes",{"count":["op","len",[["v","x"]]]})
  let held = null
  if arg(2) == "busy" {
    let held = rt_deploy_lock("out/pi_m5.lock")
    if held == null { do fail("could not hold the service lock") }
  }
  let r = md_induction_night(put(st,"task_tried",{"x^2":1}),g)
  if held != null { do rt_deploy_unlock(held) }
  if arg(1) == "service" or arg(1) == "service-noadmit" {
    let check = rt_deploy_lock("out/pi_m5.lock")
    if check == null { do fail("service lock leaked") }
    do rt_deploy_unlock(check)
  }
  return json_record_text([r[1][0],save_lib(r[0]["lib"]),r[0]["tongue_rules"]])
}
''')
            subprocess.check_output([PIC, source, driver], cwd=ROOT, timeout=120)

            def run(mode, *args):
                return json.loads(subprocess.check_output([driver, mode, *args], cwd=self.home, timeout=60))

            direct = run("inproc")
            self.assertIsNone(run("off")[0])
            self.assertFalse((self.home / "out/pi_m5.lock").exists())
            self.assertEqual(run("inproc", "busy"), direct)
            before = [(self.home / name).read_bytes() for name in self.paths]
            for mode in ("service", "service-noadmit"):
                self.assertIn("service busy", run(mode, "busy")[0])
                self.assertEqual([(self.home / name).read_bytes() for name in self.paths], before)
            self.assertIn("packages 1 admitted 0", run("service-noadmit")[0])
            service = run("service")
            self.assertIn("packages 1 admitted 1", service[0])
            self.assertEqual(service[1:], direct[1:])
            self.assertIn("count", service[2])
            self.assertEqual(json.loads(self.ctx.read_bytes())["tried"], {"x^2": 1})
            saved = self.output.read_bytes()
            self.tongue.unlink()
            self.tongue.mkdir()
            self.assertIn("could not publish service inputs", run("service")[0])
            self.assertEqual(self.output.read_bytes(), saved)

    def test_invalid_context_and_torn_tongue_record_do_not_publish(self):
        valid = self.ctx.read_bytes()
        for damaged in (valid + b" extra", valid[:-1], b'{"genome":"days 1","genome":"days 2"}',
                        b'{"genome":"days bogus"}', b'{"genome":"days 1","domain":"unknown"}',
                        b'{"genome":"days 1","tried":[]}', b'{"genome":"days 1","tried":{"x":-2}}',
                        b'{"genome":"days 1","domain":null}', b'{"genome":"days 1","tried":{"x\ny":1}}'):
            with self.subTest(context=damaged):
                self.ctx.write_bytes(damaged)
                self.rejected()
        self.ctx.write_bytes(valid)
        self.tongue.write_bytes(self.tongue.read_bytes().rstrip() + b" extra")
        self.rejected()

    def test_inputs_and_output_cannot_redirect_memory_or_replace_a_snapshot(self):
        for index, name in enumerate((".pi-profile/chat_lessons.txt", "out/demonstrations.txt",
                                      "out/cognition.txt", ".pi-checkpoints/HEAD", "out/research.kb")):
            target = self.home / name
            target.parent.mkdir(exist_ok=True)
            target.write_bytes((self.home / self.paths[index]).read_bytes())
            before = target.read_bytes()
            paths = self.paths.copy()
            paths[index] = name
            with self.subTest(path=name):
                self.rejected(paths)
                self.assertEqual(target.read_bytes(), before)
        self.rejected([*self.paths[:-1], self.lib])
        self.assertEqual(self.lib.read_bytes(), b"")
        self.rejected([*self.paths[:-1], "out/pi_m5.lock"])
        self.assertFalse((self.home / "out/pi_m5.lock").exists())

    @unittest.skipUnless(sys.platform == "linux", "requires Linux file size limits")
    def test_partial_result_cannot_replace_the_last_complete_job(self):
        import resource
        import signal

        def short_write():
            signal.signal(signal.SIGXFSZ, signal.SIG_IGN)
            resource.setrlimit(resource.RLIMIT_FSIZE, (3, 3))

        self.rejected(preexec_fn=short_write)


@unittest.skipUnless(PIC, "supply the native compiler")
class ExplicitMemory(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        folder = tempfile.TemporaryDirectory()
        cls.addClassCleanup(folder.cleanup)
        cls.workers = {}
        for name in ("agent", "heed", "chat"):
            binary = Path(folder.name) / (name + PIC.suffix)
            subprocess.check_output([PIC, f"examples/native/{name}.pi", binary], cwd=ROOT, timeout=120)
            cls.workers[name] = binary

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.home = Path(folder.name)
        self.profile = self.home / ".pi-profile"
        self.profile.mkdir()
        (self.profile / "active").write_bytes(b"1\n")
        (self.home / "out").mkdir()
        (self.home / ".pi-checkpoints").mkdir()

    def invoke(self, name, *args, text=""):
        return subprocess.check_output([self.workers[name], *args], input=text, cwd=self.home,
                                       encoding="utf-8", timeout=30).strip()

    def reject(self, path):
        self.assertEqual(self.invoke("agent", path, text="Tom is Bob's parent.\n"),
                         "Choose a separate memory file.")
        for name in ("heed", "chat"):
            self.assertEqual(self.invoke(name, "memory", path, "teach", "sum of ravels", "2,3", "10"),
                             "Choose a separate memory file.")

    def test_custom_files_and_shared_lessons_still_work(self):
        self.invoke("agent", "out/facts", text="Tom is Bob's parent.\nBob is Ann's parent.\n")
        result = self.invoke("agent", self.home / "out/facts", text="Who is Ann's grandparent?\n")
        self.assertIn("Tom is Ann's grandparent.", result)
        for relative in ("out/custom lessons", ".pi-profile/chat_lessons.txt"):
            self.invoke("heed", "memory", relative, "teach", "sum of ravels", "2,3", "10")
            self.invoke("chat", "memory", self.home / relative, "teach", "product of ravels", "2,3", "24")
            self.assertEqual(self.invoke("heed", "memory", relative, "use", "product of ravels", "3,5,7"), "840")
        self.assertEqual(self.invoke("agent", self.profile / "chat_lessons.txt"), "Choose a separate memory file.")
        trace = self.home / "out/lamp.obs"
        trace.write_bytes(b"events on\n0\n1 on\n1 on on\n")
        self.assertIn("plan on", self.invoke("heed", "states-plan", trace, "1"))

    def test_explicit_paths_cannot_redirect_profile_or_journal_access(self):
        for path in ("out/demonstrations.txt", "out/cognition.txt", ".pi-profile/chat_facts.txt",
                     ".pi-profile/active", ".pi-checkpoints/HEAD"):
            target = self.home / path
            if not target.exists():
                target.write_bytes(b"")
            original = target.read_bytes()
            self.reject(path)
            self.reject(target)
            self.assertEqual(target.read_bytes(), original)
        for path in (r"out\COGNITION.txt", "./out/../.pi-profile/chat_language.txt",
                     "./.pi-checkpoints/SESSION", "out/./demonstrations.txt"):
            self.reject(path)
        for mode in ("grid", "order", "review", "states", "states-refine", "states-plan", "states-check"):
            self.assertEqual(self.invoke("heed", mode, "out/cognition.txt", "use", "pivot", "1,2"),
                             "Choose a separate memory file.")
        self.assertFalse((self.home / ".pi-checkpoints/SESSION").exists())

    def test_links_do_not_grant_an_alternate_memory_name(self):
        journal = self.profile / "demonstrations.txt"
        journal.write_bytes(b"")
        alias = self.home / "independent"
        alias.hardlink_to(journal)
        self.reject(alias)
        alias.unlink()
        try:
            alias.symlink_to(journal)
            (self.home / "folder").symlink_to(self.profile, target_is_directory=True)
            (self.profile / "chat_lessons.txt").symlink_to(journal)
        except OSError as exc:
            self.skipTest(f"symbolic links unavailable: {exc}")
        self.reject(alias)
        self.reject("folder/other.txt")
        self.reject(self.profile / "chat_lessons.txt")
        self.assertEqual(journal.read_bytes(), b"")
        self.assertFalse((self.profile / "other.txt").exists())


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
