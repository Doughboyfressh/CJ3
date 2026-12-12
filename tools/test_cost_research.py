"""Native meter research with isolated profiles and public chat commands."""
from itertools import product
import hashlib
import json
import struct
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from threading import Timer
import unittest

CHAT = Path(sys.argv.pop(1)).resolve()
CHECK = Path(sys.argv.pop(1)).resolve()
BENCHES = Path(__file__).resolve().parents[1]/"examples/native/benches"


class CostResearch(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.profile = self.root/".pi-profile"
        self.profile.mkdir()
        (self.profile/"active").write_text("1\n")
        self.tables = self.root/"examples/native/benches"
        shutil.copytree(BENCHES,self.tables)
        self.record = self.profile/"cost_cargo-lift.state"
        self.meter = self.tables/"cargo-lift.meter"
        self.probes = self.profile/"probes_cargo-lift.txt"
        self.goal = "Please raise the platform | minimize joules | 2 steps"
        self.query = "Predict cost for cargo lift | prime lift"

    def chat(self,*lines):
        result = subprocess.run([CHAT],input="\n".join(lines)+"\n",text=True,
                                cwd=self.root,capture_output=True,timeout=60,check=True)
        return result.stdout.removesuffix("Goodbye. I know 0 facts.\n")

    def search(self,device="cargo-lift",mode="fast",cap=8192):
        result = subprocess.run([CHECK,"costs",device,mode,str(cap)],text=True,
                                cwd=self.root,capture_output=True,timeout=60,check=True)
        return json.loads(result.stdout)

    def test_learns_a_hidden_state_and_uses_it_for_an_unseen_plan(self):
        settings = {line.split(" ",1)[1] for line in self.meter.read_text().splitlines()[1:]}
        self.assertNotIn("prime lift",settings)
        r = self.chat(self.goal,"Why?")
        self.assertIn("Predicted [53], measured 146.",r)
        self.assertIn("max(acc, e)",r)
        self.assertIn("plan prime lift\n",r)
        self.assertIn("4 + 13 = 17 joules.",r)
        self.assertIn("outcome at reset then prime lift was 1",r)
        self.assertIn("1 prime lift",self.probes.read_text().splitlines())
        saved = [p.read_bytes() for p in (self.record,self.probes)]
        r = self.chat("Imagine: "+self.goal,self.query,
                      "Predict cost for cargo lift | lift prime",
                      "Predict cost for cargo lift | prime lift boost","Why?")
        self.assertIn("plan prime lift\n",r)
        self.assertIn("Estimated cost 17 joules.",r)
        self.assertIn("Estimated cost 22 joules.",r)
        self.assertIn("4 + 13 + 40 = 57 joules.",r)
        self.assertNotIn("Measured",r)
        self.assertEqual(saved,[p.read_bytes() for p in (self.record,self.probes)])
        self.assertFalse((self.profile/"demonstrations.txt").exists())

    def test_complete_reference_search_same_trials_and_no_hidden_answers(self):
        for device in ("cargo-lift","pump"):
            fast = self.search(device)
            self.assertEqual(fast,self.search(device,"reference"))
            self.assertLessEqual(fast["record"]["tried"],8192)
            self.assertLessEqual(len(fast["samples"]),12)
        self.assertFalse(self.record.exists())
        run = self.search()
        record = run["record"]
        self.assertEqual(record["checks"],[s[0] for s in run["samples"][-2:]])
        self.assertEqual(len(set(record["observed"])),len(run["samples"]))
        for _,predictions,y in run["samples"][-2:]:
            self.assertEqual(predictions,[y])
        self.assertLess(record["kept"],record["tried"])
        self.assertIsNone(self.search(mode="stateless")["record"]["tree"])
        self.assertIsNone(self.search(cap=record["tried"]-1)["record"]["tree"])
        self.assertEqual(self.search(cap=record["tried"]),run)
        self.assertIsNone(self.search(cap=1)["record"]["tree"])

    def test_stalled_device_reopens_with_a_newly_learned_primitive(self):
        r = self.chat("Study costs for pump")
        self.assertIn("Separate 3 programs",r)
        self.assertIn("No supported cost program",r)
        self.assertIn("Verified the cost program",self.chat("Study costs for cargo lift"))
        result = self.chat("Research costs")
        self.assertIn("Cost research on pump",result)
        self.assertIn("Trying verified programs from cargo-lift",result)
        self.assertIn("two fresh challenges",result)
        self.assertIn("Estimated cost 229 tokens.",self.chat("Predict cost for pump | halt coast run halt run"))
        # The entire imported expression was reverified locally on the new
        # device. Its execution does not require the old device at runtime.
        self.meter.unlink()
        self.assertIn("Estimated cost 229 tokens.",self.chat("Imagine: Predict cost for pump | halt coast run halt run"))
        self.assertIn("Cost research on pump",self.chat("What did you learn?"))

    def test_unread_counterexample_changes_neither_search_nor_predictions_until_challenged(self):
        expected = self.search()
        self.assertNotIn("lift boost boost",expected["record"]["observed"])
        self.meter.write_text(self.meter.read_text().replace("111 lift boost boost","999 lift boost boost"))
        changed = self.search()
        self.assertEqual(changed["samples"],expected["samples"])
        self.assertEqual(changed["formula"],expected["formula"])
        self.assertIn("Estimated cost 111",self.chat("Predict cost for cargo lift | lift boost boost"))
        r = self.chat("Study costs for cargo lift")
        self.assertIn("Predicted 111, measured 999.",r)
        self.assertIn("withdrew",r)
        self.assertIn("need a verified",self.chat("Imagine: "+self.goal))
        self.assertFalse(self.probes.exists())

    def test_simulation_is_read_only_and_rejects_stale_sources_and_corrupt_state(self):
        r = self.chat("Imagine: "+self.goal,"Imagine: "+self.query)
        self.assertNotIn("Measured",r)
        self.assertFalse(self.record.exists())
        self.assertFalse(self.probes.exists())
        self.chat(self.query)
        previous = self.record.read_bytes()
        for path in (self.meter,self.tables/"cargo-lift.bench"):
            old = path.read_bytes()
            path.write_bytes(old+b"\n")
            self.assertIn("need a verified",self.chat("Imagine: "+self.goal))
            self.assertEqual(self.record.read_bytes(),previous)
            path.write_bytes(old)
        self.assertIn("need a recorded outcome",self.chat("Imagine: "+self.goal))
        self.assertFalse(self.probes.exists())
        self.record.write_bytes(previous[:-3])
        self.assertIn("could not verify",self.chat(self.goal))
        self.assertFalse(self.probes.exists())

    def test_memory_transfer_refits_time_and_schedules_after_restart(self):
        request = "Schedule jobs workshop | pack dry cut pack dry"
        self.assertIn("Study costs for workshop first", self.chat(request))
        self.assertIn("No supported", self.chat("Study costs for bindery"))
        self.assertIn("17*change(1)", self.chat("Study costs for motor"))
        self.assertIn("No supported", self.chat("Study costs for workshop"))
        self.assertIn("6*change(1) + 2*past(2)", self.chat("Study costs for bindery"))
        r = self.chat("Study costs for workshop")
        self.assertIn("14*change(1) + 2*past(2) + 5*repeat(2)", r)
        self.assertIn("two fresh challenges", r)
        self.assertLess(int(r.split("Tried ")[1].split()[0]), 100)
        for name in ("motor", "bindery"):
            (self.profile / f"cost_{name}.state").unlink()
        state = self.profile / "cost_workshop.state"
        frozen = state.read_bytes()
        reply = self.chat(request, "Imagine: Predict cost for workshop | pack dry cut pack dry")
        self.assertIn("Schedule cut pack pack dry dry. Estimated 245 minutes across 30 orders.", reply)
        self.assertIn("Estimated cost 287 minutes.", reply)
        self.assertEqual(state.read_bytes(), frozen)
        self.assertIn("Unknown job", self.chat(request + " missing"))
        self.assertIn("one to six", self.chat(request + " dry cut"))
        self.assertIn("job timing table", self.chat("Schedule jobs motor | idle start"))

    def test_counterexample_withdraws_schedule_without_erasing_parent(self):
        jobs = self.tables / "workshop.jobs"
        jobs.write_text(jobs.read_text().replace("231 dry pack cut pack", "999 dry pack cut pack"))
        self.chat("Study costs for motor", "Study costs for bindery", "Study costs for workshop")
        parent = self.profile / "cost_bindery.state"
        before = parent.read_bytes()
        self.assertIn("Estimated", self.chat("Schedule jobs workshop | pack dry"))
        self.assertIn("withdrew", self.chat("Study costs for workshop"))
        self.assertIn("first", self.chat("Schedule jobs workshop | pack dry"))
        self.assertEqual(parent.read_bytes(), before)
        self.assertIn("Estimated", self.chat("Schedule jobs bindery | cut pack"))

    def test_disallows_stale_or_duplicate_job_tables_and_short_budget(self):
        run = self.search("motor")
        self.assertEqual(run, self.search("motor", "reference"))
        self.assertIsNone(self.search("motor", cap=run["record"]["tried"] - 1)["record"]["tree"])
        self.chat("Study costs for motor")
        table = self.tables / "motor.meter"
        table.write_text(table.read_text() + "\n")
        self.assertIn("No supported", self.chat("Study costs for bindery"))
        jobs = self.tables / "bindery.jobs"
        jobs.write_text(jobs.read_text().replace("minutes cut dry pack", "minutes cut cut pack"))
        self.assertIn("job timing table", self.chat("Schedule jobs bindery | cut pack"))

    def test_delay_must_survive_shorter_challenge(self):
        # Every four-step reading agrees with both a delayed charge and
        # twice the earlier peak. Shorter traces disambiguate them.
        prices = {"amber": 6, "blue": 28, "coral": 11}
        (self.tables / "ambiguous.bench").write_text("reset a\na 0 amber a blue a coral a\n")
        paths = [p for n in (1, 2, 3) for p in product(prices, repeat=n)]
        paths += [s.split() for s in ("blue amber coral amber", "blue blue blue amber",
                                      "blue coral blue blue", "coral amber coral blue",
                                      "blue coral coral coral")]
        rows = ["credits"]
        for path in paths:
            xs = [prices[x] for x in path]
            y = sum(xs) + 2 * sum(max(xs[:i]) for i in range(1, len(xs)))
            rows.append(f"{y} " + " ".join(path))
        (self.tables / "ambiguous.meter").write_text("\n".join(rows) + "\n")
        result = self.search("ambiguous")
        self.assertIsNone(result["formula"])
        self.assertIn(["amber amber amber", [18], 42], result["samples"])
        self.chat("Study costs for cargo lift")
        self.assertIn("two fresh challenges", self.chat("Study costs for ambiguous"))
        self.assertIn("Estimated cost 42 credits.", self.chat(
            "Imagine: Predict cost for ambiguous | amber amber amber"))

    def test_equal_isolated_readings_trigger_a_directional_measurement_operator(self):
        run = self.search("loom")
        self.assertEqual(run, self.search("loom", "reference"))
        model = run["record"]
        self.assertEqual(model["tree"][2], {"spin spin": 5, "spin weave": 19,
                                            "weave spin": 3, "weave weave": 7})
        self.assertEqual(model["checks"], [s[0] for s in run["samples"][-2:]])
        self.assertEqual([s[1] for s in run["samples"][-2:]], [[58], [42]])
        self.assertFalse(any(len(key.split()) == 2 for key in model["observed"]))
        self.assertIsNone(self.search("loom", cap=model["tried"]-1)["formula"])
        self.assertEqual(run, self.search("loom", cap=model["tried"]))
        goal = "Plan goal 1 for loom | minimize joules | 2 steps"
        r = self.chat(goal, "Why?")
        self.assertIn("Identical isolated readings", r)
        self.assertIn("plan weave spin", r)
        self.assertIn("10 + 3 = 13 joules.", r)
        state = self.profile/"cost_loom.state"
        before = state.read_bytes()
        r = self.chat("Imagine: "+goal, "Imagine: Predict cost for loom | spin weave")
        self.assertIn("13 joules.", r)
        self.assertIn("29 joules.", r)
        self.assertEqual(before, state.read_bytes())

    def test_transfer_resumes_checks_without_reusing_teacher_prices(self):
        self.chat("Study costs for loom")
        r = self.chat("Study transitions for press")
        self.assertIn("Reusing the measurement operator from loom", r)
        self.assertIn("More readings needed", r)
        self.assertEqual(r.count("Measured "), 12)
        query = "Schedule jobs press | print fold cut print"
        self.assertIn("first", self.chat(query))
        r = self.chat("Research costs")
        self.assertIn("Cost research on press", r)
        self.assertIn("two fresh challenges", r)
        self.assertNotIn("Measured ", r)
        (self.profile/"cost_loom.state").unlink()
        self.assertIn("Schedule print cut fold print. Estimated 15 minutes across 12 orders.",
                      self.chat(query))
        self.assertIn("Estimated cost 59 minutes.", self.chat(
            "Imagine: Predict cost for press | print fold cut print"))

    def test_edits_compose_across_generations_with_identical_target_caps(self):
        for name in ("dryer", "furnace"):
            self.assertIsNone(self.search(name, "transitions", 128)["formula"])
            self.assertIsNotNone(self.search(name, "transitions")["formula"])
        self.chat("Study costs for loom")
        self.assertIsNone(self.search("furnace", "transfer", 128)["formula"])
        for teacher, target in (("loom", "dryer"), ("dryer", "furnace")):
            warm = self.search(target, "transfer", 128)["record"]
            self.assertEqual(warm["sources"], [teacher])
            self.assertTrue(warm["adapted"])
            self.assertLessEqual(warm["tried"], 128)
            self.assertEqual(warm["tree"][2], self.search(target, "transitions")["record"]["tree"][2])
            self.assertIn("Adapted from "+teacher, self.chat("Study transitions for "+target))
        self.assertIn("Estimated cost 49 minutes.", self.chat(
            "Imagine: Predict cost for furnace | bake warm bake"))

    def lessons(self):
        return self.chat("Study transitions for loom", "Study transitions for dryer",
                         "Study transitions for furnace", "Transition grammar")

    def test_teacher_changes_in_a_live_session_require_fresh_replay(self):
        self.lessons()
        active = "Learned from loom and dryer. Reproduced furnace."
        inactive = "No active transition rewrite"
        with subprocess.Popen([CHAT], cwd=self.root, text=True, stdin=subprocess.PIPE,
                              stdout=subprocess.PIPE) as chat:
            timeout = Timer(60, chat.kill)
            timeout.start()
            try:
                def grammar():
                    # The second reply marks the end of a variable-length report.
                    chat.stdin.write("Transition grammar\nSchedule jobs missing | job\n")
                    chat.stdin.flush()
                    lines = []
                    while True:
                        line = chat.stdout.readline()
                        self.assertTrue(line, "chat exited before replying")
                        if "I need a job timing table" in line:
                            return "".join(lines)
                        lines.append(line)

                self.assertIn(active, grammar())
                self.assertIn(active, grammar())
                state = self.profile/"cost_loom.state"
                for path in (self.tables/"loom.bench", self.tables/"loom.meter",
                             self.tables/"dryer.jobs", state):
                    original = path.read_bytes()
                    # A changed payload with the original digest must miss too.
                    path.write_bytes(original[:-1]+b" " if path == state else original+b"\n")
                    self.assertIn(inactive, grammar())
                    path.write_bytes(original)
                    self.assertIn(active, grammar())
                    path.unlink()
                    self.assertIn(inactive, grammar())
                    path.write_bytes(original)
                    self.assertIn(active, grammar())
            finally:
                chat.stdin.close()
                chat.wait(timeout=60)
                timeout.cancel()
            self.assertEqual(chat.returncode, 0)

    def test_rewrite_requires_replay_and_pays_for_each_application(self):
        self.assertIn("No active transition rewrite", self.chat("Transition grammar"))
        self.assertIn("No active transition rewrite", self.chat(
            "Study transitions for loom", "Study transitions for dryer", "Transition grammar"))
        self.assertIsNone(self.search("weaver", "transfer")["formula"])
        self.assertIn("Learned from loom and dryer. Reproduced furnace.", self.chat(
            "Study transitions for furnace", "Transition grammar"))
        for mode in ("transitions", "fixed"):
            record = self.search("weaver", mode)["record"]
            self.assertEqual(record["tried"], 8192)
            self.assertIsNone(record["tree"])
        run = self.search("weaver", "transfer")
        model = run["record"]
        self.assertEqual(model["grammar"], {"sources": ["loom", "dryer", "furnace"], "steps": 3})
        self.assertTrue(model["derived"])
        self.assertEqual(model["tree"][2], {"warp warp": 3, "warp weft": 11,
                                          "weft warp": 2, "weft weft": 7})
        self.assertEqual(model["tried"], 10)
        self.assertIsNone(self.search("weaver", "transfer", 9)["formula"])
        self.assertEqual(run, self.search("weaver", "transfer", 10))
        self.assertEqual([len(p.split()) for p, _, _ in run["samples"]], [1, 1, 8, 8, 8, 8, 6, 6])
        self.assertEqual(model["observed"], {p: y for p, _, y in run["samples"]})
        self.assertEqual(model["checks"], [p for p, _, _ in run["samples"][-2:]])
        for _, forecast, actual in run["samples"][-2:]:
            self.assertEqual(forecast, [actual])
        self.assertFalse((self.profile/"cost_weaver.state").exists())

    def test_rewrite_reopens_a_stalled_target_and_survives_loss_of_a_teacher(self):
        r = self.chat("Study transitions for loom", "Study transitions for dryer", "Study costs for weaver")
        self.assertIn("No complete measurement operator", r)
        r = self.chat("Study transitions for furnace", "Research costs")
        self.assertIn("Cost research on weaver", r)
        self.assertIn("Applied the learned rewrite 3 times.", r)
        self.assertNotIn("Measured warp alone", r)
        state = self.profile/"cost_weaver.state"
        before = state.read_bytes()
        changed = self.tables/"dryer.jobs"
        changed.write_text(changed.read_text().replace("12 hot", "13 hot"))
        r = self.chat("Transition grammar", "Imagine: Predict cost for weaver | weft warp weft", "Why?",
                      "Schedule jobs weaver | weft warp weft")
        self.assertIn("No active transition rewrite", r)
        self.assertIn("14 + 2 + 11 = 27 minutes.", r)
        self.assertIn("Schedule weft weft warp. Estimated 23 minutes", r)
        self.assertEqual(state.read_bytes(), before)

    def test_research_reopens_two_stalled_devices_in_order(self):
        r = self.chat("Study transitions for loom", "Study transitions for dryer",
                      "Study transitions for weaver", "Study transitions for spinner")
        self.assertEqual(r.count("No complete measurement operator"), 2)
        r = self.chat("Study transitions for furnace", "Research costs", "Research costs")
        self.assertLess(r.index("Cost research on spinner."), r.index("Cost research on weaver."))
        self.assertEqual(r.count("Replayed the edit from loom and dryer on furnace."), 2)
        self.assertEqual(r.count("two fresh challenges"), 3)
        self.assertNotIn("Measured twist alone", r)
        self.assertNotIn("Measured warp alone", r)

    def test_rewrite_needs_local_evidence_and_respects_probe_limits(self):
        self.lessons()
        device = self.tables/"weaver.jobs"
        original = device.read_text()
        device.write_text(original.replace("41 warp weft warp weft weft warp", "99 warp weft warp weft weft warp"))
        r = self.chat("Study transitions for weaver", "Imagine: Predict cost for weaver | warp weft")
        self.assertIn("Predicted 41, measured 99", r)
        self.assertIn("contradict", r)
        self.assertIn("need a verified", r)
        device.write_text(original + "35" + " warp"*10 + "\n")
        self.assertIsNone(self.search("weaver", "transfer"))

    def test_rewrite_can_lengthen_the_first_run_and_excludes_its_descendants(self):
        for n, name in [(3, "alpha"), (4, "beta"), (5, "gamma"), (7, "delta"), (9, "omega")]:
            rows = ["minutes roll bond", "8 roll", "14 bond"]
            probes = [(a,)*(n-1) + (b,) for a, b in product((0, 1), repeat=2)]
            probes += [(0, 1, 0, 1, 1, 0), (1, 0, 1, 1, 0, 1)]
            for path in probes:
                price = (8, 14)[path[0]] + sum(((3, 11), (2, 7))[a][b] for a, b in zip(path, path[1:]))
                rows.append(str(price) + " " + " ".join(("roll", "bond")[i] for i in path))
            (self.tables/f"{name}.jobs").write_text("\n".join(rows)+"\n")
        r = self.chat("Study transitions for alpha", "Study transitions for beta",
                      "Study transitions for furnace", "Transition grammar")
        self.assertIn("No active transition rewrite", r)
        self.assertIn("Reproduced gamma", self.chat("Study transitions for gamma", "Transition grammar"))
        self.assertIn("Applied the learned rewrite 2 times", self.chat("Study transitions for delta"))
        self.assertIsNone(self.search("omega", "fixed", 128)["formula"])
        run = self.search("omega", "transfer", 128)
        self.assertIn("M(aaaaaaaab)", run["formula"])
        self.assertEqual(run["record"]["grammar"]["steps"], 4)
        self.assertEqual(run["record"]["tree"][2]["roll bond"], 11)
        shutil.copyfile(self.tables/"delta.jobs", self.tables/"copy.jobs")
        self.assertIn("Reusing the measurement operator from delta", self.chat("Study transitions for copy"))
        (self.profile/"cost_beta.state").unlink()
        (self.profile/"cost_delta.state").unlink()
        # Alpha, gamma and the copy would otherwise form a new 3,5,7 progression.
        self.assertIn("No active transition rewrite", self.chat("Transition grammar"))

    def timed(self, device, mode, us):
        result = subprocess.run([CHECK, "strategy", device, mode, str(us)], text=True,
                                cwd=self.root, capture_output=True, timeout=60, check=True)
        return json.loads(result.stdout)

    def test_search_preference_must_generalize_and_protect_coverage(self):
        gate = json.loads(subprocess.check_output([CHECK, "strategy-gate"], text=True, cwd=self.root))
        self.assertEqual(gate["forward"], [[4, True], 40, 220, 220, 4])
        self.assertEqual(gate["reverse"], [[4, False], 40, 220, 220, 4])
        for reason in ("tie", "small", "timeout", "unstable", "duplicate"):
            self.assertIsNone(gate[reason], reason)
        self.assertIn("four verified transition lessons", self.chat("Tune transition search"))
        self.assertFalse((self.profile/"transition_search.state").exists())

    def test_deadlines_reject_late_proofs_before_using_the_meter(self):
        self.lessons()
        for mode in ("early", "transfer", "adaptive"):
            short = self.timed("weaver", mode, 1)
            record = short["record"]
            self.assertTrue(record["timing"]["expired"])
            self.assertGreaterEqual(record["timing"]["us"], 1)
            self.assertIsNone(record["tree"])
            self.assertEqual(record["checks"], [])
            self.assertEqual([s[0] for s in short["samples"]], ["warp", "weft"])
            result = self.timed("weaver", mode, 1000000)
            record = result["record"]
            self.assertFalse(record["timing"]["expired"])
            self.assertLess(record["timing"]["us"], 1000000)
            self.assertLessEqual(record["tried"], 8192)
            self.assertEqual(record["tree"][2]["warp weft"], 11)
            self.assertEqual(record["checks"], [s[0] for s in result["samples"][-2:]])
        self.assertFalse((self.profile/"cost_weaver.state").exists())
        for value in ("0 ms", "1001 ms", "5", "five ms", "5 s"):
            self.assertIn("1 to 1000 ms", self.chat("Study transitions for weaver | "+value))
        self.assertFalse((self.profile/"cost_weaver.state").exists())
        r = self.chat("Study transitions for weaver | 1000 ms")
        self.assertIn("Formula search took", r)
        self.assertIn("two fresh challenges", r)

    def test_tuning_replays_only_prior_teachers_and_changes_no_measurements(self):
        self.lessons()
        self.chat(*["Study transitions for "+name for name in ("spinner", "weaver", "roller", "polisher")])
        def readings():
            return {p.name: p.read_bytes() for p in self.profile.glob("cost_*.state")}
        before = readings()
        self.assertEqual(len(before), 7)
        policy = self.profile/"transition_search.state"
        self.chat("Imagine: Tune transition search")
        self.assertFalse(policy.exists())
        r = self.chat("Tune transition search")
        self.assertEqual(readings(), before)
        for name in ("spinner", "weaver", "roller", "polisher"):
            self.assertIn(name+" used ", r)
        self.assertNotIn("loom used ", r)
        self.assertNotIn("lathe used ", r)
        # A slow or busy runner can legitimately reject a timing trial.
        # The deterministic test above exercises both promotion directions.
        if "Tuned transition search." in r:
            saved = policy.read_bytes()
            self.assertIn("4 held-out searches", self.chat("Transition search"))
            run = self.timed("lathe", "adaptive", 1000000)
            self.assertTrue(run["record"]["timing"]["tuned"])
            self.assertEqual(run["record"]["tree"][2]["cut face"], 8)
            self.assertEqual(policy.read_bytes(), saved)
            policy.write_bytes(saved[:-1])
            self.assertIn("Default transition search", self.chat("Transition search"))
            policy.write_bytes(saved)
        else:
            self.assertIn("No stable improvement", r)
            self.assertFalse(policy.exists())
        self.assertEqual(readings(), before)
        r = self.chat("Study transitions for lathe", "Imagine: Predict cost for lathe | face cut face")
        self.assertEqual("Tuned search chose" in r, policy.exists())
        self.assertIn("Estimated cost 36 minutes", r)
        (self.profile/"cost_loom.state").unlink()
        self.assertIn("Default transition search", self.chat("Transition search"))
        self.assertIn("Estimated cost 36 minutes", self.chat("Imagine: Predict cost for lathe | face cut face"))

    def test_open_probe_must_work_for_all_pairs(self):
        device = self.tables/"roller.jobs"
        # Keep one open setting, removing its reverse.
        rows = [r for r in device.read_text().splitlines() if not r.endswith(" trim roll") or len(r.split()) != 3]
        device.write_text("\n".join(rows)+"\n")
        r = self.timed("roller", "adaptive", 1000000)
        self.assertEqual(r["record"]["tried"], 0)
        self.assertIsNone(r["record"]["tree"])
        self.assertEqual(len(r["samples"]), 2)
        self.assertIn("open probe", r["record"]["status"])

    def test_early_enumeration_resumes_the_same_tier_if_transfer_fails(self):
        self.lessons()
        # Change the lathe's four-step masks to aaabbbb. Its first complete
        # tier falls after the transfer interruption, within the full cap.
        rows = (self.tables/"lathe.jobs").read_text().splitlines()
        rows[3:7] = ["51 cut cut cut cut cut cut cut", "65 cut cut cut face face face face",
                     "66 face face face cut cut cut cut", "83 face face face face face face face"]
        (self.tables/"mill.jobs").write_text("\n".join(rows)+"\n")
        early = self.timed("mill", "early", 1000000)
        transfer = self.timed("mill", "transfer", 1000000)
        record = early["record"]
        self.assertGreater(record["tried"], 4096)
        self.assertLessEqual(record["tried"], 8192)
        self.assertEqual(record["sources"], [])
        self.assertEqual(record["tree"][2], {"cut cut": 6, "cut face": 8, "face cut": 5, "face face": 10})
        self.assertEqual(record["tried"], transfer["record"]["tried"])
        self.assertEqual(record["tree"], transfer["record"]["tree"])
        self.assertEqual(early["samples"], transfer["samples"])

    def test_dense_settings_need_the_prior_operator_at_the_full_budget(self):
        rows = ["minutes warm bake", "7 warm", "13 bake"]
        for path in product((0, 1), repeat=5):
            price = (7, 13)[path[0]] + sum(((2, 17), (19, 5))[a][b]
                                           for a, b in zip(path, path[1:]))
            rows.append(str(price) + " " + " ".join(("warm", "bake")[i] for i in path))
        (self.tables/"dense.jobs").write_text("\n".join(rows)+"\n")
        cold = self.search("dense", "transitions")["record"]
        self.assertEqual(cold["tried"], 8192)
        self.assertIsNone(cold["tree"])
        self.chat("Study costs for loom", "Study transitions for dryer")
        warm = self.search("dense", "transfer")["record"]
        self.assertEqual(warm["tree"][2], {"warm warm": 2, "warm bake": 17,
                                          "bake warm": 19, "bake bake": 5})
        self.assertTrue(warm["adapted"])
        self.assertLess(warm["tried"], cold["tried"])
        self.assertIn("two fresh challenges", self.chat("Study transitions for dense"))
        self.assertIn("Estimated cost 49 minutes.", self.chat(
            "Imagine: Predict cost for dense | bake warm bake"))

    def test_operator_rejects_fractional_charges_underdetermination_and_conflicts(self):
        meter = self.tables/"loom.meter"
        text = meter.read_text()
        meter.write_text(text.replace("20 spin spin spin", "21 spin spin spin"))
        self.assertIn("contradict", self.chat("Study transitions for loom"))
        # Returning to the same event cannot separate the two directions.
        meter.write_text(text.replace("36 spin weave weave", "32 spin weave spin")
                         .replace("18 weave spin spin", "32 weave spin weave"))
        self.assertIsNone(self.search("loom", "transitions")["formula"])
        meter.write_text(text.replace("58 spin weave spin weave weave", "99 spin weave spin weave weave"))
        self.assertIn("contradict", self.chat("Study costs for loom"))
        self.assertIn("need a verified", self.chat("Imagine: Predict cost for loom | weave spin"))
        self.assertIsNone(self.search("dryer", "transfer", 128)["formula"])

    def test_unread_change_preserves_the_operator_until_a_real_challenge(self):
        original = self.search("loom")
        meter = self.tables/"loom.meter"
        meter.write_text(meter.read_text().replace("42 weave weave spin weave spin",
                                                   "999 weave weave spin weave spin"))
        changed = self.search("loom")
        self.assertEqual(original["samples"], changed["samples"])
        self.assertEqual(original["record"]["tree"], changed["record"]["tree"])
        self.chat("Study costs for loom")
        self.assertIsNotNone(self.search("dryer", "transfer", 128)["formula"])
        r = self.chat("Study costs for loom")
        self.assertIn("Predicted 42, measured 999", r)
        self.assertIn("withdrew", r)
        self.assertIsNone(self.search("dryer", "transfer", 128)["formula"])

    def test_consistent_rescaled_model_must_still_match_the_source(self):
        self.chat("Study costs for loom")
        query = "Imagine: Predict cost for loom | spin weave"
        self.assertIn("29", self.chat(query))
        state = self.profile/"cost_loom.state"
        header, _, payload = state.read_text().splitlines()
        data = json.loads(payload)
        fields = {bytes(k[1]): v for k, v in data[1]}
        # Double both the observations and transition prices. The formula,
        # all internal checks and the checksum still agree with each other.
        for table in (fields[b"observed"], fields[b"tree"][1][2]):
            for _, value in table[1]:
                value[1] *= 2
        payload = json.dumps(data, separators=(",", ":"))
        digest = list(struct.unpack(">8I", hashlib.sha256(payload.encode()).digest()))
        state.write_bytes(f"{header}\n{digest}\n{payload}".encode())
        self.assertIn("could not verify", self.chat(query))
        self.assertIsNone(self.search("dryer", "transfer", 128)["formula"])

    def test_replay_checks_the_operator_even_when_an_altered_leaf_has_the_same_price(self):
        self.chat("Study costs for loom")
        state = self.profile/"cost_loom.state"
        header, digest, payload = state.read_text().splitlines()
        data = json.loads(payload)
        tree = next(v for k, v in data[1] if bytes(k[1]) == b"tree")
        leaf = tree[1][1][1][0][1][0]
        self.assertEqual(leaf, ["t", [ord("b")]])
        # Both labels cost 10. Substituting a for b leaves all fitted
        # prices unchanged here but breaks the general arithmetic identity.
        leaf[1] = [ord("a")]
        payload = json.dumps(data, separators=(",", ":"))
        digest = list(struct.unpack(">8I", hashlib.sha256(payload.encode()).digest()))
        state.write_bytes(f"{header}\n{digest}\n{payload}".encode())
        self.assertIn("need a verified", self.chat("Imagine: Predict cost for loom | weave spin"))
        self.assertIsNone(self.search("dryer", "transfer", 128)["formula"])

    def test_refuses_bad_requests_before_experimenting(self):
        invalid = [self.goal.replace("joules","credits"),self.goal.replace("2 steps","6 steps"),
                   self.query+" unknown",self.query+" lift lift lift lift lift"]
        for query in invalid:
            self.assertNotIn("Measured",self.chat(query))
        self.assertFalse(self.record.exists())
        original = self.meter.read_text()
        for text in (original+"2 lift\n",original.replace("4 prime\n",""),
                     original+"1 unknown\n",original+"-1 lift lift lift lift\n"):
            self.meter.write_text(text)
            self.assertIn("need a matching",self.chat(self.query))
        self.assertFalse(self.record.exists())
        self.assertFalse(self.probes.exists())


if __name__ == "__main__":
    unittest.main(verbosity=2)
