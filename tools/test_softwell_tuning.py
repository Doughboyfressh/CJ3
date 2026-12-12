"""Exercise saved optimization, exact plan parity and live cache invalidation."""
import hashlib
import json
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
from threading import Timer
import unittest

from benchmark_autonomy import unpack
from benchmark_costs import invoke
from benchmark_probes import snapshot, unique_keys
from softwell_batch import frozen, train


CHAT, CHECK = [Path(sys.argv.pop(1)).resolve() for _ in range(2)]
ACTIVE = "Promoted Softwell optimization."
INACTIVE = "No Softwell optimization."
EXAMPLE = dict(rows=[[0], [1]], targets=[5, 7], budget=1)


def rehash(record, key, value):
    """Re-sign changed evidence so acceptance requires more than a digest."""
    packed = json.loads(record.splitlines()[2])
    item = next(v for k, v in packed[1] if unpack(k) == key)
    item[:] = ["v", value]
    return signed(packed)


def signed(packed):
    raw = json.dumps(packed, separators=(",", ":"))
    digest = list(struct.unpack(">8I", hashlib.sha256(raw.encode()).digest()))
    return f"pi-state-1\n{digest}\n{raw}".encode()


class SoftwellTuning(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.files, _ = train(CHAT)

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        profile = self.root / ".pi-profile"
        profile.mkdir()
        for name, data in self.files.items():
            (profile / name).write_bytes(data)
        self.search = profile / "probe_search.state"
        self.execution = profile / "probe_execution.state"

    def plans(self, problems, mode="softwell"):
        before = snapshot(self.root)
        output, _ = invoke(self.root, CHECK, mode, turns=[json.dumps(p) for p in problems])
        self.assertEqual(before, snapshot(self.root))
        lines = output.splitlines()
        self.assertEqual(len(lines), len(problems))
        return [json.loads(line, object_pairs_hook=unique_keys) for line in lines]

    def test_replay_all_frozen_trees(self):
        evidence = unpack(json.loads(self.execution.read_bytes().splitlines()[2]))
        self.assertEqual(evidence["version"], 2)
        schedule = evidence["schedule"]
        self.assertEqual(schedule["tested"], 64)
        self.assertEqual(len(schedule["program"]), 3)
        self.assertTrue(all(0 <= op <= 3 for op in schedule["program"]))
        for prefix in ("", "validation_"):
            for old, new in zip(schedule[prefix + "before"], schedule[prefix + "after"]):
                self.assertLess(new, old)
        self.assertEqual(evidence["mode"], 2)
        self.assertLess(evidence["after"], evidence["before"])
        self.assertLess(evidence["validation_after"], evidence["validation_before"])
        self.assertGreater(evidence["steps"], 0)
        self.assertEqual(evidence["kernel"], "symmetric")
        self.assertLess(evidence["steps"], evidence["original_steps"])
        self.assertEqual(evidence["body"], unpack(json.loads(self.search.read_bytes().splitlines()[2]))["body"])
        tasks = frozen()
        self.assertEqual(len(tasks), 288)
        reference = self.plans(tasks, "plan")
        optimized = self.plans(tasks)
        for i, (a, b) in enumerate(zip(reference, optimized)):
            self.assertEqual(set(b), {"tree", "work"})
            self.assertEqual(a["tree"], b["tree"], i)
            self.assertIs(type(b["work"]), int)
            self.assertGreaterEqual(b["work"], 0)
            self.assertLessEqual(b["work"], a["work"], i)
        before, after = (sum(p["work"] for p in ps) for ps in (reference, optimized))
        self.assertLess(after, before)
        print("Softwell column checks on 288 identical decision trees", before, after, flush=True)

    def test_verified_v1_can_run_and_upgrade_without_relearning(self):
        current = self.execution.read_bytes()
        previous = json.loads(rehash(current, "version", 1).splitlines()[2])
        previous[1] = [item for item in previous[1] if unpack(item[0]) != "schedule"]
        self.execution.write_bytes(signed(previous))
        search = self.search.read_bytes()
        tasks = frozen()
        old = self.plans(tasks)
        reply, _ = invoke(self.root, CHAT, "ask", "Optimize Softwell")
        self.assertIn("64 generated schedules", reply)
        self.assertEqual(self.execution.read_bytes(), current)
        self.assertEqual(self.search.read_bytes(), search)
        new = self.plans(tasks)
        for a, b in zip(old, new):
            self.assertEqual(a["tree"], b["tree"])
            self.assertLessEqual(b["work"], a["work"])
        self.assertLess(sum(p["work"] for p in new), sum(p["work"] for p in old))

    def test_rehashed_schedule_must_match_replayed_search(self):
        packed = json.loads(self.execution.read_bytes().splitlines()[2])
        schedule = next(v for k, v in packed[1] if unpack(k) == "schedule")
        program = next(v for k, v in schedule[1] if unpack(k) == "program")
        program[1][0] = ["v", 0]
        forged = signed(packed)
        self.assertNotEqual(forged, self.execution.read_bytes())
        self.execution.write_bytes(forged)
        self.assertEqual(self.plans([EXAMPLE]), [None])
        self.assertEqual(self.execution.read_bytes(), forged)

    def test_mode_requires_both_records_and_valid_requests(self):
        bad = [None, {}, dict(EXAMPLE, budget=4), dict(EXAMPLE, targets=[5])]
        results = self.plans(bad + [EXAMPLE])
        self.assertEqual(results[:-1], [None] * len(bad))
        self.assertEqual(results[-1]["tree"], [0, [[0, []], [1, []]]])
        for path in (self.search, self.execution):
            path.unlink()
            self.assertEqual(self.plans([EXAMPLE]), [None])
            path.write_bytes(self.files[path.name])

    def test_forged_execution_never_replaces_reference(self):
        data = self.execution.read_bytes()
        for changed in (data[:-1], rehash(data, "mode", 1), rehash(data, "steps", 0)):
            self.assertNotEqual(changed, data)
            self.execution.write_bytes(changed)
            self.assertEqual(self.plans([EXAMPLE]), [None])
        output, _ = invoke(self.root, CHAT, "ask", "Optimize Softwell")
        self.assertIn("invalid", output)
        self.assertEqual(self.execution.read_bytes(), changed)
        self.assertIsNotNone(self.plans([EXAMPLE], "plan")[0])

    def test_use_and_both_levels_of_rollback(self):
        output, _ = invoke(self.root, CHAT, turns=[
            "Softwell optimization status", "Investigate orchard", "Why?",
            "Rollback Softwell optimization", "Probe result 0", "Probe status",
            "Softwell optimization status"])
        lines = output.splitlines()
        self.assertIn(ACTIVE, lines[0])
        self.assertIn("Read fruit color", lines[1])
        self.assertIn("Softwell", lines[2])
        self.assertIn(INACTIVE, lines[3])
        self.assertIn("Start an investigation", lines[4])
        self.assertIn("Promoted probe search", lines[5])
        self.assertIn(INACTIVE, lines[6])
        self.assertFalse(self.execution.exists())
        self.assertEqual(self.search.read_bytes(), self.files[self.search.name])
        output, _ = invoke(self.root, CHAT, turns=[
            "Optimize Softwell", "Investigate orchard", "Rollback probe search",
            "Probe result 0", "Probe status", "Softwell optimization status"])
        lines = output.splitlines()
        self.assertIn(ACTIVE, lines[0])
        self.assertIn("baseline", lines[2])
        self.assertIn("Start an investigation", lines[3])
        self.assertIn("baseline", lines[4])
        self.assertIn(INACTIVE, lines[5])
        self.assertFalse(self.search.exists())
        self.assertFalse(self.execution.exists())

    def test_live_cache_checks_both_files(self):
        # Synchronize on replies rather than sleeps. A watchdog also covers
        # blocking pipe reads on Windows, where select() cannot watch them.
        with subprocess.Popen([CHAT], cwd=self.root, text=True, stdin=subprocess.PIPE,
                              stdout=subprocess.PIPE) as child:
            def ask(command):
                print(command, file=child.stdin, flush=True)
                return child.stdout.readline()

            watchdog = Timer(60, child.kill)
            watchdog.start()
            try:
                for path in (self.execution, self.search):
                    self.assertIn(ACTIVE, ask("Softwell optimization status"))
                    self.assertIn("Read fruit color", ask("Investigate orchard"))
                    data = path.read_bytes()
                    path.write_bytes(data[:-1] + b" ")
                    self.assertIn("strategy changed", ask("Probe result 0"))
                    self.assertIn("invalid", ask("Softwell optimization status"))
                    path.write_bytes(data)
                self.assertIn(ACTIVE, ask("Softwell optimization status"))
                child.stdin.close()
                self.assertEqual(child.wait(timeout=10), 0)
            finally:
                watchdog.cancel()
                if child.poll() is None:
                    child.kill()


if __name__ == "__main__":
    unittest.main()
