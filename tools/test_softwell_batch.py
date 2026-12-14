"""Run with the native chat and probecheck binaries."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from benchmark_probes import ceiling, replay
import softwell_batch as batch


CHAT, CHECK = [Path(sys.argv.pop(1)).resolve() for _ in range(2)]
SMALL = dict(rows=[[5], [9]], targets=[8, 12], budget=1)


class SoftwellBatch(unittest.TestCase):
    def test_frozen_serial_and_parallel_are_identical(self):
        files, _ = batch.train(CHAT)
        problems = batch.frozen()
        self.assertEqual(len(problems), 288)
        self.assertEqual(len(batch.schedule(problems)), 1)
        serial, first = batch.run_batch(CHECK, files, problems, 1)
        parallel, second = batch.run_batch(CHECK, files, problems, 2)
        self.assertEqual(first["workers"], 1)
        self.assertEqual(second["workers"], len(batch.schedule(problems, 2)))
        self.assertEqual(parallel, serial)
        for problem, plan in zip(problems, parallel):
            solved, questions = replay(**problem, tree=plan["tree"])
            self.assertEqual((len(solved), -questions), ceiling(**problem))
        print("Serial", first, "parallel", second, flush=True)

    def test_balanced_schedule_and_serial_fallback(self):
        self.assertEqual(batch.schedule([SMALL], 20), [[0]])
        with patch.object(batch.os, "process_cpu_count", return_value=8, create=True), \
                patch.object(batch.os, "sched_getaffinity", return_value={0, 1}, create=True):
            hard = dict(rows=[[0] * 8] * 12, targets=[0] * 12, budget=3)
            self.assertEqual(len(batch.schedule([hard] * 1024)), 2)
            tasks = [SMALL] * 288
            groups = batch.schedule(tasks, 100)
            self.assertEqual(list(map(len, groups)), [144, 144])
            self.assertEqual(sorted(groups[0] + groups[1]), list(range(288)))
            self.assertEqual(groups, batch.schedule(tasks, 100))

    def test_invalid_input_fails_before_publication(self):
        cmd = [sys.executable, "-B", Path(batch.__file__).resolve(), CHAT, CHECK]
        with tempfile.TemporaryDirectory() as folder:
            result = subprocess.run(cmd, cwd=folder, input=json.dumps(SMALL) + "\nnull\n",
                                    text=True, capture_output=True, timeout=30)
            self.assertNotEqual(result.returncode, 0)
            self.assertEqual(result.stdout, "")
            self.assertIn("invalid problem", result.stderr)
        for line in ('{"rows":[],"targets":[],"budget":1}', '{"rows":1,"rows":2}',
                     json.dumps(dict(SMALL, budget=True)), json.dumps(dict(SMALL, targets=[1]))):
            with self.assertRaises(ValueError):
                batch.requests([line])
        with self.assertRaises(ValueError):
            batch.requests([])

    def test_batch_and_pool_require_the_same_complete_profile(self):
        from softwell_pool import SoftwellPool
        files = {"active": b"1\n", "probe_execution.state": b"x", "probe_search.state": b"y"}
        for changed in ({"active": b"1\n"}, dict(files, active=b"0"),
                        dict(files, **{"probe_execution.state": b""})):
            with self.subTest(fields=changed), patch.object(batch, "invoke") as launch:
                with self.assertRaisesRegex(ValueError, "invalid worker records"):
                    batch.run_batch(CHECK, changed, [SMALL], 1)
                launch.assert_not_called()
                with SoftwellPool(CHECK, changed) as pool:
                    with self.assertRaisesRegex(ValueError, "invalid worker records"):
                        pool.run_batch([SMALL])
                    self.assertFalse(pool._workers)

        def replace(check, snapshot, problems, indices):
            files["probe_search.state"] = b"new"
            self.assertEqual(snapshot["probe_search.state"], b"y")
            return [], 0

        with patch.object(batch, "worker", side_effect=replace):
            with self.assertRaisesRegex(ValueError, "policy changed during batch"):
                batch.run_batch(CHECK, files, [SMALL] * 288, 2)

    def test_bad_worker_output_and_mutation_abort_batch(self):
        files = {"active": b"1\n", "probe_execution.state": b"x", "probe_search.state": b"y"}
        for output in ("", "null", '{"work":-1,"tree":[]}', '{"work":0,"tree":[0,[]]}',
                       '{"work":1,"tree":[]}\n{"work":1,"tree":[]}'):
            with patch.object(batch, "invoke", return_value=(output, 1)), self.assertRaises(ValueError):
                batch.run_batch(CHECK, files, [SMALL], 1)

        def mutate(root, *args, **kwargs):
            (root / "unexpected").write_bytes(b"")
            return '{"work":1,"tree":[]}', 1

        with patch.object(batch, "invoke", side_effect=mutate), self.assertRaisesRegex(ValueError, "profile"):
            batch.run_batch(CHECK, files, [SMALL], 1)
        with patch.object(batch, "invoke", side_effect=subprocess.CalledProcessError(2, "probecheck")), \
                self.assertRaises(subprocess.CalledProcessError):
            batch.run_batch(CHECK, files, [SMALL] * 288, 2)


if __name__ == "__main__":
    unittest.main()
