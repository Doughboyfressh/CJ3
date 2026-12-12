"""Integration checks for isolated Softwell workers on Linux and Windows."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import softwell_batch as batch
from softwell_pool import SoftwellPool


CHAT, CHECK = [Path(sys.argv.pop(1)).resolve() for _ in range(2)]
SMALL = {"rows": [[5], [9]], "targets": [8, 12], "budget": 1}


class PersistentWorkers(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.files, _ = batch.train(CHAT)

    def test_worker_frames_limits_and_recovery(self):
        maximum = dict(rows=[[1_000_000] * 8 for _ in range(12)], targets=list(range(12)), budget=3)
        valid = batch.worker_request(SMALL)
        self.assertEqual(valid, b"2 1 1 5 9 8 12")
        # Split a valid record over a 4096-byte read boundary, then drain
        # malformed lines without losing the next problem or its targets.
        bad = [b"", b"null", b"0 1 1", b"1 0 1 2", b"1 1 0 1 2", b"1 1 4 1 2",
               b"13 1 1" + b" 1" * 26, b"1 9 1" + b" 1" * 10,
               b"1 1 1 -1 2", b"1 1 1 1000001 0", b"1 1 1 0 1000001",
               b"1 1 1 01 2", b"1 1 1 1.0 2", b"1 1 1 0\r 2", b"1 1 1 0  2",
               valid[:-3], valid + b" 0", b"1 " * 112, b"9" * 12000]
        data = b"x" * 4092 + b"\n" + valid + b"\r\n"
        data += b"".join(line + b"\n" for line in bad)
        data += batch.worker_request(maximum) + b"\n" + valid + b"\n" + valid  # truncated at EOF
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            before = batch.private_profile(root, self.files)
            output = subprocess.run([CHECK, "worker"], input=data, cwd=root, check=True,
                                    capture_output=True, timeout=30)
            self.assertEqual(batch.snapshot(root), before)
        replies = list(map(json.loads, output.stdout.splitlines()))
        small, large = batch.run_batch(CHECK, self.files, [SMALL, maximum], 1)[0]
        self.assertEqual(replies, [None, small] + [None] * len(bad) + [large, small, None])

    def test_reuse_and_order_on_all_frozen_cases(self):
        problems = batch.frozen()
        reference, _ = batch.run_batch(CHECK, self.files, problems, 1)
        with SoftwellPool(CHECK, self.files, workers=1) as pool:
            first, cold = pool.run_batch(problems)
            child = pool._workers[0]
            scheduler = pool.scheduler
            second, warm = pool.run_batch(problems[::-1], self.files.copy())
            self.assertIs(pool._workers[0], child)
            self.assertIs(pool.scheduler, scheduler)
            self.assertEqual(first, reference)
            self.assertEqual(second, reference[::-1])
            self.assertEqual((cold["started"], cold["reused"]), (1, 0))
            self.assertEqual((warm["started"], warm["reused"]), (0, 1))
            self.assertEqual(cold["work"], warm["work"])
            print("Persistent cold", cold, "warm", warm, flush=True)
        self.assertFalse(child.root.exists())
        self.assertIsNotNone(child.child.poll())
        with self.assertRaisesRegex(ValueError, "closed"):
            pool.run_batch([SMALL])

    def test_large_to_small_reuses_private_workers(self):
        problems = batch.stress()[:560]
        with SoftwellPool(CHECK, self.files, workers=2) as pool:
            first, report = pool.run_batch(problems)
            self.assertEqual(report["started"], len(batch.schedule(problems, 2)))
            self.assertEqual(len({w.root for w in pool._workers}), report["workers"])
            second, report = pool.run_batch([problems[-1], problems[0]])
            self.assertEqual((report["workers"], report["reused"]), (1, 1))
            self.assertEqual(second, [first[-1], first[0]])

    def test_changed_records_cannot_reuse_a_verified_policy(self):
        files = self.files.copy()
        with SoftwellPool(CHECK, files) as pool:
            expected, _ = pool.run_batch([SMALL])
            old = pool._workers[0]
            previous = pool.scheduler
            files["probe_execution.state"] = files["probe_execution.state"][:-1]
            with self.assertRaises(ValueError):
                pool.run_batch([SMALL])
            self.assertFalse(old.root.exists())
            self.assertFalse(pool._workers)
            self.assertIsNot(pool.scheduler, previous)
            actual, report = pool.run_batch([SMALL], self.files)
            self.assertEqual(expected, actual)
            self.assertEqual(report["started"], 1)
            with self.assertRaisesRegex(ValueError, "invalid worker records"):
                pool.run_batch([SMALL], dict(self.files, unexpected=b"value"))

    def test_private_mutation_invalidates_all_workers(self):
        with SoftwellPool(CHECK, self.files) as pool:
            pool.run_batch([SMALL])
            child = pool._workers[0]
            previous = pool.scheduler
            (child.root / "unexpected").write_bytes(b"")
            with self.assertRaisesRegex(ValueError, "profile"):
                pool.run_batch([SMALL])
            self.assertFalse(child.root.exists())
            self.assertFalse(pool._workers)
            self.assertIsNot(pool.scheduler, previous)

    def test_bad_replies_and_timeouts_discard_processes(self):
        original = subprocess.Popen
        duplicate = 'input(); print(\'{"tree":[],"work":0}\\n{"tree":[],"work":0}\'); input()'
        for program, expected in [
                (duplicate, ValueError),
                ('input(); print("x" * 5000)', ValueError),
                ('input(); print("not JSON")', ValueError),
                ('import time; time.sleep(30)', subprocess.TimeoutExpired)]:
            def launch(command, **kwargs):
                return original([sys.executable, "-u", "-c", program], **kwargs)

            with self.subTest(program=program), patch.object(subprocess, "Popen", side_effect=launch):
                timeout = 0.2 if expected is subprocess.TimeoutExpired else 10
                with SoftwellPool(CHECK, self.files, timeout=timeout) as pool:
                    with self.assertRaises(expected):
                        pool.run_batch([SMALL])
                    self.assertFalse(pool._workers)

    def test_server_publishes_only_complete_batches(self):
        command = [sys.executable, "-B", batch.__file__, CHAT, CHECK, "--serve"]
        lines = [json.dumps(group) for group in ([SMALL], [SMALL, SMALL], [SMALL, None])]
        with tempfile.TemporaryDirectory() as folder:
            result = subprocess.run(command, cwd=folder, input="\n".join(lines) + "\n",
                                    text=True, capture_output=True, timeout=60)
            self.assertFalse(list(Path(folder).iterdir()))
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("invalid problem", result.stderr)
        a, b = map(json.loads, result.stdout.splitlines())
        self.assertEqual(a[0]["tree"], [0, [[5, []], [9, []]]])
        self.assertEqual(b, a + a)
        self.assertEqual(json.loads(result.stderr.splitlines()[1])["reused"], 1)


if __name__ == "__main__":
    unittest.main()
