"""Exercise scheduling decisions with repeatable timings, independent of host speed."""
import unittest
from unittest.mock import patch

import softwell_batch as batch
import softwell_schedule as scheduling
from softwell_schedule import AdaptiveScheduler


LIGHT = dict(rows=[[0], [1]], targets=[4, 8], budget=1)
HEAVY = dict(rows=[[0] * 8] * 12, targets=[0] * 12, budget=3)
SMALL = [LIGHT] * 288
LARGE = [HEAVY] * 1024


class Scheduling(unittest.TestCase):
    def setUp(self):
        for name, value in (("process_cpu_count", 8), ("sched_getaffinity", set(range(8)))):
            mock = patch.object(scheduling.os, name, return_value=value, create=True)
            mock.start()
            self.addCleanup(mock.stop)

    def test_rechecks_limits_and_preserves_cold_policy(self):
        scheduler = AdaptiveScheduler()
        for tasks in (SMALL, LARGE):
            self.assertEqual(scheduler.choose(tasks, warm=0), len(batch.schedule(tasks)))
        self.assertEqual(scheduler.choose(LARGE, warm=0), 2)
        self.assertEqual(AdaptiveScheduler(1).choose(LARGE, warm=4), 1)
        self.assertEqual(scheduling.worker_limit(LARGE, 9), 4)
        self.assertEqual(scheduling.worker_limit([HEAVY] * 191), 1)
        self.assertEqual(scheduling.worker_limit([HEAVY] * 192), 2)
        with patch.object(scheduling.os, "sched_getaffinity", return_value={0}):
            self.assertEqual(scheduler.choose(LARGE, warm=4), 1)
        with patch.object(scheduling.os, "process_cpu_count", return_value=None):
            self.assertEqual(scheduler.choose(LARGE, warm=4), 1)
        for count in (0, -1, True, 1.5):
            with self.assertRaises(ValueError):
                AdaptiveScheduler(count).choose(LARGE, warm=0)
        for tasks in ([], [LIGHT] * 4097):
            with self.assertRaises(ValueError):
                scheduler.choose(tasks, warm=2)

    def test_startup_payback_controls_growth(self):
        # Same warm work. An expensive new process cannot pay back its startup.
        for startup, expected in ((10, 2), (500, 1)):
            scheduler = AdaptiveScheduler()
            scheduler.observe(SMALL, workers=1, warm=0, elapsed_ms=startup + 40)
            scheduler.observe(SMALL, workers=1, warm=1, elapsed_ms=40)
            self.assertAlmostEqual(scheduler.startup_ms, startup)
            self.assertEqual(scheduler.choose(SMALL, warm=1), expected)

    def test_learns_warm_throughput_and_backs_off_on_regression(self):
        scheduler = AdaptiveScheduler()
        warm = 0
        sequence = []
        for _ in range(12):
            workers = scheduler.choose(LARGE, warm)
            sequence.append(workers)
            elapsed = {1: 1000, 2: 600, 3: 430, 4: 500}[workers]
            scheduler.observe(LARGE, workers, warm, elapsed + (350 if workers > warm else 0))
            warm = max(workers, warm)
        self.assertEqual(set(sequence), {1, 2, 3, 4})
        self.assertEqual(sequence[-3:], [3, 3, 3])
        scheduler.observe(LARGE, 3, warm, 1200)
        self.assertEqual(scheduler.choose(LARGE, warm), 4)
        # No timing from the large batch should pick a width for unrelated tiny tasks.
        self.assertEqual(scheduler.choose(SMALL, warm), 1)

    def test_prefer_fewer_workers_on_close_results_and_revisit_periodically(self):
        scheduler = AdaptiveScheduler(workers=2)
        widths = []
        for _ in range(33):
            width = scheduler.choose(SMALL, warm=2)
            widths.append(width)
            scheduler.observe(SMALL, width, warm=2, elapsed_ms=100 if width == 1 else 98)
        self.assertEqual([i for i, width in enumerate(widths) if width == 2], [1, 16, 32])

    def test_bad_observations_and_ordered_reassembly(self):
        scheduler = AdaptiveScheduler()
        for invalid in (float("nan"), float("inf"), -1):
            with self.assertRaises(ValueError):
                scheduler.observe(SMALL, 1, 1, invalid)
        mixed = [HEAVY, LIGHT] * 512
        for _ in range(6):
            width = scheduler.choose(mixed, warm=4)
            groups = batch.schedule(mixed, width)
            self.assertEqual(len(groups), width)
            self.assertEqual(sorted(i for group in groups for i in group), list(range(len(mixed))))
            scheduler.observe(mixed, width, warm=4, elapsed_ms=100 / width)


if __name__ == "__main__":
    unittest.main()
