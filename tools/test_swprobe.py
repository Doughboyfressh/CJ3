"""Verify the vCPU mask primitive and all search expressions.

Append --timing for ten interleaved planning passes per mode. Timings exclude
training, replay, parsing and I/O. These observations never gate admission.
"""
import json
from pathlib import Path
import statistics
import sys
import tempfile
import unittest

from benchmark_costs import invoke
from probe_trials.suite import cases


CHECK = Path(sys.argv.pop(1)).resolve()
TIMING = "--timing" in sys.argv
if TIMING:
    sys.argv.remove("--timing")
MANIFEST = Path(__file__).resolve().parent / "probe_trials" / "frozen.json"


def reference(problem):
    rows, targets = problem["rows"], problem["targets"]

    def mask(values, query):
        return sum(1 << k for k, value in enumerate(values) if value == query)

    columns = list(zip(*rows))
    matches = [[mask(col, value) for col, value in zip(columns, row)] for row in rows]
    n = len(rows)
    # Both outcomes execute the comparison and branch. Only matches
    # execute the OR and MOV which update both membership masks.
    steps = 4
    for col in [*columns, targets]:
        equal = sum(x == y for i, x in enumerate(col) for y in col[:i])
        steps += 3*n + n*(n-1) + 2*equal + 3
    return [matches, [mask(targets, y) for y in targets], steps]


class SoftwellProbe(unittest.TestCase):
    def execute(self, problems, *args):
        with tempfile.TemporaryDirectory() as folder:
            lines = [json.dumps(p, separators=(",", ":")) for p in problems]
            text, _ = invoke(Path(folder), CHECK, *args, turns=lines)
            self.assertEqual(list(Path(folder).iterdir()), [])
        outputs = [json.loads(line) for line in text.splitlines()]
        self.assertEqual(len(outputs), len(problems))
        return outputs

    def test_search_expressions(self):
        with tempfile.TemporaryDirectory() as folder:
            result, _ = invoke(Path(folder), CHECK, "programs")
            self.assertEqual(result.strip(), "168")

    def test_automatic_rollback_on_divergence_or_more_work(self):
        with tempfile.TemporaryDirectory() as folder:
            result, _ = invoke(Path(folder), CHECK, "fallback")
            self.assertEqual(result.strip(), "ok")

    def test_private_pool_reuses_all_shapes_across_regions(self):
        # Change every cell pattern on the reverse pass. Reuse depends only
        # on the shape and kernel, including after a budget exhaustion.
        shapes = [(n, width) for n in range(1, 13) for width in range(1, 9)]
        tasks = []
        expected = []
        compiled = hits = 0
        for warm, order in enumerate((shapes, reversed(shapes))):
            for n, width in order:
                rows = [[(i + j) % (2 + j % 3) if warm else i for j in range(width)] for i in range(n)]
                problem = dict(rows=rows, targets=[i % 3 if warm else 0 for i in range(n)], budget=1)
                tasks.append(problem)
                compiled += 0 if warm else 2
                hits += 5 if warm else 3
                expected.append([reference(problem), [compiled, hits]])
            tasks.append(None)
            expected.append([None, [compiled, hits]])
        self.assertEqual(self.execute(tasks, "pool"), expected)

    def test_all_frozen_problems(self):
        manifest = json.loads(MANIFEST.read_text())
        problems = []
        for seed in manifest["seeds"]:
            for case in cases(seed):
                problems.append({k: case[k] for k in ("rows", "targets", "budget")})
        self.assertEqual(len(problems), 288)
        outputs = self.execute(problems)
        for i, (problem, output) in enumerate(zip(problems, outputs)):
            self.assertEqual(output, reference(problem), i)

        if TIMING:
            with tempfile.TemporaryDirectory() as folder:
                lines = [json.dumps(p, separators=(",", ":")) for p in problems]
                text, _ = invoke(Path(folder), CHECK, "timing", turns=lines)
            report = json.loads(text)
            self.assertEqual(report["steps"], sum(output[2] for output in outputs))
            samples = report.pop("samples")
            for i, name in enumerate(("reference", "native_masks", "softwell_masks", "pooled", "generated")):
                times = [us for mode, us in samples if mode == i]
                self.assertEqual(len(times), 10)
                report[name + "_median_ms"] = statistics.median(times) / 1000
            kernels = report.pop("kernels")
            for i, name in enumerate(("uncached_kernel", "pooled_kernel")):
                times = [us for mode, us in kernels if mode == i]
                self.assertEqual(len(times), 10)
                report[name + "_median_ms"] = statistics.median(times) / 1000
            print(json.dumps(report, sort_keys=True))

    def test_bounds_and_recovery(self):
        one = dict(rows=[[1000000]], targets=[0], budget=1)
        maximum = dict(rows=[[0, 1000000, i, i % 3, 0, 0, i, 1] for i in range(12)],
                       targets=[1000000]*12, budget=3)
        invalid = [None, {}, dict(one, rows=[]), dict(one, rows=[[0]*9]),
                   dict(one, rows=[[0]]*13, targets=[0]*13), dict(one, targets=[1000001])]
        problems = [one] + invalid + [maximum, one]
        self.assertEqual(self.execute(problems),
                         [reference(one)] + [None]*len(invalid) + [reference(maximum), reference(one)])


if __name__ == "__main__":
    unittest.main()
