"""Reproduce the three frozen probe trials with the native chat and checker."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import unittest

from benchmark_probes import ceiling, challenge, replay
from probe_trials.suite import cases


CHAT, CHECK = [Path(sys.argv.pop(1)).resolve() for _ in range(2)]
HERE = Path(__file__).resolve().parent
TRIALS = HERE / "probe_trials"


class FrozenTrials(unittest.TestCase):
    def test_separate_submission(self):
        # The additional agent received only the anonymous problems in
        # manifest order. Preserve and regrade its actual submitted trees.
        manifest = json.loads((TRIALS / "frozen.json").read_text())
        answers = (TRIALS / "answers.jsonl").read_bytes()
        self.assertEqual(hashlib.sha256(answers).hexdigest(),
                         "e3387329a11ef2dba3103622e11fa3c81ce667a9ab2f29c73a52910f9d8086f3")
        lines = answers.splitlines()
        self.assertEqual(len(lines), len(manifest["seeds"]) * manifest["cases_per_seed"])
        inputs = hashlib.sha256()
        i = 0
        for seed in manifest["seeds"]:
            for raw in cases(seed):
                _, problem = challenge(raw)
                inputs.update((json.dumps(problem, separators=(",", ":")) + "\n").encode())
                solved, cost = replay(**problem, tree=json.loads(lines[i]))
                self.assertEqual((len(solved), -cost), ceiling(**problem), i)
                i += 1
        self.assertEqual(i, len(lines))
        self.assertEqual(inputs.hexdigest(), "d4e6a4d1edf730496bf9c442d792331bb114dc4015c596364c3bdfe2e0536932")

    def test_transfer(self):
        manifest = json.loads((TRIALS / "frozen.json").read_text())
        for name, digest in manifest["sha256"].items():
            self.assertEqual(hashlib.sha256((TRIALS / name).read_bytes()).hexdigest(), digest, name)
        command = [sys.executable, "-B", HERE / "benchmark_probes.py", CHAT, CHECK,
                   "--suite", TRIALS / "suite.py",
                   "--competitor", TRIALS / "competitor1.py",
                   "--competitor", TRIALS / "competitor2.py"]
        for seed in manifest["seeds"]:
            with self.subTest(seed=seed):
                report = json.loads(subprocess.check_output(command + ["--seed", str(seed)], timeout=120))
                self.assertEqual(report["overall"]["cases"], manifest["cases_per_seed"])
                self.assertEqual(set(report["families"]), {"freight", "solar", "tram", "workshops"})
                for family, stats in report["families"].items():
                    self.assertEqual(stats["cases"], 24)
                    for arm in ("learned", "competitor_1", "competitor_2"):
                        self.assertEqual(stats["methods"][arm]["optimal_cases"], stats["cases"], (family, arm))
                    self.assertEqual(stats["learned_vs"]["parent"]["losses"], 0)
                results = report["overall"]["methods"]
                self.assertGreater(results["learned"]["resolved"], results["parent"]["resolved"])
                print("Probe trial", seed, results, flush=True)


if __name__ == "__main__":
    unittest.main()
