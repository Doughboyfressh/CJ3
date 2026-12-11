"""Run against a compiled native chat binary. Every test uses a fresh directory."""
from pathlib import Path
import random
import re
import subprocess
import sys
import tempfile
import unittest


CHAT = Path("out/chat.exe" if sys.platform == "win32" else "out/chat").resolve()


class NeuronEvolution(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        (self.root / "out").mkdir()
        self.log = self.root / "out/chat_neuron.log"

    def chat(self, *lines):
        return subprocess.run(
            [CHAT], input="\n".join(lines) + "\n", cwd=self.root, timeout=15,
            text=True, capture_output=True, check=True,
        ).stdout

    def replay(self, rows):
        self.log.write_bytes(rows.encode("ascii"))
        return self.chat("Neuron evolution")

    def test_real_feedback_and_restart(self):
        turns = ["Teach curve ramp 0=0 4=4"]
        for i in range(16):
            turns += ["Curve ramp at 2", f"Teach curve ramp 2={3-i%2}",
                      "Plan goal 1 using events press", "0", "0", "0", "Cancel plan"]
        report = self.chat(*turns, "Neuron evolution")
        self.assertEqual(self.log.read_bytes(), b"@curve\n1\n@plan\n0\n" * 16)
        self.assertTrue(report.endswith(self.chat("Neuron evolution")))
        self.assertIn("Tagged observations 32, splits 1, merges 0.", report)
        self.assertIn("shared 325411, adaptive 325411.", report)
        self.assertIn("Shared surprise estimate: 440/1024.", self.chat("Neuron status"))

    def test_block_boundary_and_merge(self):
        pair = "@curve\n1\n@plan\n0\n"
        self.assertIn("predictor shared", self.replay(pair * 15 + "@curve\n1\n"))
        result = self.replay(pair * 16)
        self.assertIn("predictor split", result)
        # The first split cannot improve any prediction in the first two blocks.
        self.assertRegex(result, r"shared (\d+), adaptive \1\.")
        result = self.replay(pair * 64 + "@curve\n0\n@plan\n0\n" * 64)
        self.assertIn("predictor shared", result)
        self.assertIn("splits 1, merges 1.", result)
        self.assertIn("shared 164719, adaptive 49493.", result)

    def test_null_controls(self):
        self.assertIn("splits 0", self.replay("@curve\n1\n" * 64))
        result = self.replay("@curve\n0\n@plan\n0\n" * 128)
        self.assertIn("splits 0", result)
        self.assertIn("shared 2237, adaptive 2237.", result)
        rng = random.Random(126)
        rows = "".join(f"@{d}\n{int(rng.random() < .5)}\n"
                       for _ in range(128) for d in ("curve", "plan"))
        self.assertIn("splits 0", self.replay(rows))

    def test_noisy_stream(self):
        rng = random.Random(126)
        rows = "".join(f"@{d}\n{int(rng.random() < p)}\n"
                       for _ in range(128) for d, p in (("curve", .9), ("plan", .1)))
        result = self.replay(rows)
        self.assertIn("splits 1, merges 0.", result)
        self.assertIn("shared 317258, adaptive 115154.", result)

    def test_random_order(self):
        # Development used seeds 0..99. Keep different streams for reporting.
        # Compare with both a shared unit and two permanently separate units.
        for name, rate in (("distinct", .9), ("moderate", .75), ("noise", .5), ("change", .9)):
            shared = adaptive = fixed = splits = wins = losses = 0
            for seed in range(100, 200):
                rng = random.Random(seed)
                rows = []
                estimates = {"curve": 512, "plan": 512, "shared": 512}
                reference = separate = 0
                for i in range(256):
                    domain = rng.choice(("curve", "plan"))
                    p = rate if domain == "curve" else 1 - rate
                    if name == "change" and i >= 128:
                        p = .5
                    bit = int(rng.random() < p)
                    rows.append(f"@{domain}\n{bit}\n")
                    reference += (estimates["shared"] - 1024 * bit) ** 2
                    separate += (estimates[domain] - 1024 * bit) ** 2
                    for key in ("shared", domain):
                        estimates[key] = (3 * estimates[key] + 1024 * bit + 2) // 4
                report = self.replay("".join(rows))
                match = re.search(r"shared (\d+), adaptive (\d+)\.", report)
                self.assertIsNotNone(match, report)
                base, trial = map(int, match.groups())
                self.assertEqual(base, reference * 1000000 // (256 * 1024**2))
                shared += base
                adaptive += trial
                fixed += separate * 1000000 // (256 * 1024**2)
                splits += "splits 0," not in report
                wins += trial < base
                losses += trial > base
            print(f"{name}: mean squared error shared {shared/1e8:.6f}, "
                  f"adaptive {adaptive/1e8:.6f}, fixed pair {fixed/1e8:.6f}. "
                  f"Per 100 streams, {splits} split, {wins} improved, {losses} regressed.")
            if name == "noise":
                self.assertLessEqual(splits, 5)
            if name == "distinct":
                self.assertLess(adaptive, shared)
                self.assertGreaterEqual(wins, 90)

    def test_opt_in_routes_both_gates(self):
        self.replay("@curve\n1\n@plan\n0\n" * 16)
        self.chat("Teach curve ramp 0=0 4=4")
        turn = "Curve ramp at 2"
        self.assertNotIn("check it", self.chat(turn))
        self.assertIn("check it", self.chat("Neuron trial on", turn))
        self.assertNotIn("check it", self.chat("Neuron trial on", "Neuron trial off", turn))
        self.assertNotIn("check it", self.chat(turn))
        self.replay("@curve\n0\n@plan\n1\n" * 16 + "@curve\n0\n")
        plan = ["Plan goal 1 using events press", "0", "0"]
        self.assertIn("Goal unreachable", self.chat(*plan))
        self.assertIn("plan press press", self.chat("Neuron trial on", *plan, "1"))
        self.assertIn("Session trial off", self.chat("Neuron evolution"))

    def test_legacy_and_truncated_log(self):
        self.replay("1\n@curve\nbad\n1\n0\n@plan")
        self.assertIn("Shared surprise estimate: 552/1024.", self.chat("Neuron status"))
        self.assertIn("No tagged observations", self.chat("Neuron evolution"))
        self.chat("Teach curve ramp 0=0 4=4", "Curve ramp at 2", "Teach curve ramp 2=3")
        self.assertIn("curve 640, plan 512.", self.chat("Neuron evolution"))

    def test_active_profile(self):
        profile = self.root / ".pi-profile"
        profile.mkdir()
        (profile / "active").write_bytes(b"1\n")
        self.chat("Teach curve ramp 0=0 4=4", "Curve ramp at 2", "Teach curve ramp 2=3")
        self.assertFalse(self.log.exists())
        self.assertEqual((profile / self.log.name).read_bytes(), b"@curve\n1\n")
        self.assertIn("curve 640, plan 512.", self.chat("Neuron evolution"))


if __name__ == "__main__":
    if len(sys.argv) > 1:
        CHAT = Path(sys.argv.pop(1)).resolve()
    unittest.main(verbosity=2)
