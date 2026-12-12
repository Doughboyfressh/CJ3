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

    def test_learn_from_chat_and_retire_without_rewriting_history(self):
        turns = ["Teach curve ramp 0=0 4=4"]
        for i in range(64):
            turns += ["Curve ramp at 2", f"Teach curve ramp 2={3-i//2%2}"]
        report = self.chat(*turns, "Neuron evolution")
        self.assertIn("Curve active using last curve", report)
        self.assertTrue(report.endswith(self.chat("Neuron evolution")))
        self.assertEqual(self.log.read_bytes(), b"@curve\n1\n@curve\n0\n"*32)
        # At 440 the parent would not ask. The promoted rule changes the
        # check while leaving the actual numeric answer untouched.
        self.assertIn("440/1024", self.chat("Neuron status"))
        self.assertIn("3. Can you check it?", self.chat("Curve ramp at 3"))
        self.assertNotIn("check it", self.chat("Neuron trial off", "Curve ramp at 3"))
        self.assertIn("check it", self.chat("Curve ramp at 3"))
        self.assertNotIn("check it", self.chat("Curve ramp at 2"))
        changed = self.chat(*(["Curve ramp at 2", "Teach curve ramp 2=2"]*3),
                            "Neuron evolution")
        self.assertIn("promoted 1, retired 1", changed)
        self.assertTrue(changed.endswith(self.chat("Neuron evolution")))
        self.assertNotIn("check it", self.chat("Curve ramp at 3"))

    def test_frozen_rule_needs_two_future_blocks(self):
        pair = "@curve\n1\n@curve\n0\n"
        for n in [32, 48, 63, 64, 96]:
            rows = pair*(n//2) + ("@curve\n1\n" if n%2 else "")
            report = self.replay(rows)
            self.assertIn("outputs [963, 56]/1024", report)
            if n < 64:
                self.assertIn(f"Curve validating {n-32}/32", report)
                self.assertNotIn("Curve active", report)
            else:
                self.assertIn("Curve active", report)
        self.assertIn("After promotion on 32 observations", report)
        self.assertIn("MSE in millionths 3269 vs shared 326372", report)
        failed = self.replay(pair*24 + "@curve\n0\n"*16)
        self.assertIn("promoted 0, retired 0, rejected 1", failed)

    def test_generated_two_input_function_and_shuffled_control(self):
        # A change between the last two plan bits predicts a curve error.
        # Neither bit by itself specifies the answer. Score on later events.
        rng = random.Random(0)
        bits = [rng.randrange(2) for _ in range(100)]
        errors = [a ^ b for a, b in zip(bits, bits[1:])]

        def stream(values):
            return f"@plan\n{bits[0]}\n" + "".join(
                f"@plan\n{b}\n@curve\n{y}\n" for b, y in zip(bits[1:], values)
            )

        result = self.replay(stream(errors))
        self.assertIn("Curve active using last plan and previous plan", result)
        loss = re.search(r"After promotion on 35 observations, MSE in millionths (\d+) vs shared (\d+)", result)
        self.assertIsNotNone(loss)
        self.assertLess(int(loss[1]), int(loss[2])//4)
        for _ in range(20):
            rng.shuffle(errors)
            self.assertNotIn("promoted 1", self.replay(stream(errors)))

    def test_repeated_transfer_noise_and_reversal(self):
        # Each replay starts from a fresh journal. The second half can
        # violate the learned dependency even if early validation passed.
        for seed in range(2100, 2120):
            rng = random.Random(seed)
            events = [rng.randrange(2) for _ in range(161)]
            errors = [a ^ b for a, b in zip(events, events[1:])]

            def curve_report(values):
                stream = f"@plan\n{events[0]}\n" + "".join(
                    f"@plan\n{event}\n@curve\n{value}\n"
                    for event, value in zip(events[1:], values)
                )
                return next(row for row in self.replay(stream).splitlines()
                            if row.startswith("Curve "))

            self.assertIn("active using last plan and previous plan", curve_report(errors))
            noise = [rng.randrange(2) for _ in errors]
            self.assertIn("promoted 0,", curve_report(noise))
            flipped = errors[:96] + [1-bit for bit in errors[96:]]
            self.assertNotIn("Curve active", curve_report(flipped))

    def test_planner_rule_requests_a_witness_but_cannot_invent_one(self):
        self.replay("@plan\n1\n@plan\n0\n"*32)
        turn = ["Plan goal 1 using events press", "0", "0"]
        self.assertIn("Goal unreachable", self.chat("Neuron trial off", *turn))
        self.assertIn("outcome after press press?", self.chat(*turn))
        self.assertNotIn("plan press press", self.chat(*turn, "0"))
        self.replay("@plan\n1\n@plan\n0\n"*32)
        self.assertIn("plan press press", self.chat(*turn, "1"))

    def test_delayed_correction_is_not_scored_against_future_inputs(self):
        self.replay("1\n")
        result = self.chat("Teach curve ramp 0=0 4=4", "Curve ramp at 2",
                           "Plan goal 1 using events press", "0", "0", "0",
                           "Cancel plan", "Teach curve ramp 2=4", "Neuron evolution")
        self.assertEqual(self.log.read_bytes(), b"1\n@plan\n0\n@late-curve\n1\n")
        self.assertIn("Delayed feedback excluded from rule scoring 1.", result)
        self.assertIn("Curve learning 0/32", result)
        self.assertIn("Plan learning 1/32", result)
        self.assertTrue(result.endswith(self.chat("Neuron evolution")))

    def test_learned_memory_update_transfers_across_sources(self):
        # The parity of the complete stock history predicts a math error.
        # Three independent updates between labels defeat a two-lag lookup.
        rng = random.Random(0)
        state = 0
        rows = []
        for _ in range(96):
            for _ in range(3):
                bit = rng.randrange(2)
                rows.append(f"@stock\n{bit}\n")
                state ^= bit
            rows.append(f"@math\n{state}\n")
        report = self.replay("".join(rows))
        self.assertIn("Math active using stock memory, update [0, 1, 1, 0]",report)
        loss = re.search(r"After promotion on 32 observations, MSE in millionths (\d+) vs shared (\d+)",report)
        self.assertIsNotNone(loss)
        self.assertLess(int(loss[1]),int(loss[2])//10)
        self.assertEqual(report,self.chat("Neuron evolution"))
        # Advancing the learned memory changes a real question. A second
        # flip restores the first decision without changing the answer.
        steps = [f"Example: pack {a} crates with {b} extras => {(a+b)*b}"
                 for a,b in [(2,3),(3,4),(4,2),(5,3),(6,4),(7,2)]]
        self.chat(*steps)
        ask = "pack 11 crates with 7 extras"
        for flip in [0,1,0]:
            result = self.chat(ask)
            self.assertTrue(result.startswith("126\n"))
            self.assertEqual("Can you check" in result,bool(state ^ flip))
            self.assertNotIn("Can you check",self.chat("Neuron trial off",ask))
            with self.log.open("ab") as f:
                f.write(b"@stock\n1\n")

    def test_live_inventory_check_and_math_observations(self):
        self.replay("@stock\n1\n@stock\n0\n"*32)
        reply = self.chat("I have 20 apples", "2 apples were sold", "I have 18 apples",
                          "3 apples were sold", "I have 15 apples", "4 apples were sold",
                          "I have 11 apples", "Neuron evolution")
        self.assertIn("11 apples available. Can you check",reply)
        self.assertTrue(self.log.read_bytes().endswith(b"@stock\n0\n"))
        prior = self.log.read_bytes()
        steps = [f"Example: pack {a} crates with {b} extras => {(a+b)*b}"
                 for a,b in [(2,3),(3,4),(4,2),(5,3),(6,4),(7,2)]]
        self.chat(*steps, "pack 2 crates with 3 extras", steps[0], "Imagine: pack 9 crates with 3 extras")
        self.assertEqual(self.log.read_bytes(),prior)
        self.chat("pack 11 crates with 7 extras", "Example: pack 11 crates with 7 extras => 126")
        self.assertEqual(self.log.read_bytes(),prior+b"@math\n0\n")
        self.assertIn("Math learning 1/32",self.chat("Neuron evolution"))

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
