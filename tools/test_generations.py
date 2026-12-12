"""Exercise saved search procedures using public lessons and fresh prices."""
import json
from pathlib import Path
from itertools import product
import random
import shutil
import sys
import tempfile
import unittest

from benchmark_costs import invoke
from benchmark_generations import BENCHES, ROOT, snapshot
from benchmark_grammar import install

CHAT, CHECK = [Path(sys.argv.pop(1)).resolve() for _ in range(2)]
EVOLVE = "Evolve transition search"
SHOW = "Transition procedures"
UNDO = "Rollback transition search"


class Generations(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root = Path(work.name)
        self.folder = self.root / BENCHES
        shutil.copytree(ROOT / BENCHES, self.folder)
        self.profile = self.root / ".pi-profile"
        self.profile.mkdir()
        (self.profile / "active").write_text("1\n")
        self.program = self.profile / "transition_programs.state"
        self.rng = random.Random(87001)

    def chat(self, *turns):
        return invoke(self.root, CHAT, turns=turns)[0]

    def study(self):
        output = self.chat("Study transitions for polisher", "Study transitions for loom")
        self.assertEqual(output.count("Verified the transition program"), 2)

    def search(self, name="target", budget=1000000):
        before = snapshot(self.root)
        raw = invoke(self.root, CHECK, "strategy", name, "adaptive", str(budget))[0]
        self.assertEqual(before, snapshot(self.root))
        result = json.loads(raw)
        record, samples = result["record"], result["samples"]
        self.assertLessEqual(record["tried"], 8192)
        self.assertLessEqual(len(samples), 12)
        if record["tree"]:
            self.assertFalse(record["timing"]["expired"])
            self.assertEqual(record["checks"], [x[0] for x in samples[-2:]])
            self.assertTrue(all(pred == [actual] for _, pred, actual in samples[-2:]))
        else:
            self.assertEqual(len(samples), 2)
        return record

    def test_parent_replay_rollback_and_new_unseen_meters(self):
        self.assertIn("No new procedure", self.chat(EVOLVE))
        self.assertFalse(self.program.exists())
        self.study()
        self.assertIn("generation 1.", self.chat(EVOLVE))
        first = self.program.read_bytes()
        self.assertIsNone(self.search("tumbler")["tree"])
        self.assertIn("generation 2.", self.chat(EVOLVE))
        second = self.program.read_bytes()
        self.assertIn("No new procedure", self.chat(EVOLVE))
        self.assertEqual(second, self.program.read_bytes())
        # All six previously missed shapes, new devices, shuffled rows
        # and two independent price draws each. Nothing enters the journal.
        for mask in ("aaaaabbbb", "aaabbbbb", "aaaabbbbb", "aaabbbbbb", "aabbbbbbb", "aabbbbbb"):
            plans = []
            for _ in range(2):
                _, _, truth = install(self.folder, self.rng, "target", ("load", "wrap"), mask)
                record = self.search()
                self.assertEqual(record["generation"], 2)
                self.assertTrue(record["derived"])
                self.assertEqual(record["tree"][2], truth)
                plans.append(record["tree"][1])
            self.assertEqual(*plans)
        self.assertTrue(self.search(budget=1)["timing"]["expired"])
        install(self.folder, self.rng, "target", ("load", "wrap"), "abbbba")
        self.assertEqual(self.search()["timing"]["route"], "closed")
        self.assertIn("generation 1.", self.chat(UNDO))
        self.assertEqual(first, self.program.read_bytes())
        self.assertIsNone(self.search("tumbler")["tree"])
        self.chat(EVOLVE)
        self.assertEqual(second, self.program.read_bytes())

    def test_rollback_after_losing_the_last_teacher_requires_an_intact_history(self):
        self.study()
        self.chat(EVOLVE, EVOLVE, "Study transitions for pinwheel")
        second = self.program.read_bytes()
        self.assertIn("generation 3.", self.chat(EVOLVE))
        third = self.program.read_bytes()
        (self.folder / "pinwheel.jobs").unlink()
        self.assertIn("could not verify", self.chat(SHOW))
        self.program.write_bytes(third + b"!")
        self.assertIn("could not verify", self.chat(UNDO))
        self.assertEqual(self.program.read_bytes(), third + b"!")
        self.program.write_bytes(third)
        self.assertIn("Restored transition search generation 2.", self.chat(UNDO))
        self.assertEqual(self.program.read_bytes(), second)

    def test_third_generation_retains_earlier_probes(self):
        self.study()
        self.chat(EVOLVE, EVOLVE, "Study transitions for pinwheel")
        self.assertIn("generation 3.", self.chat(EVOLVE))
        self.assertIn("swap to cancel ba", self.chat(SHOW))
        for mask in ("aaaaab", "aaabbbbbb", "aababbb", "aabab", "abaabbb"):
            _, _, truth = install(self.folder, self.rng, "target", ("mill", "oil"), mask)
            record = self.search()
            self.assertEqual(record.get("generation"), 3, mask)
            self.assertEqual(record["tree"][2], truth)
        # The shortest cancellation for this shape needs sixteen leaves
        # per side. The production limit stays at fifteen.
        install(self.folder, self.rng, "target", ("mill", "oil"), "abaabb")
        self.assertNotIn("generation", self.search())
        self.assertIn("No new procedure", self.chat(EVOLVE))
        self.assertIn("generation 2.", self.chat(UNDO))
        self.assertNotIn("Generation 3", self.chat(SHOW))

    def test_demo_reopens_stalled_search_and_checks_fresh_predictions(self):
        turns = (ROOT / "examples/evolve-transitions.in").read_text().splitlines()
        output = self.chat(*turns)
        self.assertEqual(output.count("Promoted transition search"), 3)
        self.assertIn("No complete measurement operator", output)
        self.assertIn("Cost research on tumbler.", output)
        self.assertIn("Used transition search generation 2.", output)
        self.assertIn("Estimated cost 364 minutes.", output)
        self.assertIn("Estimated cost 204 minutes.", output)
        self.assertEqual(output.count("two fresh challenges"), 5)
        before = snapshot(self.root)
        output = self.chat("Imagine: Predict cost for twisting | wind turn wind", "Why?")
        self.assertIn("Generated by transition search generation 3.", output)
        self.assertIn("78 + 54 + 72 = 204", output)
        self.assertEqual(snapshot(self.root), before)

    def test_no_self_teaching_corruption_or_stale_reuse(self):
        self.study()
        self.chat(EVOLVE, EVOLVE, "Study transitions for tumbler")
        self.assertIn("No new procedure", self.chat(EVOLVE))
        for name in ("polisher", "loom"):
            lesson = self.profile / f"cost_{name}.state"
            data = lesson.read_bytes()
            lesson.unlink()
            self.assertIn("could not verify", self.chat(SHOW))
            lesson.write_bytes(data)
        # A target's own measured result still stands after losing a source.
        source = self.folder / "polisher.jobs"
        original = source.read_bytes()
        source.write_bytes(original.replace(b"4 sand\n", b"5 sand\n"))
        self.assertIn("could not verify", self.chat(SHOW))
        self.assertIn("Estimated cost 364 minutes.", self.chat("Imagine: Predict cost for tumbler | rinse dry rinse"))
        source.write_bytes(original)
        self.assertIn("Generation 2", self.chat(SHOW))
        damaged = self.program.read_bytes()[:-3]
        self.program.write_bytes(damaged)
        self.assertIn("could not verify", self.chat(EVOLVE))
        self.assertEqual(self.program.read_bytes(), damaged)
        self.assertNotIn("generation", self.search("lathe"))

    def test_unseen_three_control_meter_continues_after_twelve_readings(self):
        self.study()
        self.chat(EVOLVE, EVOLVE)
        events = ("paint", "trim", "file")
        initial = dict(zip(events, self.rng.sample(range(1, 60), 3)))
        costs = dict(zip(product(events, repeat=2), self.rng.sample(range(1, 200), 9)))

        def total(path):
            return initial[path[0]] + sum(costs[pair] for pair in zip(path, path[1:]))

        paths = [(e,) for e in events]
        paths += [(a,)*3 + (b,)*5 for a, b in product(events, repeat=2)]
        paths += [("paint", "file", "paint"), ("trim", "paint", "trim"), ("file", "trim", "file")]
        lines = ["minutes " + " ".join(events)] + [f"{total(p)} " + " ".join(p) for p in paths]
        (self.folder / "custom.jobs").write_text("\n".join(lines) + "\n")
        first = self.chat("Study transitions for custom")
        self.assertIn("Used transition search generation 2.", first)
        self.assertIn("More readings needed.", first)
        self.assertEqual(first.count("Measured "), 12)
        self.assertIn("need a verified", self.chat("Imagine: Predict cost for custom | trim file"))
        second = self.chat("Study transitions for custom")
        self.assertIn("two fresh challenges", second)
        self.assertEqual(second.count("Test on "), 2)
        for path in product(events, repeat=2):
            result = self.chat("Imagine: Predict cost for custom | " + " ".join(path))
            self.assertIn(f"Estimated cost {total(path)} minutes.", result)

    def test_counterexample_prevents_admission(self):
        self.study()
        self.chat(EVOLVE, EVOLVE)
        table = self.folder / "tumbler.jobs"
        # Perturb every closed challenge, leaving every formula input intact.
        lines = table.read_text().splitlines()
        for i, line in enumerate(lines):
            fields = line.split()
            if len(fields) == 7:
                lines[i] = " ".join([str(int(fields[0]) + 1)] + fields[1:])
        table.write_text("\n".join(lines) + "\n")
        result = self.chat("Study transitions for tumbler", "Imagine: Predict cost for tumbler | dry rinse")
        self.assertIn("contradict the transition model", result)
        self.assertIn("need a verified meter program", result)


if __name__ == "__main__":
    unittest.main()
