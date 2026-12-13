"""Check the native batch planner against all minimum-lift packings."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


CHECK = Path(sys.argv.pop(1)).resolve() if __name__ == "__main__" else None


def simulate(loads):
    # Reach once. Lower and release between crates cost time only.
    energy, fatigue, heat = 98, 2, 21
    for index, load in enumerate(loads):
        rests = 0
        # The feedback controller can pause before gripping or after it.
        for cost in (1, 2 + 2 * load):
            while energy < 50 or fatigue > 25 or heat > 35:
                energy = min(100, energy + 30)
                fatigue = max(0, fatigue - 30)
                heat = max(20, heat - 12)
                rests += 1
            energy -= cost
            fatigue += cost
            heat += (cost + 2) // 3
        fatigue += load
        # Instructions retired on the reach, grip, lift and rest paths.
        steps = (15 if index == 0 else 0) + 10 + 9 + 4 * rests
        yield dict(load=load, before=1, result="lifted", energy=energy,
                   fatigue=fatigue, temperature=heat, rests=rests, steps=steps)


def packings(limit, total, count):
    if count == 1:
        yield (total,)
        return
    for load in range(max(1, total - (count - 1) * limit), min(limit, total - count + 1) + 1):
        for tail in packings(limit, total - load, count - 1):
            yield (load,) + tail


@unittest.skipUnless(CHECK, "supply the native bodyworkcheck executable")
class BodyWork(unittest.TestCase):
    def runs(self, cases):
        lines = "".join(json.dumps(case) + "\n" for case in cases)
        with tempfile.TemporaryDirectory() as root:
            data = subprocess.check_output([CHECK], cwd=root, input=lines, text=True, timeout=90)
            self.assertEqual(list(Path(root).iterdir()), [])
        results = list(map(json.loads, data.splitlines()))
        self.assertEqual(len(results), len(cases))
        return results

    def test_continuous_work_and_recovery(self):
        cases = [([cap, cap], total, cap) for cap in range(1, 13) for total in range(1, 49)]
        planned = baseline = 0
        for ((limit, _), total, _), run in zip(cases, self.runs(cases)):
            with self.subTest(limit=limit, total=total):
                count = (total + limit - 1) // limit
                loads = run["loads"]
                self.assertEqual(len(loads), count)
                self.assertEqual(sum(loads), total)
                self.assertTrue(all(1 <= n <= limit for n in loads))
                expected = list(simulate(loads))
                self.assertEqual(run["events"], expected)
                rests = sum(e["rests"] for e in expected)
                self.assertEqual(run["rests"], rests)
                self.assertEqual(run["steps"], sum(e["steps"] for e in expected))
                self.assertEqual(run["actions"], 4 * count - 1 + rests)
                last = run["scene"]
                self.assertEqual(last["tick"], run["actions"])
                self.assertEqual((last["raised"], last["effort"]), (1, loads[-1]))
                for field in ("energy", "fatigue", "temperature"):
                    self.assertEqual(last[field], expected[-1][field])

                # Include alternatives that split the remainder across several crates.
                best = min(sum(e["rests"] for e in simulate(p))
                           for p in packings(limit, total, count))
                self.assertEqual(rests, best)
                first = [limit] * (count - 1) + [total - (count - 1) * limit]
                baseline += sum(e["rests"] for e in simulate(first))
                planned += rests
        self.assertLess(planned, baseline)
        print(f"Body work over {len(cases)} batches, {planned} rests vs {baseline} full-first")

    def test_only_confirmed_strength_guides_planning(self):
        for lower, total in [(1, 48), (3, 17), (6, 13), (8, 23), (11, 38)]:
            exact, uncertain, stronger = self.runs([
                ([lower, lower], total, lower), ([lower, 12], total, lower),
                ([lower, 12], total, 12)])
            self.assertIsNotNone(exact)
            self.assertEqual(exact, uncertain)
            self.assertEqual(exact, stronger)

    def test_abstention_invalid_inputs_and_overload(self):
        cases = [([0, 12], 1, 6), ([4, 3], 1, 6), ([6, 13], 1, 6),
                 ([6, 6], 0, 6), ([6, 6], 49, 6), ([6, 6], 6, 5)]
        self.assertEqual(self.runs(cases), [None] * len(cases))


if __name__ == "__main__":
    unittest.main()
