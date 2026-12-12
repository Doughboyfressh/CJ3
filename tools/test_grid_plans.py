"""Exercise native evidence planning with CHAT and PROCEDURECHECK binaries."""
from itertools import product
import json
from pathlib import Path
import sys
import tempfile
import unittest

from benchmark_costs import invoke
from benchmark_grids import MEASUREMENTS, snapshot

CHAT, CHECK = [Path(sys.argv.pop(1)).resolve() for _ in range(2)]


def bridges(length, count=5):
    """Internally disjoint paths between two hubs, with 2*length-1 cell probes."""
    for i in range(count):
        vertices = ["start", *(f"p{i}-{j}" for j in range(1, length)), "end"]
        for j in range(length):
            a, b = vertices[j:j+2]
            yield f"{b} {a}" if j % 2 else f"{a} {b}"


class GridPlans(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root = Path(work.name)
        (self.root / MEASUREMENTS).mkdir(parents=True)
        (self.root / ".pi-profile").mkdir()
        (self.root / ".pi-profile/active").write_text("1\n")

    def write(self, name, values):
        text = "credits\n" + "".join(f"{v} {k}\n" for k, v in values.items())
        (self.root / MEASUREMENTS / f"{name}.grid").write_text(text)

    def check(self, name):
        return json.loads(invoke(self.root, CHECK, "grid", name, "8192")[0])

    def test_mixed_study_forest_has_uniform_alternative_for_training(self):
        rows = {"a": 3, "b": 17, "c": 43}
        cols = {"v": 7, "w": 13, "x": 31, "y": 53, "z": 67}
        available = {"a": "vwxy", "b": "vwxz", "c": "wxz"}
        values = {f"{r} {c}": rows[r]+cols[c] for r in available for c in available[r]}
        self.write("lesson", values)
        # Ascending ties select a. Chords b w, b x, c x take three edges,
        # but c z needs c w -> a w -> a v -> b v -> b z. Rooting at b
        # supplies all four exercises at width three without dropping any.
        plan = self.check("lesson")
        self.assertEqual(plan["policy"], "bfs row max descending")
        self.assertEqual(plan["width"], 3)
        self.assertEqual(plan["tree"], ["a x", "a y", "b v", "b w", "b x", "b z", "c z"])
        self.assertEqual([k for k, _ in plan["fit"]], ["a v", "a w"])
        self.assertEqual([k for k, _ in plan["tests"]], ["c w", "c x"])
        self.assertIsNotNone(plan["record"])
        for _, path in plan["fit"] + plan["tests"]:
            self.assertEqual(len(path), 3)
            self.assertTrue(set(path).issubset(plan["tree"]))

        # Reordering and falsifying a reserved answer may reject the lesson,
        # but neither may move the test or trigger a new choice of tree.
        changed = dict(reversed(list(values.items())))
        changed["c x"] += 1
        self.write("bad", changed)
        rejected = self.check("bad")
        self.assertIsNone(rejected["record"])
        for key in ("policy", "width", "tree", "fit", "tests"):
            self.assertEqual(rejected[key], plan[key])
        self.assertEqual(snapshot(self.root), {})

        # Ordinary studies still test every chord of the original forest.
        self.write("study", {k: v+9 for k, v in values.items()})
        learned = invoke(self.root, CHAT, turns=["Learn grid search from lesson"])[0]
        self.assertIn("Promoted grid search generation 1", learned)
        reply = invoke(self.root, CHAT, turns=["Study grid study"])[0]
        self.assertIn("cannot verify this grid", reply)

    def test_all_widths_are_planned_before_a_parent_exists(self):
        for length in (2, 3, 4, 5):
            self.write("paths", dict.fromkeys(bridges(length), 11))
            plan = self.check("paths")
            self.assertEqual(plan["policy"], "bfs row max ascending")
            self.assertEqual(plan["width"], 2*length-1)
            self.assertEqual((len(plan["fit"]), len(plan["tests"])), (2, 2))
        # These sparse tables also need a change of side or degree.
        for columns, policy, width in [
                (["abd", "abc", "bcd", "bd"], "bfs column max ascending", 3),
                (["acd", "bc", "abd", "abd"], "bfs row min descending", 5)]:
            self.write("paths", {f"{r} {c}": 11 for r, cols in zip("abcd", columns) for c in cols})
            plan = self.check("paths")
            self.assertEqual((plan["policy"], plan["width"]), (policy, width))
        self.assertEqual(snapshot(self.root), {})

    def test_insufficient_mixed_and_overlong_exercises_are_rejected(self):
        dense = [f"{r} {c}" for r, c in product("abc", "xyz")]
        # Every tree of the isolated six-cycle adds a five-cell exercise.
        # The dense component cannot supply a reason to discard it.
        for settings in [bridges(3, 4), bridges(6), dense + list(bridges(3, 2))]:
            self.write("invalid", dict.fromkeys(settings, 11))
            self.assertIsNone(self.check("invalid"))


if __name__ == "__main__":
    unittest.main()
