"""Grid induction, independent readings, transfer and refusal via native Pi."""
import hashlib
from itertools import product
import json
from operator import add, mul
from pathlib import Path
import random
import shutil
import struct
import sys
import tempfile
import unittest

from benchmark_costs import invoke
from benchmark_grids import device, evaluate, MEASUREMENTS, snapshot, train

ROOT = Path(__file__).resolve().parents[1]
CHAT, CHECK = [Path(sys.argv.pop(1)).resolve() for _ in range(2)]
FIRST = "Learn grid search from studio"
NEXT = "Learn grid search from lofts"
STUDY = "Study grid rentals"
ASK = "Predict grid rentals | maple friday"
UNDO = "Rollback grid search"


class Grids(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root = Path(work.name)
        self.tables = self.root / MEASUREMENTS
        shutil.copytree(ROOT / MEASUREMENTS, self.tables)
        self.profile = self.root / ".pi-profile"
        self.profile.mkdir()
        (self.profile / "active").write_text("1\n")
        self.program = self.profile / "grid_search.state"
        self.study = self.profile / "grid_table_rentals.state"

    def chat(self, *lines):
        return invoke(self.root, CHAT, turns=lines)[0].removesuffix("Goodbye. I know 0 facts.\n")

    def check(self, name, cap):
        return json.loads(invoke(self.root, CHECK, "grid", name, str(cap))[0])

    def test_demo_restart_estimate_and_explanation(self):
        output = self.chat(*(ROOT / "examples/grid-search.in").read_text().splitlines())
        self.assertEqual(output.count("Promoted grid search generation"), 2)
        self.assertIn("192 trials", output)
        self.assertIn("18 trials", output)
        self.assertIn("cannot verify this grid", output)
        self.assertIn("Verified grid rentals with generation 2", output)
        self.assertIn("Used maple dawn, elm dawn, elm dusk, oak dusk, oak tuesday, cypress tuesday, cypress friday", output)
        self.assertNotIn("maple friday", (self.tables / "rentals.grid").read_text())
        before = {p.name: p.read_bytes() for p in self.profile.iterdir()}
        for prefix in ("", "Imagine: "):
            self.assertEqual(self.chat(prefix+ASK), "Estimated 67 credits.\n")
        self.assertIn("Measured 45 credits.", self.chat("Predict grid rentals | maple dawn"))
        self.assertEqual(before, {p.name: p.read_bytes() for p in self.profile.iterdir()})

    def test_train_and_holdouts_never_overlap_or_survive_incomplete_search(self):
        for name, turn, width, cap in [("studio", FIRST, 3, 192), ("lofts", NEXT, 5, 18)]:
            before = snapshot(self.root)
            plan = self.check(name, cap)
            self.assertEqual(plan["record"]["tried"], cap)
            self.assertEqual(len(plan["tests"]), 2)
            self.assertGreaterEqual(len(plan["fit"]), 2)
            labels = [key for key, _ in plan["fit"] + plan["tests"]]
            self.assertTrue(set(labels).isdisjoint(plan["tree"]))
            for _, path in plan["fit"] + plan["tests"]:
                self.assertEqual(len(path), width)
                self.assertTrue(set(path).issubset(plan["tree"]))
            self.assertIsNone(self.check(name, cap-1)["record"])
            self.assertEqual(snapshot(self.root), before)
            table = self.tables / f"{name}.grid"
            original = table.read_text()
            for key, actual in plan["record"]["checks"]:
                table.write_text(original.replace(f"{actual} {key}\n", f"{actual+1} {key}\n"))
                failed = self.check(name, cap)
                self.assertIsNone(failed["record"])
                for field in ("tree", "fit", "tests"):
                    self.assertEqual(failed[field], plan[field])
                self.assertIn(f"predicted {actual} and measured {actual+1}", self.chat(turn))
                self.assertEqual(snapshot(self.root), before)
            table.write_text(original)
            self.assertIn("Promoted grid search generation", self.chat(turn))

    def test_new_geometries_prices_components_and_law_families(self):
        for law in (add, mul):
            rng = random.Random(f"independent:{law.__name__}")
            labels = set()
            profiles = train(self.root / law.__name__, CHAT, rng, labels, law)
            guide = invoke(profiles[2], CHAT, turns=["Grid procedure"])[0]
            self.assertIn(" // " if law == mul else " - ", guide)
            for shape in ("dense", "six_paths_3", "four_paths_4"):
                grid, tests = device(rng, labels, law, shape, target=True)
                for i, profile in enumerate(profiles):
                    with self.subTest(law=law.__name__, shape=shape, generation=i):
                        unique = self.root / f"{law.__name__}-{shape}-{i}"
                        shutil.copytree(profile, unique)
                        counts, solved = evaluate(unique, CHAT, grid, tests)
                        self.assertEqual(counts["wrong"], 0)
                        self.assertEqual(counts["controls_declined"], 2)
                        expected = {3, 5, 7, 9} if i == 2 else ({3} if i and shape == "dense" else set())
                        self.assertEqual(solved, expected)

    def test_malformed_or_copied_instruments_do_not_supply_evidence(self):
        self.assertIn("grid/studio", self.chat("List instruments"))
        self.assertIn("studio monday -> 19 credits", self.chat("Read instrument grid/studio | STUDIO MONDAY"))
        self.assertEqual(snapshot(self.root), {})
        self.chat(FIRST)
        original = snapshot(self.root)
        lines = (self.tables / "studio.grid").read_text().splitlines()
        for table in (lines, ["tokens", *reversed(lines[1:])], lines[:-1]):
            (self.tables / "copy.grid").write_text("\n".join(table)+"\n")
            self.assertIn("teaching table", self.chat("Study grid copy"))
        for bad in ("0 a x", "-2 a x", "1000001 a x", "01 a x", "3 a X", "3 a x\n4 a x", "12 a ../b",
                    "3 " + "a"*25 + " x", "\n".join(f"4 a c{i}" for i in range(65))):
            (self.tables / "bad.grid").write_text(f"credits\n{bad}\n")
            self.assertIn("valid grid", self.chat("Study grid bad"))
        self.assertIn("valid grid", self.chat("Study grid ../studio"))
        self.assertEqual(snapshot(self.root), original)

    def test_disputed_values_and_unchecked_components_are_withheld(self):
        self.chat(FIRST)
        rows = ["credits"] + [f"{n} {r} {c}" for (r, n), c in product([("a", 10), ("b", 15)], "xyz")]
        rows += ["20 a w", "40 c x", "4 k j", "8 k s", "3 p s"]
        (self.tables / "tied.grid").write_text("\n".join(rows)+"\n")
        # Both sum and product effects explain the two checks, but the
        # missing cell would be 50 or 80. No support crosses components.
        self.assertIn("Verified grid tied", self.chat("Study grid tied"))
        self.assertIn("cannot choose", self.chat("Predict grid tied | c w"))
        self.assertIn("cannot verify two checks", self.chat("Predict grid tied | p j"))
        self.assertIn("cannot connect", self.chat("Predict grid tied | p w"))
        (self.tables / "constant.grid").write_text("units\n"+"".join(
            f"4 {a} {b}\n" for a, b in product("abc", "abc")))
        self.chat(UNDO)
        self.assertIn("cannot promote", self.chat("Learn grid search from constant"))

    def test_counterexample_invalidates_study_and_lost_lesson_can_be_rolled_back(self):
        self.chat(FIRST)
        first = self.program.read_bytes()
        self.chat(NEXT, STUDY)
        saved = self.study.read_bytes()
        table = self.tables / "rentals.grid"
        raw = table.read_bytes()
        table.write_bytes(raw.replace(b"46 walnut monday", b"47 walnut monday"))
        self.assertIn("I cannot", self.chat(ASK))
        self.assertIn("predicted 46 and measured 47", self.chat(STUDY))
        self.assertEqual(self.study.read_bytes(), saved)
        table.write_bytes(raw)
        self.assertIn("Estimated 67", self.chat(ASK))
        source = self.tables / "lofts.grid"
        raw = source.read_bytes()
        source.unlink()
        self.assertIn("I cannot", self.chat(ASK))
        self.assertIn("cannot verify", self.chat("Grid procedure"))
        self.assertIn("generation 1", self.chat(UNDO))
        self.assertEqual(first, self.program.read_bytes())
        source.write_bytes(raw)
        self.assertIn("I cannot", self.chat(ASK))
        self.chat(NEXT)
        self.assertIn("Estimated 67", self.chat(ASK))
        for path in (self.program, self.study):
            before = path.read_bytes()
            path.write_bytes(before[:-1])
            self.assertIn("I cannot", self.chat(ASK))
            self.assertEqual(path.read_bytes(), before[:-1])
            path.write_bytes(before)

    def test_recomputed_digest_cannot_replace_a_program_or_a_verification(self):
        def field(packed, name):
            return next(v for k, v in packed[1] if bytes(k[1]) == name)

        self.chat(FIRST, NEXT, STUDY)
        for path in (self.program, self.study):
            before = path.read_bytes()
            header, _, raw = path.read_text().splitlines()
            data = json.loads(raw)
            if path == self.program:
                child = field(data, b"history")[1][1]
                # Substitute another reduction schedule that also fits
                # the example, but was never selected by the learner.
                step = field(child, b"program")[1][1]
                self.assertEqual(step[1][0], ["v", 0])
                step[1][0][1] = 1
            else:
                checks = field(field(data, b"record"), b"checks")
                checks[1][0][1][1][1] += 1
            raw = json.dumps(data, separators=(",", ":"))
            digest = list(struct.unpack(">8I", hashlib.sha256(raw.encode()).digest()))
            path.write_bytes(f"{header}\n{digest}\n{raw}".encode())
            self.assertIn("I cannot", self.chat(ASK))
            path.write_bytes(before)
            self.assertIn("Estimated 67", self.chat(ASK))

    def test_exact_alternative_path_is_independent_of_label_order(self):
        rng = random.Random(890)
        self.root = train(self.root / "product", CHAT, rng, set(), mul)[2]
        for name, b, c in [("one","b","c"),("two","c","b")]:
            rows = {"a":1, b:2, c:4, "d":6, "e":8}
            cols = {"x":2, "t":0.5, "v":3, "u":5, "h":7, "i":11}
            pairs = [("a","x"),(b,"x"),(c,"x"),(b,"t"),("d","t"),("d","u"),(c,"v"),("e","v"),("e","u")]
            pairs.extend(product([b, c], "hi"))
            (self.root / MEASUREMENTS / f"{name}.grid").write_text("units\n"+"".join(
                f"{int(rows[r]*cols[k])} {r} {k}\n" for r,k in pairs))
            self.assertIn("Verified grid", self.chat(f"Study grid {name}"))
            self.assertIn("Estimated 5 units.", self.chat(f"Predict grid {name} | a u"))
            self.assertIn("I cannot", self.chat(f"Predict grid {name} | a t"))


if __name__ == "__main__":
    unittest.main()
