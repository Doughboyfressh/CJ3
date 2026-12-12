"""Learn and replay a translated grid operation on independently priced devices."""
import hashlib
import json
from operator import add, mul
from pathlib import Path
import struct
import sys
import tempfile
import unittest

from benchmark_costs import invoke
from benchmark_grids import MEASUREMENTS, snapshot

CHAT, CHECK = [Path(sys.argv.pop(1)).resolve() for _ in range(2)]
TEACH = "Learn grid search from lesson"
STUDY = "Study grid target"
ASK = "Predict grid target | c q"
LARGE = (1001, 1123, 1301), (1003, 1151, 1237, 1451)


def device(k, rows=(5, 11, 17), cols=(7, 13, 19, 23), law=mul):
    # The oracle knows the factors. Only the eleven observed cells are
    # written to disk. In key order, the chords are b n, b p, b q, c n, c p.
    return {r+" "+c: k+law(x, y) for r, x in zip("abc", rows)
            for c, y in zip("mnpq", cols) if (r, c) != ("c", "q")}


def field(record, name):
    return next(v for k, v in record[1] if bytes(k[1]) == name.encode())


class Centered(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root = Path(work.name)
        self.tables = self.root / MEASUREMENTS
        self.tables.mkdir(parents=True)
        self.profile = self.root / ".pi-profile"
        self.profile.mkdir()
        (self.profile / "active").write_text("1\n")
        self.study = self.profile / "grid_table_target.state"
        self.write("lesson", device(43))

    def write(self, name, values):
        lines = [f"{v} {key}" for key, v in reversed(list(values.items()))]
        (self.tables / (name+".grid")).write_text("\n".join(["credits", *lines, ""]))

    def ask(self, line):
        # Reopen the profile and all evidence on every turn.
        return invoke(self.root, CHAT, "ask", line)[0].strip()

    def check(self, name="lesson", limit=384):
        return json.loads(invoke(self.root, CHECK, "grid", name, str(limit))[0])

    def teach(self):
        self.assertIn("Promoted grid search generation 1.", self.ask(TEACH))

    def test_budget_and_held_out_rectangles(self):
        plan = self.check()
        self.assertEqual(plan["record"]["tried"], 384)
        self.assertEqual(plan["record"]["program"][0][:2], ["center", 43])
        self.assertEqual([key for key, _ in plan["fit"]], ["b n", "b p", "b q"])
        self.assertEqual(plan["record"]["checks"], [["c n", 264], ["c p", 366]])
        self.assertIsNone(self.check(limit=383)["record"])
        for key, actual in plan["record"]["checks"]:
            self.write("lesson", {**device(43), key: actual+1})
            failed = self.check()
            self.assertIsNone(failed["record"])
            for field_name in ("tree", "fit", "tests", "policy"):
                self.assertEqual(failed[field_name], plan[field_name])
            self.assertIn(f"predicted {actual} and measured {actual+1}", self.ask(TEACH))
        self.assertEqual(snapshot(self.root), {})

    def test_recalibrate_and_freeze_checks_before_restart(self):
        self.teach()
        for k, values, answer in [(-9, device(-9), 382),
                                  (999609, device(999609), 1000000),
                                  (-1000000, device(-1000000, *LARGE), 1301*1451-1000000)]:
            with self.subTest(k=k):
                self.write("target", values)
                self.assertIn("Verified grid target", self.ask(STUDY))
                record = field(json.loads(self.study.read_bytes().splitlines()[2]), "record")
                self.assertEqual(field(record, "offset"), ["v", k])
                checks = field(record, "checks")[1]
                self.assertEqual([bytes(t[1][0][1]).decode() for t in checks], ["b q", "c n", "c p"])
                saved = snapshot(self.root)
                for prefix in ("", "Imagine: "):
                    self.assertEqual(self.ask(prefix+ASK), f"Estimated {answer} credits.")
                self.assertEqual(snapshot(self.root), saved)

    def test_negative_origin_can_teach_a_new_device_with_new_factors(self):
        self.write("lesson", device(-1000000, *LARGE))
        self.assertEqual(self.check()["record"]["program"][0][:2], ["center", -1000000])
        self.teach()
        self.write("target", device(14, (8, 13, 29), (9, 17, 25, 31)))
        self.assertIn("Verified grid target", self.ask(STUDY))
        self.assertEqual(self.ask(ASK), "Estimated 913 credits.")

    def test_local_offset_survives_repeated_reduction(self):
        self.teach()
        # Six disjoint three-edge routes from a to q leave five independent
        # five-cell exercises. Fit the reduction at the teacher's origin.
        bridge = {}
        for i in range(6):
            bridge.update({f"a p{i}": 43+5*(i+2), f"b{i} p{i}": 43+(i+7)*(i+2),
                           f"b{i} q": 43+(i+7)*23})
        self.write("bridge", bridge)
        self.assertIsNone(self.check("bridge", 17)["record"])
        self.assertEqual(self.check("bridge", 18)["width"], 5)
        self.assertIn("generation 2", self.ask("Learn grid search from bridge"))
        # Add a six-edge cycle and a nine-edge tail to the calibration grid.
        # Each missing pair has one path, checked with the local offset -9.
        rows = dict(zip("adefghi", [5, 7, 11, 19, 23, 29, 31]))
        cols = dict(zip("rstuvwxy", [3, 5, 13, 29, 31, 37, 41, 53]))
        edges = "ar dr ds es et at au fu fv gv gw hw hx ix iy".split()
        values = device(-9)
        values.update({r+" "+c: rows[r]*cols[c]-9 for r, c in edges})
        self.write("target", values)
        self.assertIn("e s = 46", self.ask(STUDY))
        for col in "wxy":
            self.assertEqual(self.ask("Predict grid target | a "+col), f"Estimated {5*cols[col]-9} credits.")

    def test_no_origin_or_unique_arithmetic(self):
        # At shifted middle value one, both x*y*z and x*z/y fit. At
        # offset 1/2 all readings are integral but the origin is not.
        half = {key: value//2 for key, value in device(1).items()}
        bad = {
            "half": half,
            "singular": device(43, rows=(5, 5, 17)),
            "repeated": device(43, cols=(7, 13, 13, 13)),
            "ambiguous": device(43, (1, 11, 17), (1, 13, 19, 23)),
            "boundary": device(43, cols=(7, 13, 19, 0)),
            "outside": device(-1000001, *LARGE),
            "conflict": {**device(43), "b q": 297},
        }
        for name, values in bad.items():
            with self.subTest(name=name):
                self.write(name, values)
                self.assertIsNone(self.check(name)["record"])
                self.assertIn("cannot promote", self.ask("Learn grid search from "+name))
        self.assertEqual(snapshot(self.root), {})

    def test_no_calibration_from_reserved_cells_or_replacement_on_failure(self):
        self.teach()
        values = device(-9)
        self.write("target", values)
        self.assertIn("Verified grid target", self.ask(STUDY))
        saved = snapshot(self.root)
        for key in ("b q", "c n", "c p"):
            self.write("target", {**values, key: values[key]+1})
            self.assertIn("cannot", self.ask(ASK))
            self.assertIn(f"predicted {values[key]} and measured {values[key]+1}", self.ask(STUDY))
        # The first two chords duplicate one constraint, although a later
        # chord would suffice. A second device leaves only one fresh check.
        for table in (device(0), device(-9, cols=(7, 13, 13, 23)),
                      {k: v for k, v in values.items() if k not in ("c n", "c p")}):
            self.write("target", table)
            self.assertIn("cannot", self.ask(STUDY))
        self.assertEqual(snapshot(self.root), saved)
        self.write("target", values)
        self.assertEqual(self.ask(ASK), "Estimated 382 credits.")

    def test_positive_remainder_and_modified_offset_are_refused(self):
        self.teach()
        # Column q has factor 7/2. All observed cells are integers, but the
        # missing c q is 17 + 5*7/2. Floor division would emit 34 credits.
        values = device(17, (2, 10, 5), (3, 11, 17, 7))
        values.update({"a q": 24, "b q": 52})
        self.write("target", values)
        self.assertIn("Verified grid target", self.ask(STUDY))
        self.assertIn("cannot", self.ask(ASK))
        self.write("target", device(-9))
        self.assertIn("Verified grid target", self.ask(STUDY))
        self.assertEqual(self.ask(ASK), "Estimated 382 credits.")
        state = json.loads(self.study.read_bytes().splitlines()[2])
        field(field(state, "record"), "offset")[1] = 43
        raw = json.dumps(state, separators=(",", ":"))
        digest = list(struct.unpack(">8I", hashlib.sha256(raw.encode()).digest()))
        self.study.write_bytes(f"pi-state-1\n{digest}\n{raw}".encode())
        self.assertIn("cannot", self.ask(ASK))

    def test_stale_parent_and_rollback_do_not_disturb_the_other_two_laws(self):
        def old_answers():
            self.assertEqual(self.ask("Predict grid flat | c q"), "Estimated 60 credits.")
            self.assertEqual(self.ask("Predict grid area | c q"), "Estimated 899 credits.")

        for law, source, target in [(add, "sum", "flat"), (mul, "product", "area")]:
            self.write(source, device(0, law=law))
            self.assertEqual(self.check(source, 192)["record"]["tried"], 192)
            self.assertIn("Promoted", self.ask("Learn grid search from "+source))
            self.write(target, device(0, (8, 13, 29), (9, 17, 25, 31), law))
            self.assertIn("Verified grid", self.ask("Study grid "+target))
        before = snapshot(self.root)
        self.teach()
        self.write("target", device(-9))
        self.assertIn("Verified grid target", self.ask(STUDY))
        self.assertEqual(self.ask(ASK), "Estimated 382 credits.")
        old_answers()
        self.write("lesson", device(42))
        self.assertIn("cannot", self.ask(ASK))
        old_answers()
        self.ask("Rollback grid search")
        self.write("lesson", device(43))
        self.assertIn("cannot", self.ask(ASK))
        old_answers()
        for name, original in before.items():
            self.assertEqual((self.profile/name).read_bytes(), original)


if __name__ == "__main__":
    unittest.main()
