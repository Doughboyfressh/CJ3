"""Exercise learned calibration through native chat on isolated grid fixtures.

python3 -B tools/test_calibration.py out/cal-chat out/cal-check
"""
import hashlib
import json
from pathlib import Path
import shutil
import struct
import sys
import tempfile
import unittest

from benchmark_autonomy import unpack
from benchmark_costs import invoke
from benchmark_grids import MEASUREMENTS, snapshot


CHAT, CHECK = [Path(sys.argv.pop(1)).resolve() for _ in range(2)]
FIXTURES = Path(__file__).resolve().parents[1] / "examples/calibration"
EVOLVE = "Evolve calibration from grid/check"
CHORDS = {f"b{i} n{i}" for i in range(1, 5)}
TARGETS = {"alpha": (-1, 17), "beta": (-10, 32), "gamma": (-46, 42)}


def packed(path):
    return json.loads(path.read_bytes().splitlines()[2])


def field(record, name):
    return next(v for k, v in record[1] if unpack(k) == name)


def resign(path, value):
    # Supply a valid envelope to test semantic replay independently of the digest.
    raw = json.dumps(value, separators=(",", ":"))
    digest = list(struct.unpack(">8I", hashlib.sha256(raw.encode()).digest()))
    path.write_bytes(f"pi-state-1\n{digest}\n{raw}".encode())


class Calibration(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root = Path(work.name)
        self.tables = self.root / MEASUREMENTS
        shutil.copytree(FIXTURES, self.tables)
        self.profile = self.root / ".pi-profile"
        self.profile.mkdir()
        (self.profile / "active").write_text("1\n")
        self.policy = self.profile / "grid_calibration.state"
        self.assertIn("Promoted grid search", self.ask("Learn grid search from lesson"))

    def ask(self, line):
        # Every command reopens the learned procedure and its evidence.
        return invoke(self.root, CHAT, "ask", line)[0].strip()

    def study(self, name):
        return self.profile / f"grid_table_{name}.state"

    def promote(self):
        before = snapshot(self.root)
        self.assertIn("Promoted calibration", self.ask(EVOLVE))
        self.assertIn("Learned calibration", self.ask("Calibration status"))
        policy = unpack(packed(self.policy))
        self.assertEqual(policy["version"], 1)
        self.assertIsNotNone(policy["body"])
        self.assertEqual(snapshot(self.root), {**before, self.policy.name: self.policy.read_bytes()})

    def verify(self, name):
        self.assertIn(f"Verified grid {name}", self.ask(f"Study grid {name}"))
        return unpack(packed(self.study(name)))["record"]

    def predict(self, name):
        return self.ask(f"Predict grid {name} | b1 z")

    def test_incomplete_search_and_counterfactual_feedback(self):
        def plan(cap, value):
            return json.loads(invoke(self.root, CHECK, "calibration", "grid/alpha",
                                     str(cap), str(value))[0])

        before = snapshot(self.root)
        left = plan(8192, 14)
        tried = left["proposal"]["tried"]
        self.assertEqual(tried, 27)
        self.assertIsNone(plan(tried-1, 14))
        self.assertEqual(plan(tried, 14), left)
        # On exactly the same source, override the first reading only.
        right = plan(tried, 26)
        self.assertEqual(left["proposal"], right["proposal"])
        self.assertEqual(left["first"], right["first"])
        self.assertNotEqual(left["second"], right["second"])
        self.assertGreater(left["proposal"]["retained"], 2)
        self.assertGreater(left["proposal"]["avoided"], 0)
        self.assertEqual(snapshot(self.root), before)
        self.promote()
        self.assertEqual(unpack(packed(self.policy))["body"], left["proposal"]["body"])

    def test_a_request_can_trigger_calibration_without_using_the_target(self):
        # The first two chords use identical columns. Both duration
        # estimates and the eventual assignment need a calibrated fee.
        for name in ("alpha", "beta", "gamma"):
            (self.tables / f"{name}.grid").unlink()
        rows = [f"{w} {j} {x*y+7}" for w, x in zip("abcd", (11, 3, 7, 13))
                for j, y in zip("klmnz", (5, 7, 7, 9, 11)) if j != "z" or w == "a"]
        raw = ("minutes\n" + "\n".join(rows) + "\n").encode()
        (self.tables / "dispatch.rota").write_bytes(raw)
        (self.tables / "alias.rota").write_bytes(raw)
        self.assertIn("cannot", self.ask("Study rota dispatch"))
        self.assertFalse(self.policy.exists())
        output = invoke(self.root, CHAT, turns=["Solve rota dispatch | z", "Why?"])[0]
        self.assertTrue(output.startswith("Scheduled 40 minutes. z=b."), output)
        self.assertIn("Promoted calibration", output)
        self.assertIn("grid/check", output)
        status = self.ask("Calibration status")
        self.assertNotIn("dispatch", status)
        self.assertNotIn("alias", status)
        before = snapshot(self.root)
        self.assertEqual(self.ask("Schedule rota dispatch | z"), "Scheduled 40 minutes. z=b.")
        self.assertEqual(snapshot(self.root), before)
        self.ask("Rollback calibration")
        self.assertIn("cannot", self.ask("Schedule rota dispatch | z"))
        self.assertFalse(self.policy.exists())

    def test_automatic_admission_stops_after_one_independent_test(self):
        # The first eligible source is easy. A later one could improve
        # on the fixed pair, but must not get a second chance this turn.
        (self.tables / "beta.grid").rename(self.tables / "aardvark.grid")
        before = snapshot(self.root)
        self.assertIn("cannot", self.ask("Evolve calibration"))
        self.assertEqual(snapshot(self.root), before)
        (self.tables / "aardvark.grid").unlink()
        self.assertIn("Promoted calibration", self.ask("Evolve calibration"))
        self.assertIn("grid/alpha", self.ask("Calibration status"))

    def test_lost_teacher_removes_policy_authority(self):
        self.promote()
        self.verify("alpha")
        saved = snapshot(self.root)
        teacher = self.tables / "lesson.grid"
        data = teacher.read_bytes()
        teacher.unlink()
        self.assertIn("cannot", self.ask("Calibration status"))
        self.assertIn("cannot", self.predict("alpha"))
        self.assertEqual(snapshot(self.root), saved)
        teacher.write_bytes(data)
        self.assertEqual(self.predict("alpha"), "Estimated 17 credits.")
        self.ask("Rollback grid search")
        self.assertIn("cannot", self.ask("Calibration status"))
        self.assertIn("cannot", self.predict("alpha"))

    def test_second_probe_depends_on_the_first_reading(self):
        self.assertIn("No learned calibration", self.ask("Calibration status"))
        for name in ("check", "alpha"):
            self.assertIn("cannot", self.ask(f"Study grid {name}"))
            self.assertFalse(self.study(name).exists())
        # No transfer target is available to the learner at promotion time.
        for name in TARGETS:
            (self.tables / f"{name}.grid").unlink()
        self.promote()
        policy = self.policy.read_bytes()
        first, second, trees = set(), set(), []
        for name, (offset, answer) in TARGETS.items():
            with self.subTest(name=name):
                shutil.copy(FIXTURES / f"{name}.grid", self.tables)
                record = self.verify(name)
                self.assertEqual(record["offset"], offset)
                observed = record["observed"]
                trees.append({k: v for k, v in observed.items() if k not in CHORDS})
                a, b = record["calibration"]
                first.add(a)
                second.add(b)
                self.assertNotEqual(a, b)
                self.assertTrue({a, b} <= CHORDS)
                checks = record["checks"]
                self.assertCountEqual([k for k, _ in checks], CHORDS - {a, b})
                for key, value in checks:
                    self.assertEqual(observed[key], value)
                self.assertNotIn("b1 z", observed)
                saved = snapshot(self.root)
                reply, _ = invoke(self.root, CHAT, turns=[f"Predict grid {name} | b1 z", "Why?"])
                self.assertTrue(reply.startswith(f"Estimated {answer} credits.\n"), reply)
                proof = reply.split("\n", 1)[1]
                self.assertIn("calibrat", proof.lower())
                for key in CHORDS:
                    self.assertIn(key, proof)
                self.assertEqual(snapshot(self.root), saved)
                self.assertEqual(self.policy.read_bytes(), policy)
        self.assertTrue(all(tree == trees[0] for tree in trees))
        self.assertEqual(len(first), 1)
        self.assertGreater(len(second), 1)

    def test_no_gain_or_reuse_of_admission_evidence(self):
        # The fixed pair already works on beta. A successful fit alone is no gain.
        before = snapshot(self.root)
        for name in ("lesson", "beta"):
            self.assertNotIn("Promoted", self.ask(f"Evolve calibration from grid/{name}"))
            self.assertEqual(snapshot(self.root), before)
        self.verify("beta")
        self.promote()
        unit, *rows = (self.tables / "check.grid").read_text().splitlines()
        (self.tables / "copy.grid").write_text("\n".join([unit, *reversed(rows), ""]))
        saved = snapshot(self.root)
        for name in ("check", "copy"):
            self.assertIn("cannot", self.ask(f"Study grid {name}"))
            self.assertIn("calibration test", self.ask(f"Learn grid search from {name}"))
            self.assertIn("separate", self.ask(f"Research methods from grid/{name} | grid/alpha"))
            self.assertEqual(snapshot(self.root), saved)

    def test_rollback_restores_fixed_behavior_and_keeps_prior_studies(self):
        self.verify("beta")
        old = self.study("beta").read_bytes()
        self.promote()
        self.verify("alpha")
        self.assertEqual(self.predict("alpha"), "Estimated 17 credits.")
        self.assertEqual(self.predict("beta"), "Estimated 32 credits.")
        self.assertIn("Removed", self.ask("Rollback calibration"))
        self.assertIn("No learned calibration", self.ask("Calibration status"))
        self.assertIn("cannot", self.predict("alpha"))
        self.assertIn("cannot", self.ask("Study grid alpha"))
        # Alpha would show a gain, but it is already a studied target.
        self.assertNotIn("Promoted", self.ask("Evolve calibration from grid/alpha"))
        (self.tables / "alpha.grid").rename(self.tables / "renamed.grid")
        self.assertNotIn("Promoted", self.ask("Evolve calibration from grid/renamed"))
        self.assertFalse(self.policy.exists())
        self.assertEqual(self.predict("beta"), "Estimated 32 credits.")
        self.assertEqual(self.study("beta").read_bytes(), old)

    def test_stale_validation_disables_only_the_learned_policy(self):
        self.verify("beta")
        self.promote()
        self.verify("alpha")
        saved = snapshot(self.root)
        source = self.tables / "check.grid"
        original = source.read_bytes()
        source.write_bytes(original.replace(b"333 teal roll", b"334 teal roll"))
        self.assertIn("cannot", self.ask("Calibration status"))
        self.assertIn("cannot", self.predict("alpha"))
        self.assertIn("cannot", self.ask("Study grid alpha"))
        self.assertEqual(self.predict("beta"), "Estimated 32 credits.")
        self.assertEqual(snapshot(self.root), saved)
        source.write_bytes(original)
        self.assertEqual(self.predict("alpha"), "Estimated 17 credits.")

    def test_held_out_readings_cannot_change_the_probes_or_overwrite_a_study(self):
        self.promote()
        record = self.verify("alpha")
        saved = snapshot(self.root)
        source = self.tables / "alpha.grid"
        original = source.read_bytes()
        for key, value in record["checks"]:
            with self.subTest(key=key):
                source.write_bytes(original.replace(f"{value} {key}".encode(), f"{value+1} {key}".encode()))
                self.assertIn("cannot", self.predict("alpha"))
                refusal = self.ask("Study grid alpha")
                self.assertIn("cannot", refusal)
                self.assertIn(key, refusal)
                self.assertEqual(snapshot(self.root), saved)
        source.write_bytes(original)
        self.assertEqual(self.predict("alpha"), "Estimated 17 credits.")

    def test_digest_and_replay_reject_changed_policy_or_probe_order(self):
        self.promote()
        self.verify("alpha")
        original = self.policy.read_bytes()
        body = packed(self.policy)
        self.policy.write_bytes(original + b" ")
        self.assertIn("cannot", self.predict("alpha"))
        # Remove just one learned guard. All remaining instructions are valid.
        field(body, "body")[1].pop()
        resign(self.policy, body)
        self.assertIn("cannot", self.predict("alpha"))
        self.policy.write_bytes(original)
        self.assertEqual(self.predict("alpha"), "Estimated 17 credits.")
        path = self.study("alpha")
        study = packed(path)
        field(field(study, "record"), "calibration")[1].reverse()
        resign(path, study)
        self.assertIn("cannot", self.predict("alpha"))


if __name__ == "__main__":
    unittest.main()
