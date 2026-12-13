"""Run the native lifting station across actions, hidden parameters and recovery."""
from itertools import product
import json
from pathlib import Path
from random import Random
import subprocess
import sys
import tempfile
import unittest


CHECK = Path(sys.argv.pop(1)).resolve() if __name__ == "__main__" else None


@unittest.skipUnless(CHECK, "supply the native bodyworldcheck executable")
class BodyWorld(unittest.TestCase):
    def observe(self, *args):
        with tempfile.TemporaryDirectory() as root:
            lines = subprocess.check_output([CHECK, *map(str, args)], cwd=root, timeout=30)
            self.assertEqual(list(Path(root).iterdir()), [])
            return list(map(json.loads, lines.splitlines()))

    def test_all_fresh_routes_and_hidden_parameters(self):
        frames = self.observe("sweep")
        self.assertEqual(len(frames), 12 ** 3)
        for (station, load, strength), frame in zip(product(range(1, 13), repeat=3), frames):
            lifted = int(load <= strength)
            self.assertEqual(frame, [station - 1, 1, 1, "lifted" if lifted else "overload",
                                     load, lifted, lifted], (station, load, strength))

    def test_gait_vision_sound_and_joint_feedback(self):
        frames = self.observe(7, 6, "default", *(["right"] * 6), "reach", "grip", "lift")
        self.assertEqual(frames, self.observe(7, 6, 6, *(["right"] * 6), "reach", "grip", "lift"))
        for i, f in enumerate(frames[:7]):
            self.assertEqual((f["tick"], f["x"], f["sound"], f["loudness"]), (i, i, 1, 6 + i))
            self.assertEqual(f["target"], None if i < 3 else 7)
            if i:
                trailing = "left" if i % 2 else "right"
                self.assertEqual((f[trailing + "_foot"], f[trailing + "_knee"]), (i - 1, 25))
                self.assertLess(f["balance"], frames[0]["balance"])
        reach, grip, lift = frames[-3:]
        self.assertEqual((reach["event"], reach["left_foot"], reach["right_foot"]), ("touched", 6, 6))
        self.assertEqual((reach["contact"], reach["fingers"], reach["pressure"]), (1, 0, 0))
        self.assertEqual((grip["fingers"], grip["pressure"]), (10, 1))
        self.assertEqual((lift["event"], lift["pressure"]), ("lifted", 7))
        self.assertLess(lift["trunk"], grip["trunk"])
        self.assertGreater(lift["shoulder"], grip["shoulder"])
        self.assertGreater(lift["elbow"], grip["elbow"])
        self.assertLess(lift["balance"], grip["balance"])

    def test_missing_contact_and_interlocks(self):
        actions = "left grip lift reach grip right retract right right reach grip lift release rest left lower retract release retract"
        frames = self.observe(2, 2, 6, *actions.split())
        self.assertEqual([f["event"] for f in frames],
                         "ready boundary missed missed reached missed braced retracted walked blocked touched gripped lifted braced braced braced lowered braced released retracted".split())
        self.assertTrue(all(f["raised"] and f["grip"] and f["x"] == 1 for f in frames[12:16]))
        self.assertEqual((frames[-1]["grip"], frames[-1]["reach"]), (0, 0))

    def test_recovery_changes_the_result_for_the_same_mass(self):
        actions = ["right"] * 11 + "reach grip lift lower lift rest rest grip lift".split()
        first, down, tired, cooling, restored, gripping, retry = self.observe(12, 6, 6, *actions)[-7:]
        self.assertEqual([first["event"], tired["event"], retry["event"]], ["lifted", "exhausted", "lifted"])
        self.assertEqual((down["fresh"], tired["raised"], tired["grip"]), (0, 0, 0))
        self.assertEqual((restored["fresh"], gripping["fresh"]), (1, 1))
        self.assertLess(cooling["temperature"], tired["temperature"])
        self.assertLess(cooling["fatigue"], tired["fatigue"])
        self.assertGreater(cooling["energy"], tired["energy"])
        self.assertEqual(retry["effort"], first["effort"])

    def test_unsteady_stride_stops_and_plants_both_feet(self):
        frames = self.observe(12, 1, 6, *(["right", "left"] * 11), "rest", "left")
        unstable, stopped, rested, resumed = frames[-4:]
        self.assertLess(unstable["balance"], 75)
        self.assertEqual(stopped["event"], "exhausted")
        self.assertEqual((stopped["left_foot"], stopped["right_foot"]), (unstable["x"], unstable["x"]))
        self.assertGreater(rested["balance"], stopped["balance"])
        self.assertEqual(resumed["event"], "walked")

    def test_invalid_inputs_and_bounded_observations(self):
        for args in ((0, 3, 6), (13, 3, 6), (4, 0, 6), (4, 13, 6), (4, 3, 0), (4, 3, 13)):
            self.assertEqual(self.observe(*args), [None])
        self.assertIsNone(self.observe(2, 2, 6, "unknown")[-1])
        actions = "right left reach grip lift lower release retract rest".split()
        for at in (1, 4, 12):
            frames = self.observe(at, 10, 11, *Random(at).choices(actions, k=128))
            self.assertEqual(len(frames), 129)
            for tick, frame in enumerate(frames):
                self.assertFalse({"mass", "strength", "crate", "capacity"} & frame.keys())
                self.assertEqual(frame["tick"], tick)
                self.assertTrue(0 <= frame["x"] < at)
                self.assertTrue(0 <= frame["raised"] <= frame["grip"] <= frame["contact"] <= frame["reach"] <= 1)
                self.assertTrue(20 <= frame["temperature"] <= 50)
                self.assertTrue(all(0 <= frame[k] <= 100 for k in ("balance", "fatigue", "energy")))


if __name__ == "__main__":
    unittest.main()
