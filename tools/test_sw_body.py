"""Compare Softwell sensors, protection and recovery with integer physics."""
from itertools import product
import json
from pathlib import Path
from random import Random
import subprocess
import sys
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]
COMPILER = Path(sys.argv.pop(1)).resolve() if __name__ == "__main__" and len(sys.argv) > 1 else None
DRIVER = r'''
import "../../src/pi/bodyworld.pi"
import "../../src/pi/episodework.pi"
import "../../src/pi/json.pi"

skill main() -> Any {
  while true {
    let m = mark()
    let line = input()
    if line == null { do exit(0) }
    let row = json_parse(line)
    let w = row[0]
    let budget = row[4]
    let sensors = swbody_sense(w,budget)
    let state = swbody_state(w,row[1],row[2],row[3],budget)
    let rests = swbody_rests(w,budget)
    let live = body_observe(w)
    do print(json_text([sensors,state,rests,live,episode_work_rests(live)]))
    do release(m,null)
  }
}
'''


def example(**overrides):
    return dict({"tick": 12, "crate": 4, "x": 3, "left_foot": 3, "right_foot": 3,
                 "reach": 1, "grip": 1, "raised": 0, "mass": 6, "energy": 100,
                 "temperature": 20, "fatigue": 0, "event": "gripped", "effort": 0}, **overrides)


def readings(w):
    e, t, f = w["energy"], w["temperature"], w["fatigue"]
    r, up, x = w["reach"], w["raised"], w["x"]
    d = w["crate"] - x
    knee = 8 if up else 28 * r
    stride = abs(w["left_foot"] - w["right_foot"])
    weight = up * w["mass"]
    return {
        "loudness": 13 - abs(d), "target": w["crate"] if abs(d) < 5 else None,
        "contact": r if d == 1 else 0, "sound": (d > 0) - (d < 0),
        "left_knee": knee + 25 * abs(x - w["left_foot"]),
        "right_knee": knee + 25 * abs(x - w["right_foot"]),
        "shoulder": 55 * r + 25 * up, "elbow": 15 + 5 * r + 45 * up,
        "trunk": 15 * (r - up), "fingers": 10 * w["grip"],
        "fresh": int(e >= 50 and t <= 35 and f <= 25),
        "balance": max(0, 100 - 12 * stride - 10 * r - f // 3 - 3 * weight),
        "pressure": w["grip"] + weight,
    }


def transition(w, cost, effort, stride, balance):
    e, t, f = w["energy"], w["temperature"], w["fatigue"]
    stop = cost > 0 and (cost > e or t >= 45 or f >= 80 or balance < (75 if stride else 45))
    if stop:
        cost = effort = 0
    heat = -12 if cost < 0 else (cost + 2) // 3
    return [min(100, e - cost), max(20, min(50, t + heat)), max(0, min(100, f + cost + effort)),
            w["tick"] + 1, int(stop)]


def recovery(w):
    for n in range(4):
        if (min(100, w["energy"] + 30*n) - 1 >= 50 and
                max(20, w["temperature"] - 12*n) + 1 <= 35 and
                max(0, w["fatigue"] - 30*n) + 1 <= 25):
            return n
    raise AssertionError(w)


@unittest.skipUnless(COMPILER, "supply the Pi compiler")
class SoftwellBody(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        (ROOT / "out").mkdir(exist_ok=True)
        tmp = tempfile.TemporaryDirectory(dir=ROOT / "out")
        cls.addClassCleanup(tmp.cleanup)
        cls.root = Path(tmp.name)
        driver = cls.root / "sensors.pi"
        driver.write_bytes(DRIVER.encode())
        cls.binary = cls.root / ("sensors" + COMPILER.suffix)
        subprocess.check_output([COMPILER, driver, cls.binary], cwd=ROOT, timeout=120)

    def test_body_commit_replays_calibration_and_labels_before_publication(self):
        # Each false claim serializes to the very same actions as the
        # valid book. Rechecking the final pose alone accepts both.
        source = self.root / "publication.pi"
        source.write_bytes(b'''
import "../../src/pi/bodymemory.pi"
import "../../src/pi/json.pi"

skill main() -> Any {
  let scene = body_attempt(body_begin(4,6,6))
  let book = body_name(body_record(body_empty(),scene),"easy",6,scene)
  let path = chat_data("body.state")
  let initial = body_commit(null,book)
  let old = read_file(path)
  let clean = body_decode(old)
  let claims = put(clean,"bounds",[12,12])
  let wrong = put(clean,"names",put(clean["names"],"easy",put(clean["names"]["easy"],"answer",0)))
  let after = body_record(sw_clock_roll(clean),body_begin(3,4,6))
  let answers = [initial,body_commit(old,claims),body_commit(old,wrong),old == read_file(path),
    body_commit(old,after),body_commit(old,clean),body_decode(read_file(path))["scene"]["at"]]
  return json_text(answers)
}
''')
        target = self.root / ("publication" + COMPILER.suffix)
        subprocess.check_output([COMPILER, source, target], cwd=ROOT, timeout=120)
        (self.root / "out").mkdir(exist_ok=True)
        checks = subprocess.check_output([target], cwd=self.root, timeout=30)
        # A verified next scene is accepted. A stale writer cannot erase it.
        self.assertEqual(json.loads(checks), [1, 0, 0, 1, 1, 0, 3])

    def run_cases(self, cases):
        data = "".join(json.dumps(row, separators=(",", ":")) + "\n" for row in cases)
        output = subprocess.check_output([self.binary], input=data, text=True, timeout=90, cwd=self.root)
        lines = output.splitlines()
        self.assertEqual(len(cases), len(lines))
        return list(map(json.loads, lines))

    def test_sensor_and_motion_windows_require_halt(self):
        cases = [[example(), 14, 6, 0, n] for n in [1, 61, 62, 63, 64]]
        result = self.run_cases(cases)
        self.assertEqual(result[0][:3], [None, None, None])
        for i in range(4):
            self.assertIsNone(result[i][0])
        self.assertIsNone(result[1][1])
        self.assertEqual(result[2][1], result[-1][1])
        self.assertEqual(result[-1][0][:2], [0, 63])
        self.assertEqual(result[-1][1][:2], [0, 61])
        self.assertEqual(result[-1][3], result[0][3])

    def test_thresholds_foot_positions_and_recovery(self):
        cases = []
        for energy, temperature, fatigue in product(
                (0, 1, 13, 14, 49, 50, 51, 100), (20, 34, 35, 36, 44, 45, 50),
                (0, 24, 25, 26, 39, 40, 42, 79, 80, 100)):
            w = example(energy=energy, temperature=temperature, fatigue=fatigue)
            cases.extend([[w, 14, 6, 0, 64], [w, -30, 0, 0, 64]])
        rng = Random(103)
        for _ in range(512):
            x = rng.randrange(12)
            w = example(x=x, crate=rng.randrange(1, 13), left_foot=max(0, x - rng.randrange(2)),
                        right_foot=min(11, x + rng.randrange(2)), raised=rng.randrange(2),
                        mass=rng.randrange(1, 13), energy=rng.randrange(101),
                        temperature=rng.randrange(20, 51), fatigue=rng.randrange(101))
            cases.append([w, rng.randrange(1, 8), 0, 1, 64])
        for row, (sensor, state, rests, observed, projected) in zip(cases, self.run_cases(cases)):
            w, cost, effort, stride, _ = row
            expected = readings(w)
            self.assertEqual(sensor[2:], [n if n is not None else 0 for n in expected.values()], row)
            self.assertEqual({k: observed[k] for k in expected}, expected, row)
            self.assertNotIn("mass", observed)
            self.assertNotIn("strength", observed)
            self.assertEqual(state[2:], transition(w, cost, effort, stride, expected["balance"]), row)
            self.assertEqual((rests[0], projected), (recovery(w), recovery(w)), row)


if __name__ == "__main__":
    unittest.main(verbosity=2)
