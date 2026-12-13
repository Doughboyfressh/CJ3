"""Check the isolated Softwell motor controller against an independent policy."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


CHECK = Path(sys.argv.pop(1)).resolve()
READY = dict(x=0, target=1, sound=1, reach=0, contact=0, grip=0, raised=0,
             fresh=1, balance=100, event="ready")


def reference(frame):
    if frame["raised"] or frame["event"] == "overload":
        return "stop"
    if not frame["fresh"] or frame["balance"] < 45 or frame["event"] == "exhausted":
        return "rest"
    if frame["grip"]:
        return "lift"
    if frame["contact"]:
        return "grip"
    if frame["reach"]:
        return "retract"
    x, target = frame["x"], frame["target"]
    if target is not None:
        if target == x + 1:
            return "reach"
        return "left" if target <= x else "right"
    if frame["sound"] > 0 and x < 11:
        return "right"
    if frame["sound"] < 0 and x > 0:
        return "left"
    return "stop"


class Motor(unittest.TestCase):
    def run_check(self, *args, frames=()):
        lines = "".join(json.dumps(o, separators=(",", ":")) + "\n" for o in frames)
        with tempfile.TemporaryDirectory() as home:
            run = subprocess.run([CHECK, *args], cwd=home, input=lines, text=True,
                                 capture_output=True, timeout=60)
            self.assertEqual(run.returncode, 0, run.stdout[-512:] + run.stderr)
            self.assertEqual(list(Path(home).iterdir()), [])
        return [json.loads(line) for line in run.stdout.splitlines()]

    def test_all_positions_loads_and_strengths(self):
        self.assertEqual(self.run_check("routes"), [12**3])

    def test_sensory_policy_and_preemption(self):
        frames = [dict(READY, x=x, target=target, sound=cue)
                  for x in range(12) for target in [None, *range(1, 13)] for cue in (-1, 0, 1)]
        for pose in ((1, 0, 0, 0), (1, 1, 0, 0), (1, 1, 1, 0), (1, 1, 1, 1)):
            held = dict(READY, **dict(zip(("reach", "contact", "grip", "raised"), pose)))
            frames.extend([held, dict(held, fresh=0), dict(held, balance=44),
                           dict(held, balance=45), dict(held, event="exhausted"),
                           dict(held, event="overload")])
        # The test adapter preempts every successful path just before HALT
        # and reruns it with the exact budget. It also checks memory and globals.
        responses = self.run_check(frames=frames)
        self.assertEqual(len(responses), len(frames))
        for frame, (action, steps) in zip(frames, responses):
            self.assertEqual(action, reference(frame), frame)
            self.assertTrue(0 < steps < 32)

    def test_reject_malformed_and_ignore_hidden_state(self):
        invalid = [None, [], {}, "invalid"]
        invalid.extend({k: v for k, v in READY.items() if k != name} for name in READY)
        for field, value in [("x", -1), ("x", 12), ("target", 0), ("target", 13), ("sound", 2),
                             ("target", "1"), ("contact", 1), ("grip", 1), ("raised", 1),
                             ("fresh", 2), ("reach", -1), ("balance", 101), ("event", 4)]:
            invalid.append(dict(READY, **{field: value}))
        held = dict(READY, reach=1, contact=1, grip=1)
        valid = [held, dict(held, mass=12, strength=1), dict(held, mass=1, strength=12)]
        output = self.run_check(frames=invalid + valid)
        self.assertEqual(output[:-3], [None] * len(invalid))
        self.assertEqual(output[-1][0], "lift")
        self.assertEqual(output[-3:], [output[-1]] * 3)


if __name__ == "__main__":
    unittest.main()
