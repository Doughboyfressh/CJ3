"""Compare Softwell world decisions with independent physical predictions."""
from itertools import product
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]
COMPILER = Path(sys.argv.pop(1)).resolve() if __name__ == "__main__" and len(sys.argv) > 1 else None

# Keep privileged proposals inside a disposable test program. Neither the
# public controller nor the machine's observations may inspect these fields.
DRIVER = r'''
import "../../src/pi/bodyepisode.pi"
import "../../src/pi/senseworld.pi"
import "../../src/pi/json.pi"

skill trial_case(at,kind,delta,op) -> Any {
  let w = body_world_strength(at,6,6)
  if swtrial_change(w,kind,delta,6) != null { do fail("partial change") }
  let changed = swtrial_change(w,kind,delta,7)
  if changed == null { return null }
  let original = changed["mass"]
  if swtrial_exchange(original,op,5) != null { do fail("partial exchange") }
  let plan = swtrial_exchange(original,op,6)
  if plan == null { return null }
  let live = episode_begin(at,kind,delta)
  let train = sense_start(at,kind,delta,0)
  if live == null or train == null or train != [live["scene"]["world"],original] {
    do fail("different initial trials")
  }
  # After a measured attempt switch back to the original object.
  let tick = train[0]["tick"]
  for action in [op,3] {
    let live = episode_probe(live,action)
    let measured = sense_do(train,action)
    if live == null or measured == null { do fail("probe failed") }
    let train = measured[0]
    let scene = live["scene"]
    let obs = body_last(scene)
    if train != [scene["world"],original] or scene["load"] != train[0]["mass"] or
        obs["raised"] != measured[1] or obs["strength"] != null or obs["mass"] != null {
      do fail("different probe results or private state leaked")
    }
    let expected = if action == op { plan } else { [original,3] }
    if scene["load"] != expected[0] or obs["tick"] != tick+2+expected[1] {
      do fail("wrong probe load or timing")
    }
    let tick = obs["tick"] + obs["grip"] + obs["raised"]
  }
  return [changed["strength"],original,plan,train[0]["mass"]]
}

skill main() -> Any {
  for line in split(read_file(arg(1)),"\n") {
    if line == "" { continue }
    let m = mark()
    let row = json_parse(line)
    if row[0] == "trial" {
      do print(json_text(trial_case(row[1],row[2],row[3],row[4])))
      do release(m,null)
      continue
    }
    let w = body_world_strength(row[0],row[1],row[2])
    for name in keys(row[3]) { let w = put(w,name,row[3][name]) }
    let before = json_text(w)
    let action = row[4]
    let raw = swworld_propose(w,action,64)
    let next = body_step(w,action)
    if raw == null or next == null { do fail("world command failed") }
    if next["event"] == "walked" {
      let label = body_surface(w["terrain"],w["x"]+1,next["x"]+1)
      if label != next["surface"] { do fail("planner and world disagree on the public edge") }
    }
    if row[5] {
      # One extra fetch is required for HALT. No output from an unfinished
      # command may change the input, the next attempt or any other guest.
      if raw[1] < 1 or raw[1] >= 64 or swworld_propose(w,action,raw[1]) != null {
        do fail("world accepted a partial command")
      }
      if raw != swworld_propose(w,action,raw[1]+1) or next != body_step(w,action) {
        do fail("retry after budget fault disagrees")
      }
    }
    if json_text(w) != before { do fail("world mutated its input") }
    do print(json_text([raw[0],next["x"],next["event"],next["energy"],next["tick"]]))
    do release(m,null)
  }
  do exit(0)
}
'''


@unittest.skipUnless(COMPILER, "supply the Pi compiler")
class SoftwellWorld(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        (ROOT / "out").mkdir(exist_ok=True)
        directory = tempfile.TemporaryDirectory(dir=ROOT / "out")
        cls.addClassCleanup(directory.cleanup)
        cls.folder = Path(directory.name)
        source = cls.folder / "world.pi"
        source.write_bytes(DRIVER.encode())
        cls.binary = cls.folder / ("world" + COMPILER.suffix)
        subprocess.check_output([COMPILER, source, cls.binary], cwd=ROOT, timeout=90)

    def evaluate(self, cases):
        inputs = self.folder / "cases.jsonl"
        inputs.write_bytes("\n".join(json.dumps(c, separators=(",", ":")) for c in cases).encode())
        data = subprocess.check_output([self.binary, inputs], cwd=self.folder, timeout=60)
        results = list(map(json.loads, data.splitlines()))
        self.assertEqual(len(results), len(cases))
        return zip(cases, results)

    def test_direction_surface_pack_and_gait(self):
        cases = []
        for surface, pack, foot, x, delta in product(("plain", "ridge", "rough"), range(4),
                                                    range(2), range(12), (-1, 1)):
            if 0 <= x + delta < 12:
                state = dict(x=x, left_foot=x, right_foot=x, next_right=foot, terrain=surface, pack=pack)
                cases.append([12, 4, 6, state, "right" if delta > 0 else "left", True])
        for case, (raw, pos, event, energy, tick) in self.evaluate(cases):
            state, action = case[3:5]
            x, foot = state["x"], state["next_right"]
            y = x + (1 if action == "right" else -1)
            kind = "level"
            if state["terrain"] == "ridge":
                kind = "uphill" if abs(y - 5) < abs(x - 5) else "downhill"
            if state["terrain"] == "rough" and min(x, y) >= 3 and max(x, y) <= 8:
                kind = "rough"
            cost = 2 + state["pack"] + 2 * (kind in ("rough", "uphill"))
            feet = [x, y] if foot else [y, x]
            self.assertEqual(raw, [y, *feet, 1 - foot, 0, 0, 0, 0, cost, "walked", kind], case)
            self.assertEqual((pos, event, energy, tick), (y, "walked", 100 - cost, 1), case)

    def test_capacity_thresholds_before_protective_stop(self):
        cases = []
        for mass, strength in product(range(1, 13), repeat=2):
            for deficit in (0, 1, 9, 10, 11, 19, 20, 21, 49, 50):
                for changes in (dict(fatigue=25 + deficit), dict(energy=50 - deficit),
                                dict(temperature=35 + deficit // 5)):
                    cases.append([1, mass, strength, dict(reach=1, grip=1, **changes), "lift", False])
        for case, (raw, _, event, energy, tick) in self.evaluate(cases):
            mass, strength, state = case[1:4]
            start = state.get("energy", 100)
            heat = state.get("temperature", 20)
            fatigue = state.get("fatigue", 0)
            loss = max(fatigue - 25, 50 - start, 5 * (heat - 35), 0)
            raised = int(mass <= strength - (loss + 9) // 10)
            outcome = "lifted" if raised else "exhausted" if loss else "overload"
            cost = 2 + 2 * mass
            self.assertEqual(raw[5:], [raised, raised, mass, cost, outcome, None], case)
            stopped = cost > start or heat >= 45
            self.assertEqual((event, energy, tick),
                             ("exhausted", start, 1) if stopped else (outcome, start - cost, 1), case)

    def test_live_and_training_trials_share_private_changes_and_exchanges(self):
        cases = [["trial", (1, 3, 12)[op % 3], kind, delta, op]
                 for kind, delta, op in product(range(3), range(1, 6), range(28))]
        for case, result in self.evaluate(cases):
            _, _, kind, delta, op = case
            strength = 6 - delta * (kind == 1)
            mass = 6 + delta * (kind == 2)
            self.assertEqual(result, [strength, mass, [op // 4 or mass, op % 4], mass], case)
        invalid = [["trial", 1, *args] for args in
                   ((-1, 1, 0), (3, 1, 0), (1, 0, 0), (2, 6, 0), (0, 1, -1), (0, 1, 28))]
        for case, result in self.evaluate(invalid):
            self.assertIsNone(result, case)

    def test_each_command_retries_after_missing_halt(self):
        scenarios = [
            ("left", {}, "boundary"), ("right", {}, "blocked"), ("reach", {}, "touched"),
            ("grip", {"reach": 1}, "gripped"), ("lift", {"reach": 1, "grip": 1}, "lifted"),
            ("lower", {"reach": 1, "grip": 1, "raised": 1}, "lowered"),
            ("release", {"reach": 1, "grip": 1}, "released"), ("retract", {"reach": 1}, "retracted"),
            ("rest", {"energy": 50}, "rested"),
        ]
        rows = [[1, 6, 6, state, action, True] for action, state, _ in scenarios]
        for (_, (raw, _, event, _, tick)), (_, _, expected) in zip(self.evaluate(rows), scenarios):
            self.assertEqual((raw[9], event, tick), (expected, expected, 1))


if __name__ == "__main__":
    unittest.main(verbosity=2)
