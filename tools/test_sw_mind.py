"""Softwell schedules managed practice and predicts outcomes before feedback."""
import itertools
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from test_object_chat import ManagedChat


ROOT = Path(__file__).resolve().parents[1]
COMPILER = MIND = SERVICE = None
if __name__ == "__main__" and len(sys.argv) >= 4:
    COMPILER, MIND, SERVICE = (Path(sys.argv.pop(1)).resolve() for _ in range(3))

DRIVER = r'''
import "../../src/pi/swmind.pi"
import "../../src/pi/json.pi"
skill main() -> Any {
  for request in json_parse(read_file(arg(1))) {
    let m = mark()
    let r = null
    if request[0] == "rotate" {
      let r = sw_mind_rotate(request[1],request[2],request[3])
    } else if request[0] == "predict" {
      let r = sw_mind_predict(request[1],request[2],request[3],request[4])
    } else {
      let r = sw_mind_feedback(request[1],request[2],request[3],request[4])
    }
    do print(json_text(r))
    do release(m,0)
  }
  return "done"
}
'''


@unittest.skipUnless(COMPILER, "supply Pi compiler")
class Schedule(unittest.TestCase):
    def test_every_rotation_and_retry_gate(self):
        # Independent reference for all eight domains, including the longest
        # wrap, a completely solved world and an otherwise idle retry.
        requests, expected = [], []
        for mask, rot in itertools.product(range(256), range(8)):
            requests.append(["rotate", mask, rot, 0])
            if mask:
                offset = next(i for i in range(8) if mask & (1 << ((rot+i) % 8)))
                index = (rot + offset) % 8
                expected.append([index, 11 + 6*offset, (index+1) % 8, 0])
            else:
                expected.append([0, 2, rot, 1])
                requests.append(["rotate", mask, rot, 1])
                expected.append([0, 2, rot, 0])
        for wins in (0, 333, 334, 666, 667, 999):
            requests.append(["predict", wins, 999, 0, 0])
            expected.append([wins, 9, int(wins > 333) + int(wins > 666)])
        requests.append(["predict", 6, 8, 0, 1])
        expected.append([600, 9, 1])
        for band, won, enabled, retried in itertools.product(range(3), range(2), range(2), range(2)):
            requests.append(["feedback", band, won, enabled, retried])
            surprise = (won == 1 and band == 0) or (won == 0 and band == 2)
            expected.append([int(surprise), 10, int(surprise and not won and enabled and not retried)])
        for bad in (["rotate", 256, 0, 0], ["predict", 8, 7, 0, 0], ["feedback", 3, 1, 1, 0]):
            requests.append(bad)
            expected.append(None)
        (ROOT / "out").mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=ROOT / "out") as directory:
            stage = Path(directory)
            src, binary = stage / "driver.pi", stage / ("driver" + COMPILER.suffix)
            src.write_bytes(DRIVER.encode())
            subprocess.check_output([COMPILER, src, binary], cwd=ROOT, timeout=90)
            inputs = stage / "cases.json"
            inputs.write_bytes(json.dumps(requests, separators=(",", ":")).encode())
            output = subprocess.check_output([binary, inputs], cwd=stage, text=True, timeout=90)
        results = output.splitlines()
        self.assertEqual(results[-1], "done")
        self.assertEqual(len(results)-1, len(expected))
        for query, answer, result in zip(requests, expected, results):
            self.assertEqual(json.loads(result), answer, query)


@unittest.skipUnless(MIND and SERVICE, "supply native Mind and machine service")
class Practice(ManagedChat):
    def test_both_workers_consume_one_retry_after_restart(self):
        from test_profile_checkpoint import native_value

        profile = self.state.parent
        genome = profile / "pi.genome"
        genome.write_bytes(b"days 1\nattempts 8\ncap 40\nshards 1\ndreams 0\nnightwords 0\n")
        trace = self.root / "out" / "wake.trace"
        for day in (1, 2):
            with self.store.session():
                subprocess.check_output([MIND, profile / "pi_vocab.txt", "full", "nodream", genome, "-", trace],
                                        cwd=self.root, timeout=120)
                rows = list(map(json.loads, trace.read_text().splitlines()))
                host = native_value((profile / "pi_mind.state").read_text())["state"]
            attempts = [r for r in rows if r["k"] == "attempt"]
            schedule, = [r for r in rows if r["k"] == "day"]
            # HALT is fetched but never counted as retired. Both days find
            # their first pending domain immediately, then make 8 forecasts
            # and 8 independent decisions after feedback.
            work = 11 + 8*(9+10)
            self.assertEqual(len(attempts), 8)
            self.assertEqual(rows[0]["mind_sw_steps"], (day-1)*work)
            self.assertEqual(schedule["mind_sw_day_steps"], work)
            self.assertEqual(schedule["mind_sw_steps"], day*work)
            self.assertEqual(host["mind_sw_steps"], day*work)
            for record in (rows[0], schedule, host):
                self.assertEqual(record["observed_tick"], 0)
            if day == 1:
                self.assertEqual((attempts[3]["task"], attempts[3]["p"], attempts[3]["got"]),
                                 ("x^3", 750, 0))
                self.assertEqual(host["nearmiss"], [["numbers", "x^3"]])
            else:
                self.assertEqual(schedule["domain"], "lists")
                self.assertEqual((attempts[0]["task"], attempts[0]["p"]), ("x^3", 600))
                self.assertEqual(host["surprise_retries"], 1)
                self.assertNotIn(["numbers", "x^3"], host["nearmiss"])
            with self.store.session():
                report = self.root / "out" / "mindsvc-run-report.txt"
                report.unlink(missing_ok=True)
                subprocess.check_output([SERVICE], cwd=self.root, timeout=120)
                lines = report.read_text().splitlines()
                self.assertIn("observed_tick 0", lines)
                self.assertIn(f"mind_sw_steps {day*work}", lines)
                episodes = self.root / "out" / "mindsvc-final-episodes.txt"
                self.assertEqual({r[0]: r[1] for r in map(json.loads, episodes.read_text().splitlines())},
                                 host["episodes"])
        self.assertFalse(self.state.exists())


if __name__ == "__main__":
    unittest.main(verbosity=2)
