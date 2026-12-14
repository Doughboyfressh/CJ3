"""Softwell schedules managed practice and predicts outcomes before feedback."""
import hashlib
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
    def test_image_preview_and_execution_use_saved_day(self):
        out = self.root / "out"
        trial = out / "alternate.genome"
        trial.write_bytes(b"days 1\nattempts 1\nmonotropic 0\nmaxsize 4\ncap 40\n"
                          b"shards 1\ndreams 0\nnightwords 0\n")

        def service(*args):
            return subprocess.check_output([SERVICE, *args], cwd=self.root, text=True, timeout=60)

        # Interleaved practice selects a different first task each day.
        # A seed has no checkpoint. Repeated runs advance beyond days + 1.
        source = out / "seed.swssd"
        service("seed", trial, source)
        for day in (1, 2, 3):
            with self.subTest(day=day):
                target = out / f"after-{day}.swssd"
                before = source.read_bytes()
                preview = service("load", source)
                self.assertEqual(source.read_bytes(), before)
                actual = service("run", source, target)
                self.assertEqual(source.read_bytes(), before)
                source = target
                self.assertIn(f"day {day} (interleaved)", preview)
                self.assertIn(f"night {day}: learning from ", preview)
                self.assertEqual(preview.rstrip("\n"), actual.split("surprises (", 1)[0].rstrip("\n"))

        # The vocabulary-only comparison has no checkpoint. Its default
        # follows one configured life and a caller can override that day.
        words = out / "words"
        words.write_bytes(b"")
        self.assertEqual(service("hostday", words, trial), service("hostday", words, trial, "2"))
        self.assertIn("day 3 (interleaved)", service("hostday", words, trial, "3"))
        for bad in ("0", "-1", "bad"):
            result = subprocess.run([SERVICE, "hostday", words, trial, bad], cwd=self.root,
                                    text=True, capture_output=True, timeout=30)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("positive integer day", result.stdout + result.stderr)

    def test_malformed_explicit_policy_cannot_seed_a_different_life(self):
        out = self.root / "out"
        trial = out / "alternate.genome"
        image = out / "trial.swssd"
        words = out / "words"
        words.write_bytes(b"L I head p0")
        settings = b"days 1\nattempts 0\ncap 40\nshards 1\ndreams 0\nnightwords 0\n"
        trial.write_bytes(settings + b"realw\t3\n")
        for command in ([SERVICE, "seed", trial, image], [SERVICE, "hostday", words, trial, "1"],
                        [MIND, words, "full", "nodream", trial, "-"]):
            with self.subTest(command=command):
                result = subprocess.run(command, cwd=self.root, text=True, capture_output=True, timeout=30)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("genome", result.stdout + result.stderr)
                self.assertFalse(image.exists())
                self.assertEqual(words.read_bytes(), b"L I head p0")
        trial.write_bytes(settings + b"realw 3\n")
        subprocess.check_output([SERVICE, "seed", trial, image], cwd=self.root, timeout=30)
        self.assertGreater(image.stat().st_size, 0)

    def test_managed_words_use_the_same_file_as_their_checkpoint(self):
        from test_profile_checkpoint import native_value

        profile = self.state.parent
        genome = profile / "pi.genome"
        genome.write_bytes(b"days 1\nattempts 0\ncap 40\nshards 1\ndreams 0\nnightwords 0\n")
        vocab = profile / "pi_vocab.txt"
        vocab.write_bytes(b"L I head p0")
        out = self.root / "out"
        alternate = out / "alt.txt"
        alternate.write_bytes(b"L I last p0")

        def files():
            return {p.name: p.read_bytes() for p in profile.iterdir() if p.is_file()}

        with self.store.session():
            # Both a fresh checkpoint and a resumed one must refuse a
            # different vocabulary before writing anything to either file.
            for wrong, right in (("out/alt.txt", vocab), ("out/pi_vocab.txt", "./.pi-profile/pi_vocab.txt")):
                saved = files()
                result = subprocess.run([MIND, wrong], cwd=self.root, text=True,
                                        capture_output=True, timeout=120)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("managed vocabulary", result.stdout + result.stderr)
                self.assertEqual(files(), saved)
                self.assertEqual(alternate.read_bytes(), b"L I last p0")
                self.assertFalse((out / "pi_vocab.txt").exists())
                subprocess.check_output([MIND, right], cwd=self.root, timeout=120)
                state = native_value((profile / "pi_mind.state").read_text())["state"]
                peer = native_value((profile / "pi_host.words").read_text())
                self.assertEqual(state["lib"], peer["lib"])
                self.assertEqual(vocab.read_text().splitlines(), ["L I head p0"])
            subprocess.check_output([SERVICE], cwd=self.root, timeout=120)
            self.assertEqual((out / "mindsvc-final-lib.txt").read_text().splitlines(), ["L I head p0"])

        # An independent working directory still accepts an explicit
        # vocabulary and settings without joining the managed session.
        standalone = self.root / "standalone"
        (standalone / "out").mkdir(parents=True)
        saved = files()
        subprocess.check_output([MIND, alternate, "full", "nodream", genome, "-"],
                                cwd=standalone, timeout=120)
        self.assertEqual(alternate.read_text().splitlines(), ["L I last p0"])
        self.assertEqual(files(), saved)

    def test_completed_workers_share_policy_and_withdraw_corrected_tasks(self):
        from test_profile_checkpoint import native_value

        profile = self.state.parent
        genome = profile / "pi.genome"
        lesson = profile / "chat_lessons.txt"
        image = profile / "pi_softwell.swssd"
        checkpoint = profile / "pi_mind.state"
        out = self.root / "out"
        settings = b"days 1\ncap 40\nshards 1\ndreams 0\nnightwords 0\n"
        taught = "taught: parcel count"
        word = b"heed1 brim sum 2,3 7\nheed1 brim product 2,3 12\n"
        genome.write_bytes(settings + b"attempts 64\n")
        # Identity fits every search and held input for both tasks.
        # The second lesson disagrees at 12, a practice-only check.
        lesson.write_bytes(word + b"task numbers parcel count := n\n"
                            b"task numbers dozen bonus := ite == n 12 99 n\n")

        def run(*args):
            with self.store.session():
                subprocess.check_output(args, cwd=self.root, timeout=120)

        def compare(day):
            run(SERVICE)
            rows = (out / "mindsvc-final-episodes.txt").read_text().splitlines()
            report = (out / "mindsvc-run-report.txt").read_text().splitlines()
            run(MIND)
            for vocab in (out / "mindsvc-final-lib.txt", profile / "pi_vocab.txt"):
                self.assertEqual(vocab.read_text().splitlines(), ["L L map + e 1 p0"])
            saved = native_value(checkpoint.read_text())
            self.assertEqual((saved["day"], saved["end"]), (day + 1, day))
            state = saved["state"]
            self.assertIn(f"mind_sw_steps {state['mind_sw_steps']}", report)
            self.assertEqual({r[0]: r[1] for r in map(json.loads, rows)}, state["episodes"])
            return state

        before = compare(1)
        self.assertIn(taught, before["episodes"])
        self.assertEqual(before["task_tried"]["taught: dozen bonus"], 1)
        self.assertNotIn("taught: dozen bonus", before["episodes"])
        self.assertIn("x^2", before["episodes"])
        self.assertEqual(before["comp_set"], {})
        anchor = self.store.commit(anchor=True)

        # Branch the image explicitly, even with the teacher journal still
        # present. The standalone run cannot verify a profile-only task.
        # Its compacted disk must match the branch's logical checkpoint.
        source = image.read_bytes()
        run(SERVICE, "load", image)
        preview = (out / "mindsvc-load-episodes.txt").read_text().splitlines()
        self.assertEqual({json.loads(row)[0] for row in preview}, set(before["episodes"]) - {taught})
        self.assertEqual(image.read_bytes(), source)
        branch = out / "independent.swssd"
        run(SERVICE, "run", image, branch)
        rows = (out / "mindsvc-final-episodes.txt").read_text().splitlines()
        logical = {r[0]: r for r in map(json.loads, rows)}
        self.assertNotIn(taught, logical)
        self.assertIn("x^2", logical)
        run(SERVICE, "load", branch)
        rows = (out / "mindsvc-load-episodes.txt").read_text().splitlines()
        self.assertEqual({r[0]: r for r in map(json.loads, rows)}, logical)
        self.assertEqual(image.read_bytes(), source)

        # A zero-attempt day makes the withdrawal visible before relearning.
        genome.write_bytes(settings + b"attempts 0\nrot 3\ncomp 1\n")
        lesson.write_bytes(word + b"task numbers parcel count := + n n\n")
        after = compare(2)
        self.assertEqual(after["day_d"], "grids")
        self.assertEqual(after["comp_set"]["two hours later"], "time")
        self.assertEqual(after["comp_set"]["squares of evens"], "lists")
        self.assertEqual(after["predictions"], before["predictions"])
        self.assertNotIn(taught, after["episodes"])
        self.assertIn("x^2", after["episodes"])

        # Standalone reload uses the image alone. The changed policy and
        # correction must be on the virtual disk, not just in the report.
        original = image.read_bytes()
        subprocess.check_output([SERVICE, "load", image], cwd=self.root, timeout=120)
        self.assertEqual(image.read_bytes(), original)
        lines = (out / "mindsvc-load-report.txt").read_text().splitlines()
        self.assertIn("attempts 0", lines)
        self.assertIn("comp 1", lines)
        self.assertIn("rot 3", lines)
        records = (out / "mindsvc-load-episodes.txt").read_text().splitlines()
        self.assertEqual({r[0]: r[1] for r in map(json.loads, records)}, after["episodes"])

        # Preserve the virtual file's byte sum and update the image hash.
        # The policy must also agree with the saved practice checkpoint.
        self.assertEqual(original[:8], b"SWPG0001")
        body = original[:-32].replace(b"attempts 0\ncap 40\n", b"attempts 1\ncap 30\n")
        self.assertNotEqual(body, original[:-32])
        damaged = body + hashlib.sha256(body).digest()
        with self.store.session():
            image.write_bytes(damaged)
            saved = branch.read_bytes()
            for args in ([], ["load", image], ["run", image, branch]):
                result = subprocess.run([SERVICE, *args], cwd=self.root, capture_output=True,
                                        text=True, timeout=120)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("checkpoint and stored genome disagree", result.stdout + result.stderr)
                self.assertEqual(image.read_bytes(), damaged)
                self.assertEqual(branch.read_bytes(), saved)
            image.write_bytes(original)

        # Invalid policy input cannot start a different life or replace
        # either saved worker. Rolling back restores the original lesson.
        genome.write_bytes(b"days 1\nattempts unknown\n")
        vocab = profile / "pi_vocab.txt"
        for command in ([SERVICE], [MIND], [MIND, vocab, "full", "nodream", genome],
                        [MIND, vocab, "full", "nodream", "./.pi-profile/pi.genome"]):
            with self.store.session():
                previous = (image.read_bytes(), checkpoint.read_bytes())
                result = subprocess.run(command, cwd=self.root, capture_output=True,
                                        text=True, timeout=120)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("invalid profile genome", result.stdout + result.stderr)
                self.assertEqual((image.read_bytes(), checkpoint.read_bytes()), previous)
        # An explicit alternate genome remains a supported experiment.
        custom = out / "pi.genome"
        custom.write_bytes(settings + b"attempts 0\nrot 6\n")
        run(MIND, vocab, "full", "nodream", custom, "-")
        self.assertEqual(native_value(checkpoint.read_text())["state"]["day_d"], "probability")
        self.store.restore(anchor)
        genome.write_bytes(settings + b"attempts 0\n")
        self.assertIn(taught, compare(2)["episodes"])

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
