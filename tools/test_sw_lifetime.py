"""Follow one simulated clock from chat through both workers and rollback."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import unittest

from test_object_chat import ManagedChat

ROOT = Path(__file__).resolve().parents[1]
CHAT = SELF = MIND = SERVICE = None
if __name__ == "__main__":
    if len(sys.argv) < 5:
        raise SystemExit("usage: test_sw_lifetime.py CHAT SELF MIND MINDSVC")
    CHAT, SELF, MIND, SERVICE = (Path(p).resolve() for p in sys.argv[1:5])
    del sys.argv[1:5]

CLOCK = "Softwell clock trace"
START = "Body episode 4 0 1"
TASK = "route 6 2 for walk from 6 to @station | entrega"


def edit_clock(blob, replacement):
    # V1–V5 records predate the clock. The checksum detects damage but
    # cannot authenticate a writer who deliberately rebuilds a legacy record.
    version, _, *lines = blob.decode().splitlines()
    lines = [line for line in lines if not line.startswith("clock ")]
    if replacement is not None:
        lines.insert(-1, replacement)
    payload = "\n".join(lines)
    digest = list(struct.unpack(">8I", hashlib.sha256(payload.encode()).digest()))
    return f"{version}\n{digest}\n{payload}".encode()


@unittest.skipUnless(CHAT and SELF and MIND and SERVICE, "supply all four native programs")
class Lifetime(ManagedChat):
    binary = CHAT

    def setUp(self):
        super().setUp()
        self.out = self.root / "out"
        self.profile = self.state.parent
        self.image = self.profile / "pi_softwell.swssd"

    def snapshot(self, *turns):
        *replies, clock, trace = self.chat(*turns, CLOCK, "Body trace")
        clock = json.loads(clock)
        frames = json.loads(trace)["frames"]
        self.assertEqual([f["sense"]["tick"] for f in frames], list(range(len(frames))))
        self.assertEqual(clock["scene_tick"], len(frames) - 1)
        self.assertEqual(clock["tick"], clock["base"] + len(frames) - 1)
        self.assertGreater(clock["steps"], 0)
        return replies, clock, frames

    def observe(self, tick):
        # Start each reader independently. An observation and a day of
        # mental practice cannot manufacture a simulated physical tick.
        original = self.state.read_bytes()
        with self.store.session():
            output = subprocess.check_output([SELF, "ask", CLOCK], cwd=self.root, text=True, timeout=90)
            self.assertEqual(json.loads(output)["tick"], tick)
        trace = self.out / "host.trace"
        report = self.out / "mindsvc-run-report.txt"
        for log in (trace, report):
            log.unlink(missing_ok=True)
        with self.store.session():
            subprocess.check_output([SERVICE], cwd=self.root, timeout=120)
            self.assertIn(f"observed_tick {tick}", report.read_text().splitlines())
        with self.store.session():
            subprocess.check_output([MIND, self.profile / "pi_vocab.txt", "full", "nodream",
                                     self.profile / "pi.genome", "-", trace], cwd=self.root, timeout=120)
            self.assertEqual(json.loads(trace.read_text().splitlines()[0])["observed_tick"], tick)
        self.assertEqual(self.state.read_bytes(), original)

    def test_identical_episodes_and_visits_advance_once(self):
        zero = json.loads(self.chat(CLOCK)[0])
        self.assertEqual((zero["base"], zero["scene_tick"], zero["tick"]), (0, 0, 0))
        self.assertGreater(zero["steps"], 0)
        self.assertFalse(self.state.exists())
        _, first, frames = self.snapshot(START)
        self.assertEqual(first["base"], 0)
        self.assertGreater(first["tick"], 0)
        _, second, repeated = self.snapshot(START)
        self.assertEqual(repeated, frames)
        self.assertEqual(second["tick"], 2 * first["tick"])
        replies, named, _ = self.snapshot("Body call luna", "Where is luna?")
        self.assertIn("station 4", replies[1])
        self.assertEqual(named, second)
        _, moved, later = self.snapshot("Body visit 6")
        self.assertEqual(later[:len(repeated)], repeated)
        self.assertGreater(moved["tick"], named["tick"])
        self.assertEqual(moved["tick"] - named["tick"], len(later) - len(repeated))
        self.assertEqual(self.snapshot()[1:], (moved, later))

    def test_plan_correction_delivery_and_workers_follow_the_same_clock(self):
        (self.profile / "pi.genome").write_bytes(
            b"days 1\nattempts 1\ncap 40\nshards 1\ndreams 0\nnightwords 0\n")
        _, original, frames = self.snapshot("Teach language entrega => continue", START, "Body study 6")
        self.observe(original["tick"])
        plan, same, _ = self.snapshot("Body plan " + TASK, "Checkpoint Pi")
        self.assertIn("job 1 of 8", plan[0])
        self.assertEqual(same, original)
        paths = [self.state, self.image, self.profile / "pi_mind.state", self.profile / "demonstrations.txt"]
        saved = [p.read_bytes() for p in paths]
        refused, still, _ = self.snapshot("Example: walk from 2 to 5 => 99", "Body act " + TASK)
        self.assertIn("No changes made", refused[1])
        self.assertEqual((still, self.state.read_bytes()), (original, saved[0]))
        self.chat("Rollback Pi")
        delivered, after, more = self.snapshot("Body act " + TASK)
        self.assertIn("2 of 8", delivered[0])
        self.assertGreater(after["tick"], original["tick"])
        self.assertEqual(more[:len(frames)], frames)
        self.assertEqual(after["tick"] - original["tick"], len(more) - len(frames))
        self.observe(after["tick"])
        # Simulate a stopped session halfway through replacing a generation.
        # Automatic recovery must restore the delivery, including the image.
        committed = [p.read_bytes() for p in paths]
        with self.assertRaisesRegex(RuntimeError, "interrupted"):
            with self.store.session():
                self.state.write_bytes(saved[0])
                self.image.write_bytes(b"")
                raise RuntimeError("interrupted")
        self.assertEqual(self.snapshot()[1:], (after, more))
        self.assertEqual([p.read_bytes() for p in paths], committed)
        # Explicit rollback still targets the earlier user checkpoint.
        self.chat("Rollback Pi")
        self.assertEqual([p.read_bytes() for p in paths], saved)
        self.assertEqual(self.snapshot()[1:], (original, frames))
        self.observe(original["tick"])

    def test_first_launch_preserves_legacy_scene_and_probe_policy(self):
        from test_profile_checkpoint import link_or_copy

        # Import a real standalone scene, including its last touch of an
        # object now out of view. The profile does not yet exist.
        (self.profile / "active").unlink()
        self.profile.rmdir()
        for name in ("examples", "src"):
            link_or_copy(ROOT / name, self.root / name)
        shutil.copy2(ROOT / "tools" / "repair_memory.py", self.root / "tools" / "repair_memory.py")
        shutil.copy2(ROOT / "pi", self.root / "pi")
        binary = self.out / ("pi-chat" + CHAT.suffix)
        shutil.copy2(CHAT, binary)
        os.utime(binary, None)
        output = subprocess.check_output(
            [binary], cwd=self.root, timeout=120, text=True,
            input=f"{START}\nBody call luna\nBody visit 6\nOptimize Softwell\nBody trace\n")
        self.assertIn("Promoted Softwell optimization.", output)
        frames = json.loads(output.splitlines()[-2])["frames"]
        legacy = self.out / "body.state"
        legacy.write_bytes(edit_clock(legacy.read_bytes(), None))
        files = [legacy, self.out / "probe_search.state", self.out / "probe_execution.state"]
        for name in ("pi_mind.state", "pi_softwell.swssd", "scratch.state"):
            (self.out / name).write_bytes(b"diagnostic")
        reply = subprocess.check_output(
            [sys.executable, self.root / "pi"], cwd=self.root, timeout=120, text=True,
            input=f"Where are you?\nWhere is luna?\nSoftwell optimization status\n{CLOCK}\n")
        lines = reply.splitlines()
        self.assertIn("station 6", lines[0])
        self.assertIn("station 4", lines[1])
        self.assertIn("Promoted Softwell optimization.", lines[2])
        clock = json.loads(lines[3])
        self.assertEqual((clock["base"], clock["tick"]), (0, len(frames) - 1))
        for path in files:
            self.assertEqual((self.profile / path.name).read_bytes(), path.read_bytes())
        for name in ("pi_mind.state", "pi_softwell.swssd", "scratch.state"):
            self.assertFalse((self.profile / name).exists())
        _, current, after = self.snapshot("Body visit 5")
        self.assertEqual(current["tick"], len(after) - 1)
        self.assertGreater(current["tick"], clock["tick"])
        self.assertIn(b"\nclock ", self.state.read_bytes())

    def test_resigned_clock_must_match_physical_replay(self):
        self.chat(START, "Checkpoint Pi")
        before = self.state.read_bytes()
        clock = next(row for row in before.decode().splitlines() if row.startswith("clock "))
        _, base, local = clock.split()
        for corrupt in (edit_clock(before, f"clock {base} {int(local)+1}"),
                        edit_clock(before, f"clock -1 {local}"), before + b"!"):
            self.state.write_bytes(corrupt)
            result, _ = self.inspect(CLOCK, "Body visit 6")
            self.assertEqual(json.loads(result), {"error": "invalid clock"})
        self.chat("Rollback Pi")
        self.assertEqual(self.state.read_bytes(), before)
        self.assertEqual(self.snapshot()[1]["scene_tick"], int(local))

    def test_workers_reject_invalid_clock_before_seeding_or_resuming(self):
        genome = self.profile / "pi.genome"
        genome.write_bytes(b"days 1\nattempts 1\ncap 40\nshards 1\ndreams 0\nnightwords 0\n")
        _, clock, _ = self.snapshot(START)
        trace = self.out / "host.trace"
        report = self.out / "mindsvc-run-report.txt"
        commands = ([SERVICE], [MIND, self.profile / "pi_vocab.txt", "full", "nodream", genome, "-", trace])

        def profile_bytes():
            return {p.name: p.read_bytes() for p in self.profile.iterdir() if p.is_file()}

        for resume in (False, True):
            self.assertEqual(self.image.exists(), resume)
            self.assertEqual((self.profile / "pi_mind.state").exists(), resume)
            self.chat("Checkpoint Pi")
            saved = profile_bytes()
            # A checksum alone cannot detect a clock inconsistent with the pose.
            self.state.write_bytes(edit_clock(saved["body.state"], f"clock 0 {clock['scene_tick']+1}"))
            damaged = profile_bytes()
            for path in (trace, report):
                path.unlink(missing_ok=True)
            for command in commands:
                with self.subTest(resume=resume, worker=command[0].name), self.store.session():
                    result = subprocess.run(command, cwd=self.root, capture_output=True, text=True, timeout=120)
                    self.assertNotEqual(result.returncode, 0)
                    self.assertIn("could not verify the simulation clock", result.stdout + result.stderr)
                    self.assertEqual(profile_bytes(), damaged)
                    self.assertFalse(trace.exists() or report.exists())
            self.assertEqual(json.loads(self.inspect(CLOCK)[0]), {"error": "invalid clock"})
            self.chat("Rollback Pi")
            self.assertEqual(profile_bytes(), saved)
            self.observe(clock["tick"])

    def test_empty_image_is_never_replaced_with_a_new_machine(self):
        (self.profile / "pi.genome").write_bytes(
            b"days 1\nattempts 0\ncap 40\nshards 1\ndreams 0\nnightwords 0\n")
        with self.store.session():
            self.image.write_bytes(b"")
            result = subprocess.run([SERVICE], cwd=self.root, capture_output=True, text=True, timeout=120)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("empty or unreadable", result.stdout + result.stderr)
            self.assertEqual(self.image.read_bytes(), b"")
            self.assertFalse((self.profile / "pi_softwell.words").exists())


if __name__ == "__main__":
    unittest.main(verbosity=2)
