"""Ground travel words in observed movement across managed chat restarts."""
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

from profile_checkpoint import ProfileStore
from test_body_chat import signed


CHAT = Path(sys.argv.pop(1)).resolve() if __name__ == "__main__" and len(sys.argv) > 1 else None
STATIONS = "Body stations trace"
LESSONS = ("Body visit 6", "Body teach sava nera",       # right two from station 4
           "Body visit 3", "Body teach tala miro",       # left three
           "Body visit 6", "Body teach sava tala")       # right three


@unittest.skipUnless(CHAT, "supply native chat")
class StationChat(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        (self.root / "out").mkdir()
        profile = self.root / ".pi-profile"
        profile.mkdir()
        (profile / "active").write_bytes(b"1\n")
        self.state = profile / "body.state"
        scripts = self.root / "tools"
        scripts.mkdir()
        shutil.copy2(Path(__file__).with_name("profile_checkpoint.py"), scripts)
        self.store = ProfileStore(self.root)

    def chat(self, *lines):
        # Every call restarts both the managed session and the native process.
        with self.store.session():
            output = subprocess.check_output(
                [CHAT], input="\n".join(lines) + "\n", cwd=self.root, encoding="utf-8", timeout=60)
        replies = output.splitlines()
        self.assertEqual(len(replies), len(lines) + 1, output)
        self.assertTrue(replies[-1].startswith("Goodbye."), output)
        return replies[:-1]

    def snapshot(self, *commands):
        replies = self.chat(*commands, STATIONS, "Body trace", "Body sense", "Body episode trace")
        report, trace, sense, episode = map(json.loads, replies[-4:])
        if commands and commands[-1].endswith(" trace"):
            self.assertEqual(json.loads(replies[-5]), report)
        self.assertEqual(set(report), {"at", "tick", "bounds", "visits", "lessons", "teachable"})
        frames = trace["frames"]
        self.assertEqual(frames[-1]["sense"], sense)
        self.assertEqual([f["sense"]["tick"] for f in frames], list(range(sense["tick"] + 1)))
        self.assertEqual((report["tick"], episode["tick"]), (sense["tick"], sense["tick"]))
        self.assertEqual(report["at"], sense["x"] + 1)
        return report, frames

    def check_walk(self, history, frames, start, destination, load):
        self.assertEqual(frames[:len(history)], history)
        prior = history[-1]["sense"]
        self.assertEqual(prior["x"], start - 1)
        stride = 1 if destination > start else -1
        positions = []
        for frame in frames[len(history):]:
            sensor = frame["sense"]
            if sensor["x"] != prior["x"]:
                self.assertEqual(frame["action"], "right" if stride == 1 else "left")
                self.assertEqual(sensor["event"], "walked")
                self.assertEqual(sensor["energy"], prior["energy"] - 2)
                self.assertEqual(sensor["fatigue"], prior["fatigue"] + 2)
                positions.append(sensor["x"] + 1)
            prior = sensor
        self.assertEqual(positions, list(range(start + stride, destination + stride, stride)))
        self.assertEqual((prior["x"], prior["target"]), (destination - 1, destination))
        self.assertEqual((prior["event"], prior["raised"], prior["effort"]), ("lifted", 1, load))

    def move(self, before, command, destination):
        initial, history = before
        report, frames = self.snapshot(command)
        start = initial["at"]
        load = initial["bounds"][0]
        self.check_walk(history, frames, start, destination, load)
        visit = {"from": start, "to": destination, "load": load, "lifted": 1,
                 "tick": report["tick"], "action": 1 if destination < start else 2,
                 "stride": abs(destination - start), "steps": 10}
        self.assertEqual(report, dict(initial, at=destination, tick=len(frames) - 1,
                                      visits=initial["visits"] + [visit],
                                      teachable=int(command.startswith("Body visit "))))
        return report, frames

    def teach(self, before, words):
        report, history = before
        move = report["visits"][-1]
        row = words.lower().split() + [move["from"], move["to"]]
        expected = dict(report, lessons=report["lessons"] + [row], teachable=0)
        saved = self.snapshot(f"Body teach {words} trace")
        self.assertEqual(saved, (expected, history))
        return saved

    def reject(self, before, *commands):
        original = self.state.read_bytes()
        replies = self.chat(*commands)
        for command, reply in zip(commands, replies):
            self.assertFalse(reply.startswith("{"), (command, reply))
        self.assertEqual(self.state.read_bytes(), original)
        self.assertEqual(self.snapshot(), before)
        return replies

    def test_ambiguous_words_need_a_link_then_an_unseen_pair_moves_the_body(self):
        start = self.snapshot("Body episode 4 0 1")
        first = self.move(start, "Body visit 6 trace", 6)
        first = self.teach(first, "SaVa NeRa")
        second = self.move(first, "Body visit 3 trace", 3)
        second = self.teach(second, "tala miro")
        # With the two pairs disconnected this could mean left two or right three.
        unknown, ambiguous, _ = self.reject(
            second, "Body interpret miro unknown", "Body interpret miro nera", "Body follow miro nera trace")
        for reply in (unknown, ambiguous):
            self.assertTrue(reply.startswith("I need"), reply)
        self.assertIn("Body teach miro unknown", unknown)
        for cue in ("left 2", "right 3", "Body visit 1", "Body visit 6", "Body teach miro nera"):
            self.assertIn(cue, ambiguous)
        pending = self.move(second, "Body visit 6", 6)
        self.assertIn("Pi checkpoint saved", self.chat("Checkpoint Pi")[0])
        journal = self.state.read_bytes()
        linked = self.teach(pending, "sava tala")
        interpretation = self.chat("Body interpret miro nera")[0]
        self.assertIn("left", interpretation.lower())
        self.assertEqual(self.snapshot(), linked)
        inferred = self.move(linked, "Body follow miro nera trace", 4)
        self.reject(inferred, "Body teach other pair trace")

        # Roll back the language and pose together. The old unanswered
        # question must again be ambiguous, with the visit still teachable.
        self.chat("Rollback Pi")
        self.assertEqual(self.snapshot(), pending)
        self.assertEqual(self.state.read_bytes(), journal)
        self.assertTrue(self.chat("Body interpret miro nera")[0].startswith("I need"))
        self.assertEqual(self.teach(pending, "sava tala"), linked)
        direct = self.move(linked, "Body visit 4 trace", 4)
        self.assertEqual(direct[1], inferred[1])

    def test_words_follow_displacement_across_episodes_and_strengths(self):
        taught = self.snapshot("Body episode 4 0 1", *LESSONS)
        self.assertEqual(len(taught[0]["lessons"]), 3)
        elsewhere = self.snapshot("Body episode 9 1 3")
        self.assertEqual(elsewhere[0]["visits"], [])
        self.assertEqual(elsewhere[0]["lessons"], taught[0]["lessons"])
        self.assertEqual(elsewhere[0]["bounds"], [1, 5])
        left = self.move(elsewhere, "Body follow nera miro", 7)
        right = self.move(left, "Body follow SaVa TaLa trace", 10)
        self.reject(right, "Body follow tala sava trace", "Body follow miro sava trace",
                    "Body follow nera tala trace")
        edge = self.snapshot("Body episode 1 0 1")
        self.reject(edge, "Body follow miro nera trace")
        self.assertEqual(self.move(edge, "Body follow nera sava", 3)[0]["bounds"], [6, 6])

    def test_conflicts_and_duplicates_do_not_consume_a_demonstration(self):
        start = self.snapshot("Body episode 4 0 1", *LESSONS)
        self.reject(start, "Body teach more labels trace")
        again = self.snapshot("Body episode 4 0 1", "Body visit 6 trace")
        self.reject(again, "Body teach sava nera trace", "Body teach miro nera trace",
                    "Body teach same same trace", "Body teach single", "Body teach a b c",
                    "Body teach " + "a" * 49 + " nera trace")
        accepted = self.teach(again, "東 nera")
        self.assertEqual(self.snapshot(), accepted)
        self.move(accepted, "Body follow 東 tala trace", 9)

    def test_route_completion_controls_travel_and_supplies_the_safe_load(self):
        start = self.snapshot("Body episode 2 1 3")
        visit = self.move(start, "Body visit 5 trace", 5)
        pending = self.snapshot("Body route 4 6 2")
        self.assertEqual(pending[0]["teachable"], 0)
        self.assertEqual(pending[0]["visits"], visit[0]["visits"])
        self.reject(pending, "Body visit 8 trace", "Body teach sava tala trace")
        delivered = self.snapshot("Body finish")
        self.assertEqual(delivered[0]["bounds"], [3, 5])
        moved = self.move(delivered, "Body visit 8 trace", 8)
        self.assertEqual([v["load"] for v in moved[0]["visits"]], [1, 3])
        self.assertEqual(self.snapshot(), moved)
        self.chat("Body lower")
        closed = self.snapshot()
        self.reject(closed, "Body visit 11 trace", "Body teach sava tala trace")

    def test_edge_to_edge_walk_after_a_delivery_has_no_position_reset(self):
        start = self.snapshot("Body episode 1 0 1", "Body next 6")
        self.reject(start, "Body visit 1 trace", "Body visit 0 trace", "Body visit 13 trace",
                    "Body visit 02 trace", "Body visit 4 extra", "Body follow a b trace")
        far = self.move(start, "Body visit 12 trace", 12)
        back = self.move(far, "Body visit 1 trace", 1)
        self.assertEqual(self.snapshot(), back)

    def test_interpret_uses_walks_including_the_disambiguating_example(self):
        self.chat("Body episode 4 0 1", "Body visit 6", "Body teach derecha dos",
                  "Body visit 3", "Body teach 三 左", "Body visit 6", "Body teach derecha 三")
        before = self.state.read_bytes()
        gloss, reason = self.chat("Interpret 左 dos", "Why?")
        self.assertEqual(gloss, "left 2")
        for phrase in ("derecha dos", "三 左", "derecha 三"):
            self.assertIn(phrase, reason)
        self.assertEqual(self.state.read_bytes(), before)
        _, text, body = self.chat("Teach language 左 dos => pause", "Interpret 左 dos", "Body interpret 左 dos")
        self.assertEqual(text, "pause")
        self.assertIn("left 2", body)
        self.assertEqual(self.state.read_bytes(), before)
        other = self.snapshot("Body episode 9 1 3")
        self.move(other, "Body follow 左 dos trace", 7)

    def test_replay_rejects_walk_gaps_and_anachronistic_lessons(self):
        original = self.snapshot("Body episode 4 0 1", *LESSONS, "Body follow miro nera")
        valid = self.state.read_bytes()
        version, _, payload = valid.decode().split("\n", 2)
        self.assertEqual(version, "pi-body-3")
        for changed, wrong in (("4 5 6", "4 6"), ("6 5 4 3", "6 7 4 3"),
                               ("visit 2 3 3", "visit 2 3 0"), ("visit 2 2 1", "visit 2 2 2"),
                               ("follow 3", "follow 2"), ("follow 3", "follow 4"),
                               ("follow 3 miro nera", "follow 3 unknown nera")):
            self.assertIn(changed, payload)
            forged = signed(payload.replace(changed, wrong, 1)).replace(b"pi-body-1", b"pi-body-3", 1)
            self.state.write_bytes(forged)
            for response in self.chat(STATIONS, "Body visit 5"):
                self.assertIn("could not verify", response)
            self.assertEqual(self.state.read_bytes(), forged)
        self.state.write_bytes(valid)
        self.assertEqual(self.snapshot(), original)
        # Follow a previously demonstrated pair that is already known
        # after lesson one. Downgrading the saved prefix is still invalid.
        self.chat("Body episode 4 0 1", "Body follow sava nera")
        payload = self.state.read_bytes().decode().split("\n", 2)[2]
        self.assertIn("follow 3", payload)
        self.state.write_bytes(signed(payload.replace("follow 3", "follow 1")).replace(b"pi-body-1", b"pi-body-3", 1))
        self.assertIn("could not verify", self.chat(STATIONS)[0])

    def test_calibration_changes_preserve_station_proofs_and_manual_bounds(self):
        self.chat("Body learn", "Body episode 4 0 1", *LESSONS)
        self.chat("Body adapt 5", "Body adapt 6", "Body episode 4 0 1")
        before = self.snapshot()
        self.assertEqual(len(before[0]["lessons"]), 3)
        current, _, later = self.chat("Body current 6", "Body lower", "Body current 6")
        self.assertIn("I can lift", current)
        self.assertEqual(current, later)
        self.assertEqual(self.chat("Interpret miro nera"), ["left 2"])
        self.reject(self.snapshot(), "Body follow miro nera trace")

    def test_visit_limit_restarts_with_a_new_episode(self):
        commands = ("Body visit 5", "Body visit 4") * 6
        full = self.snapshot("Body episode 4 0 1", *commands)
        self.assertEqual(len(full[0]["visits"]), 12)
        self.reject(full, "Body visit 5 trace")
        fresh = self.snapshot("Body episode 4 0 1")
        self.assertEqual(fresh[0]["visits"], [])
        self.move(fresh, "Body visit 5", 5)

    def test_full_vocabulary_keeps_the_earliest_demonstration(self):
        for start, stop in ((0, 12), (12, 24), (24, 32)):
            commands = ["Body episode 4 0 1"]
            for i in range(start, stop):
                target, word = (5, "sava") if i % 2 == 0 else (4, "miro")
                commands.extend((f"Body visit {target}", f"Body teach {word} step{i}"))
            report, _ = self.snapshot(*commands)
            self.assertEqual(len(report["lessons"]), stop)
        full = self.snapshot("Body visit 5 trace")
        self.reject(full, "Body teach sava extra trace")
        fresh = self.snapshot("Body episode 4 0 1")
        self.assertEqual(fresh[0]["lessons"], full[0]["lessons"])
        self.move(fresh, "Body follow sava step0 trace", 5)


if __name__ == "__main__":
    unittest.main()
