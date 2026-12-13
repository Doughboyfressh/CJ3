"""Exercise live lift tests, their consequences and learned corrections across restarts."""
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

from profile_checkpoint import ProfileStore


CHAT = Path(sys.argv.pop(1)).resolve() if __name__ == "__main__" else None
VIEW = ("Body episode trace", "Body trace", "Body sense")
MODEL = "Body instrument trace"


@unittest.skipUnless(CHAT, "supply native chat")
class EpisodeChat(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        (self.root / "out").mkdir()
        profile = self.root / ".pi-profile"
        profile.mkdir()
        (profile / "active").write_bytes(b"1\n")
        scripts = self.root / "tools"
        scripts.mkdir()
        shutil.copy2(Path(__file__).with_name("profile_checkpoint.py"), scripts)
        self.store = ProfileStore(self.root)

    def chat(self, *lines):
        # Every call opens a new managed session and native process.
        with self.store.session():
            result = subprocess.check_output(
                [CHAT], input="\n".join(lines) + "\n", cwd=self.root, encoding="utf-8", timeout=60)
        replies = result.splitlines()
        self.assertTrue(replies[-1].startswith("Goodbye."), result)
        self.assertEqual(len(replies) - 1, len(lines), result)
        return replies[:-1]

    def snapshot(self, *commands):
        *replies, report, trace, sense = self.chat(*commands, *VIEW)
        report, trace, sense = map(json.loads, (report, trace, sense))
        if commands and commands[-1].endswith(" trace"):
            self.assertEqual(json.loads(replies[-1]), report)
        frames = trace["frames"]
        self.assertEqual([f["sense"]["tick"] for f in frames], list(range(report["tick"] + 1)))
        self.assertEqual(frames[-1]["sense"], sense)
        self.assertFalse({"kind", "delta", "strength", "mass", "world"} & sense.keys())
        return report, frames

    def check_cargo(self, before, requested, choice, auto=False):
        old, history = before
        self.assertEqual(self.snapshot(), before)
        report, frames = self.snapshot("Body auto" if auto else f"Body next {requested} trace")
        self.assertEqual(frames[:len(history)], history)
        cleanup = ["lower", "release"] if history[-1]["sense"]["raised"] else []
        moves = cleanup + ["rest"] * 3 + ["grip", "lift"]
        self.assertEqual([f["action"] for f in frames[len(history):]], moves)
        self.assertEqual(report, dict(old, choice=choice, lifted=1, tick=old["tick"] + len(moves)))
        sense = frames[-1]["sense"]
        self.assertEqual((sense["effort"], sense["raised"], sense["event"]), (choice, 1, "lifted"))
        self.assertEqual(self.snapshot(), (report, frames))
        self.assertEqual(self.snapshot(f"Body next {requested}"), (report, frames))
        return report, frames

    def test_deep_probes_and_cargo_share_one_timeline(self):
        self.chat("Body invent", "Body challenge deep")
        for at, kind, size, bits, requested, choice in (
                (1, 0, 1, [1], 2, 2), (12, 1, 5, [0, 0], 6, 1), (2, 2, 5, [0, 1], 4, 4)):
            with self.subTest(at=at, kind=kind):
                scene = f"{at} {kind} {size}"
                run = json.loads(self.chat(f"Body diagnose {scene} trace")[0])
                report, frames = self.snapshot(f"Body episode {scene} trace")
                self.assertEqual(set(report), {"ops", "bits", "prediction", "actions", "steps", "tick"})
                for key in ("ops", "bits", "prediction", "steps"):
                    self.assertEqual(report[key], run[key])
                self.assertEqual((report["bits"], report["prediction"]), (bits, kind))
                self.assertGreater(report["steps"], 0)
                setup = at + 6 + int(at >= 3)
                probes = frames[setup + 1:]
                moves = ["rest"] * 3 + ["grip", "lift"]
                if len(bits) == 2:
                    moves += ["rest", "grip", "lift"]
                self.assertEqual([f["action"] for f in probes], moves)
                self.assertEqual(report["actions"], len(moves))
                lifts = [f["sense"]["raised"] for f in frames if f["action"] == "lift"]
                self.assertEqual(lifts, [1, 1, 0] + bits)
                self.check_cargo((report, frames), requested, choice)

    def test_live_counterexample_repairs_the_action_and_the_saved_test(self):
        case = "Body episode 2 2 5 trace"
        _, _, initial, checkpoint = self.chat("Body invent", "Body challenge", MODEL, "Checkpoint Pi")
        self.assertIn("Pi checkpoint saved", checkpoint)
        wrong, frames = self.snapshot(case)
        self.assertEqual((wrong["prediction"], wrong["observed"], wrong["revised"]), (1, 2, 1))
        self.assertEqual(wrong["checks"], [0, 1])
        self.assertEqual((wrong["actions"], wrong["check_actions"]), (7, 10))
        checks = frames[-wrong["check_actions"]:]
        self.assertEqual(wrong["check_actions"], len(checks))
        self.assertEqual([f["action"] for f in checks], (["rest"] * 3 + ["grip", "lift"]) * 2)
        self.assertEqual([f["sense"]["raised"] for f in checks if f["action"] == "lift"], [0, 1])
        self.check_cargo((wrong, frames), 6, 6)
        saved, replay, repeated, retained = map(json.loads, self.chat(
            MODEL, "Body diagnose 2 2 5 trace", case, MODEL))
        self.assertNotEqual(saved["model"], json.loads(initial)["model"])
        self.assertEqual(saved["resolved"], json.loads(initial)["resolved"] + 1)
        self.assertEqual((replay["prediction"], repeated["prediction"]), (2, 2))
        self.assertEqual(saved, retained)
        self.chat("Rollback Pi")
        self.assertEqual(self.chat(MODEL), [initial])
        self.assertEqual(self.snapshot(case), (wrong, frames))

    def test_auto_learns_from_ordinary_use_and_retains_both_live_lessons(self):
        actions = "right reach grip lift lower lift lower lift".split()
        play = ["Body start 2 6"] + ["Body " + action for action in actions]
        self.chat(*play)
        self.assertIn("Body invent", self.chat(MODEL)[0])
        automatic = self.snapshot("Body auto")
        report, frames = automatic
        self.assertEqual([f["action"] for f in frames[1:9]], actions)
        self.assertEqual((report["prediction"], report["observed"], report["revised"]), (2, 0, 1))
        self.assertEqual((report["checks"], report["check_actions"]), ([1, 1], 12))
        self.check_cargo(automatic, 6, 6, auto=True)
        first, second = map(json.loads, self.chat(MODEL, "Body episode 2 2 5 trace"))
        self.assertEqual(first["resolved"], 13)
        self.assertEqual((second["prediction"], second["observed"], second["revised"]), (1, 2, 1))
        saved, fatigue, heavy = map(json.loads, self.chat(
            MODEL, "Body diagnose 2 0 1 trace", "Body diagnose 2 2 5 trace"))
        self.assertEqual(saved["resolved"], 14)
        self.assertEqual((fatigue["prediction"], heavy["prediction"]), (0, 2))
        self.chat("Body forget instrument", "Body invent")
        self.assertEqual(self.snapshot("Body episode 2 0 1 trace"), automatic)
        self.chat("Body forget instrument", "Body invent", *play)
        self.assertEqual(self.snapshot("Body auto"), automatic)

    def test_confirming_a_short_probe_does_not_rewrite_the_instrument(self):
        old, result, saved = map(json.loads, self.chat(
            "Body invent trace", "Body episode 2 1 1 trace", MODEL))
        self.assertEqual((result["prediction"], result["observed"], result["revised"]), (1, 1, 0))
        self.assertEqual(result["checks"], [0, 0])
        evidence = saved.pop("experience")
        self.assertEqual(len(evidence), 1)
        self.assertEqual(saved, old)
        self.assertEqual(self.snapshot()[0], result)
        self.chat("Body episode 2 1 1")
        self.assertEqual(json.loads(self.chat(MODEL)[0])["experience"], evidence)

    def test_reversing_the_lessons_preserves_an_already_correct_diagnosis(self):
        heavy = "Body episode 2 2 5 trace"
        fatigue = "Body episode 2 0 1 trace"
        first = json.loads(self.chat(heavy)[0])
        self.assertEqual((first["prediction"], first["observed"], first["revised"]), (2, 2, 0))
        correction = json.loads(self.chat(fatigue)[0])
        self.assertEqual((correction["prediction"], correction["observed"], correction["revised"]), (2, 0, 1))
        saved, a, b = map(json.loads, self.chat(
            MODEL, "Body diagnose 2 2 5 trace", "Body diagnose 2 0 1 trace"))
        self.assertEqual((len(saved["experience"]), a["prediction"], b["prediction"]), (2, 2, 0))
        self.chat("Body challenge deep")
        final = json.loads(self.chat(MODEL)[0])
        self.assertEqual(final["experience"], saved["experience"])
        self.assertEqual(final["checked"], 270)

    def test_manual_move_closes_pending_cargo_across_restart(self):
        pending, history = self.snapshot("Body episode 1 0 1 trace")
        self.assertEqual(history[-1]["sense"]["raised"], 1)
        report, frames = self.snapshot("Body lower")
        self.assertEqual(report, dict(pending, tick=pending["tick"] + 1))
        self.assertEqual(frames[:-1], history)
        self.assertEqual(frames[-1]["sense"]["event"], "lowered")
        self.assertEqual(self.snapshot(), (report, frames))
        self.assertIn("closed", self.chat("Body next 6 trace")[0])
        self.assertIn("closed", self.chat("Body episode")[0])
        self.assertEqual(self.snapshot(), (report, frames))

    def test_auto_can_finish_when_the_experiment_would_exhaust_the_scene(self):
        moves = ["rest"] * 53 + "reach grip lift lower lift lower lift".split()
        _, *results = self.chat("Body start 1 6", *("Body " + move for move in moves),
                                "Body auto", "Body sense", "Body episode trace", MODEL)
        sense = json.loads(results[-3])
        self.assertEqual((sense["event"], sense["tick"]), ("lifted", 64))
        self.assertFalse(results[-2].startswith("{"))
        self.assertIn("Body invent", results[-1])

    def test_four_unit_calibration_rejects_episode_without_changes(self):
        queries = ("Body status", "Body trace", "Body audit", MODEL)
        _, _, *before = self.chat("Body learn", "Body adapt 4", *queries)
        self.assertIn("limit is 4 units", before[0])
        self.assertIn("Body invent", before[-1])
        state = self.root / ".pi-profile" / "body.state"
        original = state.read_bytes()
        refused, *after = self.chat("Body episode 2 0 1 trace", *queries)
        self.assertIn("six-unit starting limit", refused)
        self.assertEqual(after, before)
        self.assertEqual(self.chat(*queries), before)
        self.assertEqual(state.read_bytes(), original)

    def test_unchanged_first_challenge_is_remembered_during_a_route(self):
        self.chat("Body episode 2 0 1", "Body route 3 6 2")
        before, active, message = self.chat(MODEL, "Body route trace", "Body challenge")
        self.assertIn("unchanged", message)
        checked, after, repeated = self.chat(MODEL, "Body route trace", "Body challenge trace")
        self.assertEqual(json.loads(checked), dict(json.loads(before), checked=24, added=0, revisions=[]))
        self.assertEqual(checked, repeated)
        self.assertEqual(active, after)
        finished, evidence = self.chat("Body finish trace", MODEL)
        self.assertEqual(json.loads(finished)["cargo"], 18)
        self.assertEqual(evidence, checked)

    def test_rehearsals_and_rollback_preserve_pending_cargo(self):
        self.chat("Body learn", "Body invent", "Body challenge deep")
        before = self.snapshot("Body episode 12 1 5 trace")
        work, diagnosis, *after = self.chat("Body work 19 trace", "Body diagnose 1 0 1 trace", *VIEW)
        self.assertEqual(json.loads(work)["loads"], [1, 6, 6, 6])
        self.assertEqual(json.loads(diagnosis)["prediction"], 0)
        self.assertEqual(after, self.chat(*VIEW))
        self.assertEqual(self.snapshot(), before)
        self.assertIn("Pi checkpoint saved", self.chat("Checkpoint Pi")[0])
        done = self.check_cargo(before, 6, 1)
        self.assertEqual(self.snapshot("Rollback Pi"), before)
        self.assertEqual(self.check_cargo(before, 6, 1), done)

    def test_invalid_requests_preserve_episode_and_new_start_ends_it(self):
        case = "Body episode 1 0 1 trace"
        self.assertIn("Body invent", self.chat(MODEL)[0])
        before = self.snapshot(case)
        self.assertEqual(json.loads(self.chat(MODEL)[0])["resolved"], 12)
        invalid = ["Body episode " + args + " trace" for args in (
            "0 0 1", "13 1 5", "2 3 1", "2 0 0", "2 1 6", "2 1", "2 1 x", "2 1 4 extra")]
        invalid += ["Body next 1 trace", "Body next 7 trace", "Body next 2 extra"]
        for error in self.chat(*invalid):
            self.assertFalse(error.startswith("{"), error)
        self.assertEqual(self.snapshot(), before)
        _, start = self.chat("Body start 1 6", "Body sense")
        report, refusal, now = self.chat("Body episode trace", "Body next 6 trace", "Body sense")
        for reply in (report, refusal):
            self.assertFalse(reply.startswith("{"), reply)
        self.assertEqual(json.loads(start)["tick"], 0)
        self.assertEqual(now, start)


if __name__ == "__main__":
    unittest.main()
