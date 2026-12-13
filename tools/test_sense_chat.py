"""Exercise invented instruments through native dialogue and managed restarts."""
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

from profile_checkpoint import ProfileStore


CHAT = Path(sys.argv.pop(1)).resolve() if __name__ == "__main__" else None
INSPECT = "Body instrument trace"
RUN = "Body diagnose 2 1 4 trace"


@unittest.skipUnless(CHAT, "supply native chat")
class SenseChat(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        (self.root / "out").mkdir()
        self.profile = self.root / ".pi-profile"
        self.profile.mkdir()
        (self.profile / "active").write_text("1\n")

    def chat(self, *lines):
        result = subprocess.check_output(
            [CHAT], input="\n".join(lines) + "\n", cwd=self.root, encoding="utf-8", timeout=60)
        replies = result.splitlines()
        self.assertTrue(replies[-1].startswith("Goodbye."), result)
        self.assertEqual(len(replies) - 1, len(lines), result)
        return replies[:-1]

    def check_run(self, model, run):
        # Neither the hidden intervention nor the result of the future
        # rested tests belongs in the dialogue's measurement trace.
        self.assertEqual(set(run), {"ops", "bits", "prediction", "cost", "steps"})
        ops, bits = run["ops"], run["bits"]
        self.assertIn(len(ops), (1, 2))
        self.assertEqual(len(bits), len(ops))
        self.assertTrue(all(type(bit) is int and bit in (0, 1) for bit in bits))
        follow = model[1 + bits[0]]
        self.assertEqual(ops, [model[0]] if follow == -1 else [model[0], follow])
        index = 3 + 2 * bits[0] + (bits[1] if len(bits) == 2 else 0)
        self.assertEqual(run["prediction"], model[index])
        self.assertEqual(run["cost"], sum(2 + op % 4 for op in ops))
        self.assertGreater(run["steps"], 0)

    def test_invent_before_calibration_and_explain(self):
        missing, absent, created, why, shown, details, diagnosis, reason = self.chat(
            INSPECT, RUN, "Body invent", "Why?", "Body instrument", "Why?",
            "Body diagnose 2 1 4", "Why?")
        for reply in (missing, absent):
            self.assertIn("Body invent", reply)
        for reply in (created, shown, diagnosis):
            self.assertNotEqual(reply, missing)
            self.assertFalse(reply.startswith("{"))
        for reply in (why, details, reason):
            self.assertNotIn("Which result", reply)
            self.assertRegex(reply.lower(), r"lift|probe|test|measurement|experiment")
        self.assertFalse((self.profile / "body.state").exists())

    def test_trace_executes_the_saved_tree_and_never_retrains(self):
        cases = [(1, kind, 3) for kind in range(3)] + [(2, 1, 4), (12, 2, 5)]
        queries = [f"Body diagnose {at} {kind} {delta} trace" for at, kind, delta in cases]
        trained, *runs, inspected = map(json.loads, self.chat("Body invent trace", *queries, INSPECT))
        self.assertEqual(trained, inspected)
        model = trained["model"]
        self.assertEqual(len(model), 7)
        self.assertTrue(all(type(value) is int for value in model))
        self.assertEqual(trained["resolved"], 12)
        self.assertTrue(12 <= trained["probes"] <= 24)
        self.assertTrue(2 * trained["probes"] <= trained["cost"] <= 5 * trained["probes"])
        for run in runs:
            self.check_run(model, run)
        self.assertEqual([run["prediction"] for run in runs[:3]], [0, 1, 2])

    def test_bad_requests_cannot_create_replace_or_erase(self):
        malformed = ["Body invent trace extra", "Body invent 123"]
        for reply in self.chat(*malformed, INSPECT):
            self.assertIn("Body invent", reply)
        invalid = ["Body diagnose " + args for args in (
            "0 0 1", "13 1 5", "2 3 1", "2 0 0", "2 1 6", "2 1", "2 1 x", "2 1 4 trace extra")]
        invalid += ["Body instrument trace extra", "Body forget instrument extra"]
        start, *errors, end = self.chat("Body invent trace", *invalid, INSPECT)
        self.assertEqual(start, end)
        for reply in errors:
            self.assertFalse(reply.startswith("{"), reply)
            self.assertIn("Body ", reply)

    def test_instrument_lifetime_is_separate_from_active_body_and_practice(self):
        self.chat("Body learn", "Body adapt 7", "Body name cargo", "Body start 2 7", "Body auto")
        pose = (self.profile / "body.state").read_bytes()
        queries = ["Body trace", "Body audit", "Body memory", "Body outlook trace"]
        replies = self.chat("Body practice 1 9", *queries, "Body invent trace", RUN,
                            "Body forget instrument", *queries, INSPECT)
        before = replies[1:5]
        self.assertIn("cargo", before[2])
        self.assertEqual(json.loads(before[3])["records"], [4])
        self.check_run(json.loads(replies[5])["model"], json.loads(replies[6]))
        self.assertEqual(replies[8:12], before)
        self.assertIn("Body invent", replies[-1])
        self.assertEqual((self.profile / "body.state").read_bytes(), pose)

    def managed_store(self):
        scripts = self.root / "tools"
        scripts.mkdir()
        shutil.copy2(Path(__file__).with_name("profile_checkpoint.py"), scripts)
        return ProfileStore(self.root)

    def test_challenge_replaces_a_wrong_prediction_once_and_survives_restart(self):
        store = self.managed_store()
        probe = "Body diagnose 2 0 1 trace"
        heavier = "Body diagnose 2 2 1 trace"
        challenge = "Body challenge trace"
        with store.session():
            old, wrong, same, correction, revised, right, other = map(json.loads, self.chat(
                "Body invent trace", probe, heavier, challenge, INSPECT, probe, heavier))
            # The initial procedure cannot tell these worlds apart. Its
            # mistake must stay visible until a new experiment separates them.
            self.assertEqual(wrong, same)
            self.check_run(old["model"], wrong)
            self.check_run(revised["model"], right)
            self.check_run(revised["model"], other)
            self.assertEqual((wrong["prediction"], right["prediction"]), (2, 0))
            self.assertNotEqual(right["bits"], other["bits"])
            self.assertEqual(other["prediction"], 2)
            self.assertNotEqual(old["model"], revised["model"])
            self.assertEqual(correction["checked"], 24)
            self.assertTrue(0 < correction["added"] <= 24)
            self.assertEqual(correction["revisions"], [dict(wrong, observed=0, model=old["model"], case=1)])
            self.assertEqual(correction["resolved"], old["resolved"] + correction["added"])
            for key in ("model", "cost", "probes", "resolved"):
                self.assertEqual(correction[key], revised[key])
        with store.session():
            saved, replay, repeated, reinvented, final, after = map(json.loads, self.chat(
                INSPECT, probe, challenge, "Body invent trace", INSPECT, probe))
            self.assertEqual(saved, revised)
            self.assertEqual(replay, right)
            self.assertEqual(reinvented, revised)
            self.assertEqual(final, revised)
            self.assertEqual(after, right)
            self.assertEqual(repeated["model"], revised["model"])
            self.assertEqual(repeated["resolved"], revised["resolved"])

    def test_deep_challenge_cannot_be_downgraded_by_shallower_requests(self):
        store = self.managed_store()
        deep = "Body challenge deep trace"
        shallow = "Body challenge trace"
        probe = "Body diagnose 2 2 5 trace"
        with store.session():
            initial, corrected, wrong, advanced, run = map(json.loads, self.chat(
                "Body invent trace", shallow, probe, deep, probe))
            self.assertGreater(advanced["checked"], corrected["checked"])
            self.assertGreater(advanced["checked"], 24)
            self.assertGreater(advanced["added"], corrected["added"])
            self.assertEqual(advanced["resolved"], initial["resolved"] + advanced["added"])
            self.check_run(corrected["model"], wrong)
            self.check_run(advanced["model"], run)
            # The first correction misclassified the heaviest crate as
            # a strength loss. A deep challenge should recover this case.
            self.assertEqual((wrong["prediction"], run["prediction"]), (1, 2))
        with store.session():
            *reports, replay = map(json.loads, self.chat(
                INSPECT, "Body invent trace", shallow, INSPECT, deep, INSPECT, probe))
            for report in reports:
                self.assertEqual(report, advanced)
            self.assertEqual(replay, run)

    def test_consult_follows_only_the_observations_supplied(self):
        invalid = ["Body consult " + args for args in ("2", "yes", "1 2", "1 0 1", "1 trace")]
        start, first, stop, follow, miss, hit, extra, *errors, end = self.chat(
            "Body invent trace", "Body consult", "Body consult 0", "Body consult 1",
            "Body consult 1 0", "Body consult 1 1", "Body consult 0 1", *invalid, INSPECT)
        self.assertEqual(json.loads(start), json.loads(end))
        self.assertIn("reference", first.lower())
        self.assertIn("original", follow.lower())
        for prediction in (stop, miss, hit):
            self.assertIn("expect", prediction.lower())
        self.assertEqual(len({stop, miss, hit}), 3)
        self.assertNotIn("expect", extra.lower())
        self.assertRegex(extra.lower(), r"extra|stop|second|body consult")
        for error in errors:
            self.assertIn("Body consult", error)
        self.assertFalse((self.profile / "body.state").exists())

    def test_consult_uses_the_deep_test_without_a_simulated_case(self):
        _, _, why, deep, first, follow, temporary, weaker, heavier, extra, saved = self.chat(
            "Body invent", "Body challenge deep", "Why?", INSPECT, "Body consult", "Body consult 0",
            "Body consult 1", "Body consult 0 0", "Body consult 0 1", "Body consult 1 0", INSPECT)
        self.assertRegex(why, r"case 241.*only the reference.*both would lift.*4 counterexamples")
        self.assertEqual(json.loads(deep)["model"], [3, 25, -1, 1, 2, 0, 0])
        self.assertRegex(first, r"rest 3 steps.*original crate")
        self.assertRegex(follow, r"rest 1 step.*6-unit reference")
        self.assertIn("both objects", temporary)
        self.assertIn("neither object", weaker)
        self.assertIn("only the six-unit reference", heavier)
        self.assertIn("Body consult", extra)
        self.assertEqual(json.loads(saved), json.loads(deep))
        self.assertFalse((self.profile / "body.state").exists())

    def test_checkpoint_before_forgetting_restores_program_and_predictions(self):
        store = self.managed_store()
        with store.session():
            expected = self.chat("Body invent trace", RUN)
            self.assertIn("Pi checkpoint saved", self.chat("Checkpoint Pi")[0])
        with store.session():
            self.assertEqual(self.chat(INSPECT, RUN), expected)
            self.chat("Body forget instrument")
            for reply in self.chat(INSPECT, RUN):
                self.assertIn("Body invent", reply)
            self.assertEqual(self.chat("Rollback Pi", INSPECT, RUN)[1:], expected)
        with store.session():
            self.assertEqual(self.chat(INSPECT, RUN), expected)


if __name__ == "__main__":
    unittest.main()
