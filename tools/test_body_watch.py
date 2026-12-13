"""Check watch rehearsals through native chat and isolated saved profiles."""
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

from profile_checkpoint import ProfileStore


CHAT = Path(sys.argv.pop(1)).resolve() if __name__ == "__main__" else None
JOBS = (19,) * 8


def request(change, setting, history=JOBS, jobs=JOBS):
    return " ".join(map(str, ["Body watch", change, setting, *history, "|", *jobs]))


def shift(change, setting, history=JOBS, jobs=JOBS):
    return request(change, setting, history, jobs).replace("Body watch", "Body shift")


@unittest.skipUnless(CHAT, "supply native chat")
class BodyWatch(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        (self.root / "out").mkdir()
        self.profile = self.root / ".pi-profile"
        self.profile.mkdir()
        (self.profile / "active").write_bytes(b"1\n")

    def chat(self, *lines):
        data = ("\n".join(lines) + "\n").encode()
        stdout = subprocess.check_output([CHAT], input=data, cwd=self.root, timeout=60)
        replies = stdout.decode().splitlines()
        self.assertTrue(replies[-1].startswith("Goodbye."))
        return replies[:-1]

    def snapshot(self):
        return {p.name: p.read_bytes() for p in self.profile.iterdir() if p.is_file()}

    def check_run(self, run, old, change, setting, totals=JOBS):
        self.assertEqual(run["old"], old)
        self.assertEqual(len(run["jobs"]), 8)
        self.assertLessEqual(sum(c["reason"] == "scheduled" for c in run["checks"]), 1)
        estimate = old
        pending = list(run["checks"])
        for i, (job, total) in enumerate(zip(run["jobs"], totals), 1):
            actual = old if i < change else setting
            planned = estimate
            overloads = 0
            while pending and pending[0]["job"] == i:
                check = pending.pop(0)
                self.assertEqual((check["old"], check["updated"]), (estimate, actual))
                self.assertTrue(check["trials"])
                for trial in check["trials"]:
                    self.assertEqual(trial["fresh"], 1)
                    self.assertEqual(trial["outcome"], "lifted" if trial["load"] <= actual else "overload")
                if check["reason"] == "scheduled":
                    planned = actual
                else:
                    self.assertEqual(check["reason"], "overload")
                    self.assertLess(actual, planned)
                    overloads += 1
                estimate = actual
            self.assertEqual((job["planned"], job["estimate"]), (planned, estimate))
            self.assertEqual(job["overloads"], overloads)
            self.assertEqual((job["total"], job["delivered"], sum(job["loads"])), (total,) * 3)
            self.assertEqual(job["lifts"], len(job["loads"]))
            self.assertTrue(all(1 <= load <= min(actual, planned) for load in job["loads"]))
            self.assertGreater(job["steps"], 0)
            self.assertGreater(job["actions"], job["rests"])
        self.assertFalse(pending)
        self.assertEqual(run["updated"], estimate)
        work = sum(j["lifts"] + j["overloads"] for j in run["jobs"])
        audits = sum(len(c["trials"]) for c in run["checks"])
        self.assertEqual((run["work_attempts"], run["check_attempts"], run["attempts"]),
                         (work, audits, work + audits))

    def test_timing_cannot_peek_at_the_hidden_change(self):
        self.chat("Body learn", "Body adapt 1")
        early, stable, late = map(json.loads, self.chat(
            request(1, 12), request(1, 1), request(5, 12)))
        for run, change, setting in ((early, 1, 12), (stable, 1, 1), (late, 5, 12)):
            self.check_run(run, 1, change, setting)
            self.assertEqual([(c["job"], c["reason"]) for c in run["checks"]], [(4, "scheduled")])
            self.assertEqual(run["jobs"][:3], stable["jobs"][:3])
        self.assertEqual(early["updated"], 12)
        self.assertEqual(early["jobs"][3]["lifts"], 2)
        # All the old loads are still feasible after the one check. Pi has
        # no evidence of a late gain and must keep the original estimate.
        self.assertEqual(late["updated"], 1)
        self.assertEqual(late["jobs"], stable["jobs"])
        self.assertEqual(late["checks"], stable["checks"])

    def test_overload_retries_only_undelivered_work(self):
        self.chat("Body learn", "Body adapt 12")
        result = json.loads(self.chat(request(3, 8))[0])
        self.check_run(result, 12, 3, 8)
        self.assertEqual([(c["job"], c["reason"]) for c in result["checks"]], [(3, "overload")])
        # The first seven succeed, twelve fails, and only twelve remain.
        job = result["jobs"][2]
        self.assertEqual(job["loads"], [7, 4, 8])
        self.assertEqual((job["lifts"], job["rests"], job["overloads"]), (3, 1, 1))
        self.assertEqual((job["actions"], job["steps"]), (15, 110))

    def test_unobserved_loss_is_detected_only_on_the_first_failed_job(self):
        self.chat("Body learn", "Body adapt 12")
        jobs = (19, 3, 8, 1, 8, 9, 4, 8)
        hidden, stable = map(json.loads, self.chat(
            request(2, 8, JOBS, jobs), request(2, 12, JOBS, jobs)))
        self.check_run(hidden, 12, 2, 8, jobs)
        self.check_run(stable, 12, 2, 12, jobs)
        self.assertEqual(stable["checks"], [])
        self.assertEqual(hidden["jobs"][:5], stable["jobs"][:5])
        self.assertEqual([(c["job"], c["reason"]) for c in hidden["checks"]], [(6, "overload")])
        self.assertIn("maximum known strength", self.chat("Body watch 4 9", "Why?")[1])

    def test_emergency_supersedes_a_future_check_and_survives_a_past_check(self):
        self.chat("Body learn")
        heavy = (48,) * 8
        early, late = map(json.loads, self.chat(request(2, 3, heavy, heavy), request(8, 3, heavy, heavy)))
        self.check_run(early, 6, 2, 3, heavy)
        self.check_run(late, 6, 8, 3, heavy)
        self.assertEqual([(c["job"], c["reason"]) for c in early["checks"]], [(2, "overload")])
        self.assertEqual([(c["job"], c["reason"]) for c in late["checks"]],
                         [(4, "scheduled"), (8, "overload")])

    def test_skip_check_when_recalibration_costs_more_than_expected_savings(self):
        self.chat("Body learn")
        stable, late, gain = map(json.loads, self.chat(request(1, 6), request(8, 3), request(1, 12)))
        self.check_run(stable, 6, 1, 6)
        self.check_run(late, 6, 8, 3)
        self.check_run(gain, 6, 1, 12)
        self.assertEqual(stable["checks"], [])
        self.assertEqual([(c["job"], c["reason"]) for c in late["checks"]], [(8, "overload")])
        self.assertEqual(stable, gain)

    def test_read_only_rehearsals_leave_pose_labels_and_audit_untouched(self):
        self.chat("Body learn", "Body adapt 7", "Body name resultado",
                  "Body start 12 7", "Body auto", "Body lower", "Body lift")
        queries = ["Body sense", "Body memory", "Body audit"]
        initial = self.chat(*queries)
        self.assertEqual(json.loads(initial[0])["event"], "exhausted")
        self.assertIn("resultado", initial[1])
        before = self.snapshot()
        text, why, trace = self.chat("Body watch 4 9", "Why?", "Body watch 4 9 trace")
        self.assertIn("saved body unchanged", text)
        self.assertIn("past job sizes", why)
        default = json.loads(trace)
        self.check_run(default, 7, 4, 9, (12, 14, 6, 48, 19, 6, 23, 35))
        self.assertIn(f'Final estimate {default["updated"]} units', text)
        jobs = (1, 2, 7, 2, 14, 3, 18, 44)
        custom = request(4, 9, (6, 5, 7, 4, 1, 4, 7, 2), jobs)
        self.check_run(json.loads(self.chat(custom)[0]), 7, 4, 9, jobs)
        self.assertEqual(before, self.snapshot())
        self.assertEqual(self.chat(*queries), initial)

    def test_cargo_shares_a_shipment_with_confirmation_and_search(self):
        self.chat("Body learn", "Body name heavy", "Body start 12 6", "Body auto")
        before = self.snapshot()
        summary, why, raw = self.chat("Body shift 4 9", "Why?", "Body shift 4 9 trace")
        self.assertIn("moved 23 units", summary)
        self.assertIn("second station", why)
        self.assertEqual(before, self.snapshot())
        run = json.loads(raw)
        check, = run["checks"]
        self.assertEqual((check["job"], check["reason"], check["updated"]), (4, "cargo", 9))
        trials = check["trials"]
        self.assertEqual([t["delivered"] for t in trials], [7, 7, 9, 0, 0])
        self.assertEqual([t["phase"] for t in trials[:2]], ["check", "confirm"])
        self.assertEqual([t["at"] for t in trials[:2]], [1, 2])
        self.assertEqual([t["expected"] for t in trials[:2]], [0, None])
        # Releasing, retracting and walking to station two does not reset
        # the body. Fatigue from the first lift requires a rest.
        self.assertEqual((trials[0]["fatigue"], trials[1]["rests"]), (26, 1))
        self.assertEqual([t["actions"] for t in trials], [3, 8, 5, 5, 3])
        self.assertEqual(run["jobs"][3]["loads"], [7, 7, 9, 7, 9, 9])
        self.assertEqual((run["work_attempts"], run["check_attempts"], run["attempts"]),
                         (23, 2, 25))

    def test_exact_delivery_can_finish_before_confirmation(self):
        self.chat("Body learn", "Body adapt 11")
        jobs = (12,) * 8
        run = json.loads(self.chat(shift(1, 12, jobs, jobs))[0])
        first, second = run["checks"][0]["trials"]
        self.assertEqual((first["cargo"], second["cargo"]), (1, 0))
        self.assertEqual((first["delivered"], second["delivered"]), (12, 0))
        self.assertEqual((second["outcome"], second["phase"]), ("lifted", "confirm"))
        self.assertEqual(run["jobs"][3]["loads"], [12])
        self.assertEqual(run["jobs"][3]["actions"], 0)
        self.assertEqual((run["updated"], run["check_attempts"]), (12, 1))

    def test_failed_probe_is_not_proof_of_a_loss_or_of_no_change(self):
        self.chat("Body learn")
        stable, hidden, loss = map(json.loads, self.chat(
            "Body shift 1 6 trace", "Body shift 5 12 trace", "Body shift 4 3 trace"))
        self.assertEqual(stable, hidden)
        self.assertEqual(stable["checks"], loss["checks"][:1])
        self.assertEqual(stable["updated"], 6)
        self.assertEqual(stable["check_attempts"], 1)
        first, recovery = loss["checks"]
        self.assertEqual((first["updated"], recovery["updated"]), (6, 3))
        self.assertEqual((recovery["trigger"], recovery["trials"][0]["load"]), (6, 6))
        self.assertEqual(recovery["trials"][0]["phase"], "confirm")
        self.assertEqual(loss["jobs"][3]["overloads"], 1)
        self.assertEqual(sum(loss["jobs"][3]["loads"]), 48)

    def test_recovery_uses_the_actual_failed_load_and_only_remaining_goods(self):
        self.chat("Body learn", "Body adapt 12")
        partial, smaller, tight = map(json.loads, self.chat(shift(3, 8), "Body shift 3 4 trace", shift(3, 7)))
        self.assertEqual(partial["jobs"][2]["loads"], [7, 8, 4])
        check, = partial["checks"]
        self.assertEqual((check["trigger"], check["proved"], check["delivered"]), (12, 7, 8))
        self.assertEqual([t["delivered"] for t in check["trials"]], [0, 0, 8])
        self.assertTrue(all(t["load"] > 7 for t in tight["checks"][0]["trials"]))
        self.assertEqual(tight["updated"], 7)
        check, = smaller["checks"]
        self.assertEqual((check["trigger"], check["updated"]), (6, 4))
        self.assertEqual(check["trials"][0]["load"], 6)
        self.assertTrue(all(t["load"] < 6 for t in check["trials"][1:]))
        self.assertEqual(smaller["jobs"][2]["loads"], [2, 4])

    def test_small_jobs_abstain_and_invalid_shifts_do_not_change_saved_body(self):
        self.assertIn("Body learn", self.chat("Body shift 4 9")[0])
        self.chat("Body learn")
        before = self.snapshot()
        tiny = (1, 2, 3, 4, 5, 6, 3, 2)
        easy, unchanged = map(json.loads, self.chat(shift(1, 12, tiny, tiny),
                                                    shift(1, 6, tiny, tiny)))
        self.assertEqual(easy, unchanged)
        self.assertEqual(easy["checks"], [])
        for reply in self.chat(shift(0, 8), shift(2, 13), shift(1, 5, ()),
                               shift(1, 9, (48,) * 97), shift(1, 3, tiny, tiny[:-1])):
            self.assertIn("Body shift", reply)
        self.assertEqual(before, self.snapshot())

    def test_practice_uses_observations_and_never_labels_an_unchecked_shift(self):
        self.chat("Body learn")
        tiny = shift(1, 12, (6,), (3,) * 8).replace("shift", "practice")
        light, initial, late, steady, early, loss, final = map(json.loads, self.chat(
            tiny, "Body outlook trace", "Body practice 8 12 trace", "Body practice 1 6 trace",
            "Body practice 1 12 trace", "Body practice 1 3 trace", "Body outlook trace"))
        self.assertIsNone(light["reading"])
        self.assertEqual(initial, {"limit": 6, "records": [], "per_mille": None})
        self.assertEqual(late, steady)
        self.assertEqual(early["reading"], 4)
        self.assertEqual([c["reason"] for c in loss["checks"]], ["overload"])
        self.assertEqual((loss["checks"][0]["job"], loss["assigned"]), (1, 4))
        self.assertEqual(final["records"], [-4, -4, 4, -4])

    def test_practiced_policy_is_opt_in_and_cannot_train_on_a_test_shift(self):
        self.chat("Body learn")
        before = self.snapshot()
        probe = shift(1, 9)
        save = probe.replace("shift", "economy")
        self.assertIn("Body practice", self.chat(save)[0])
        lines = [probe] + ["Body practice 8 9"] * 4 + [
            "Body outlook trace", save, "Body outlook trace", probe, "Body economy 1 9", "Why?"]
        replies = self.chat(*lines)
        self.assertEqual(replies[0], replies[-3])
        self.assertEqual(replies[-6], replies[-4])
        self.assertEqual(json.loads(replies[0])["updated"], 9)
        trained = json.loads(replies[-5])
        self.assertEqual((trained["gain_per_mille"], trained["checks"]), (296, []))
        self.assertIn("29.6%", replies[-1])
        self.assertEqual(self.snapshot(), before)

    def test_offered_practice_example_can_collect_evidence_for_every_limit(self):
        self.chat("Body learn")
        for old in range(1, 12):
            self.chat(f"Body adapt {old}")
            hint = self.chat("Body economy 1 9")[0].split("'")[1]
            reply, outlook = self.chat(hint, "Body outlook trace")
            self.assertIsNotNone(json.loads(reply)["reading"], (old, hint))
            self.assertEqual(len(json.loads(outlook)["records"]), 1)
        self.chat("Body adapt 12")
        self.assertIn("no gain to estimate", self.chat("Body outlook")[0])

    def test_practice_memory_is_bounded_and_partitioned_by_rested_limit(self):
        lines = ["Body learn", "Body practice 1 9"] + ["Body practice 8 9"] * 96
        lines += ["Body outlook trace", "Body adapt 5", "Body outlook trace",
                  "Body practice 1 8", "Body practice reset", "Body outlook trace",
                  "Body adapt 6", "Body outlook trace", "Body practice 9 2", "Body outlook trace"]
        replies = self.chat(*lines)
        self.assertEqual(json.loads(replies[-10])["records"], [-4] * 96)
        self.assertEqual(json.loads(replies[-8])["records"], [])
        self.assertEqual(json.loads(replies[-5])["records"], [])
        self.assertEqual(replies[-10], replies[-3])
        self.assertEqual(replies[-3], replies[-1])

    def test_practice_and_decision_survive_managed_restart_and_rollback(self):
        tools = Path(__file__).resolve().parent
        try:
            (self.root / "tools").symlink_to(tools, target_is_directory=True)
        except OSError:
            shutil.copytree(tools, self.root / "tools")
        queries = ["Body outlook trace", "Body economy 4 9 trace"]
        with ProfileStore(self.root).session():
            self.chat("Body learn", "Body practice 1 8")
            expected = self.chat(*queries)
            self.assertEqual(json.loads(expected[0])["records"], [4])
            self.assertIn("Pi checkpoint saved", "\n".join(self.chat("Checkpoint Pi")))
            pose = (self.profile / "body.state").read_bytes()
            self.chat("Body practice 7 8", "Body practice 1 3")
            self.assertNotEqual(self.chat(*queries), expected)
            self.assertEqual(self.chat("Rollback Pi", *queries)[-2:], expected)
            self.assertEqual((self.profile / "body.state").read_bytes(), pose)
        with ProfileStore(self.root).session():
            self.assertEqual(self.chat(*queries), expected)

    def test_return_preserves_the_estimate_and_changes_the_timing(self):
        self.chat("Body learn")
        before = self.snapshot()
        message, why, single, double = self.chat(
            "Body return 8 9", "Why?", "Body shift 8 9 trace", "Body return 8 9 trace")
        self.assertIn("second with a limit estimate of 9", message)
        self.assertIn("eight more jobs", why)
        single, double = json.loads(single), json.loads(double)
        self.assertEqual((single["updated"], double["updated"]), (6, 9))
        self.assertEqual(len(double["jobs"]), 16)
        self.assertEqual([(c["reason"], c["job"]) for c in double["checks"]], [("cargo", 8)])
        self.assertTrue(all(row["planned"] == 9 for row in double["jobs"][8:]))
        self.assertEqual(self.snapshot(), before)

    def test_return_cannot_see_later_orders_or_spend_a_second_check(self):
        self.chat("Body learn")
        job = "Body return 8 11 48 | " + "48 " * 8 + "| "
        tiny, big = map(json.loads, self.chat(job + "1 " * 8, job + "48 " * 8))
        self.assertEqual(tiny["jobs"][:8], big["jobs"][:8])
        self.assertEqual(tiny["checks"], big["checks"])
        self.assertEqual(len(big["checks"]), 1)
        self.assertEqual(big["jobs"][8]["lifts"], 5)
        # Even a heavy return can't grant a check skipped on the first shift.
        none = "Body return 1 12 1 | " + "1 " * 8 + "| " + "48 " * 8
        unseen = json.loads(self.chat(none)[0])
        self.assertEqual((unseen["checks"], unseen["updated"]), ([], 6))

    def test_first_overload_after_return_reuses_only_that_jobs_evidence(self):
        self.chat("Body learn", "Body adapt 12")
        prompt = "Body return 8 4 9 | 12 12 12 12 12 12 12 3 | 1 3 6 9 2 7 8 10"
        run = json.loads(self.chat(prompt)[0])
        check, = run["checks"]
        self.assertEqual((check["job"], check["reason"], check["trigger"]), (11, "overload", 6))
        self.assertEqual((check["proved"], check["updated"]), (0, 4))
        self.assertTrue(all(j["estimate"] == 12 for j in run["jobs"][:10]))
        self.assertTrue(all(j["estimate"] == 4 for j in run["jobs"][10:]))
        self.assertTrue(all(sum(j["loads"]) == j["total"] for j in run["jobs"]))

    def test_return_reuses_practice_but_never_updates_it(self):
        lines = ["Body learn", "Body practice 8 9", "Body outlook trace"]
        first = shift(2, 10)
        pair = first + " | " + "21 " * 8
        result = self.chat(*lines, first, pair, pair.replace("shift", "return"),
                           pair.replace("shift", "economy"), "Body outlook trace")
        outlook, one, two, planned, economy, end = map(json.loads, result[2:])
        self.assertEqual(outlook, end)
        self.assertEqual(one["jobs"], two["jobs"][:8])
        self.assertEqual(planned["gain_per_mille"], outlook["per_mille"])
        self.assertEqual(economy["gain_per_mille"], outlook["per_mille"])
        self.assertNotIn("gain_per_mille", two)

    def test_return_requires_two_complete_groups_and_bounded_history(self):
        self.chat("Body learn")
        request = "Body return 1 9 "
        groups = "| " + "12 " * 8 + "| " + "13 " * 8
        invalid = [request + groups, request + "5 " * 49 + groups,
                   request + "5 " + groups + "2", request + "5 " + groups[:-3],
                   request + "5 " + groups.replace("13 ", "0 ", 1),
                   request + "5 " + groups.replace("|", "", 1)]
        for reply in self.chat(*invalid):
            self.assertIn("Body return", reply)
        valid = json.loads(self.chat(request + "5 " * 48 + groups)[0])
        self.assertEqual(len(valid["jobs"]), 16)

    def test_incomplete_prior_invalid_input_and_history_limits(self):
        self.assertIn("Body learn", self.chat("Body watch 4 9")[0])
        self.chat("Body explore")
        before = self.snapshot()
        self.assertIn("Body learn", self.chat(request(4, 9))[0])
        self.assertEqual(before, self.snapshot())
        self.chat("Body learn")
        before = self.snapshot()
        invalid = [request(0, 4), request(9, 4), request(1, 0), request(1, 13),
                   request(1, 1, ()), request(1, 1, (19,) * 97), request(2, 3, (49,)),
                   request(2, 3, ("4x",)), request(2, 3, JOBS, JOBS[:-1]),
                   request(2, 3, JOBS, JOBS + (3,)), request(1, 4, JOBS, JOBS[:-1] + (0,))]
        replies = self.chat(*invalid)
        self.assertEqual(len(replies), len(invalid))
        self.assertTrue(all("Body watch" in r for r in replies))
        for size in (1, 96):
            trace = json.loads(self.chat(request(4, 6, (48,) * size))[0])
            self.check_run(trace, 6, 4, 6)
        self.assertEqual(before, self.snapshot())


if __name__ == "__main__":
    unittest.main()
