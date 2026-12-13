"""Exercise ongoing cargo contracts through managed native chat sessions."""
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

from profile_checkpoint import ProfileStore
from test_body_chat import signed


CHAT = Path(sys.argv.pop(1)).resolve() if __name__ == "__main__" else None
VIEW = ("Body route trace", "Body episode trace", "Body trace", "Body sense")


@unittest.skipUnless(CHAT, "supply native chat")
class WorkChat(unittest.TestCase):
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
        # Restart chat and the managed session on every call.
        with self.store.session():
            result = subprocess.check_output(
                [CHAT], input="\n".join(lines) + "\n", cwd=self.root, encoding="utf-8", timeout=60)
        replies = result.splitlines()
        self.assertTrue(replies[-1].startswith("Goodbye."), result)
        self.assertEqual(len(replies) - 1, len(lines), result)
        return replies[:-1]

    def snapshot(self, *commands):
        replies = self.chat(*commands, *VIEW)
        route, episode, trace, sense = map(json.loads, replies[-len(VIEW):])
        if commands and commands[-1].endswith(" trace"):
            self.assertEqual(json.loads(replies[len(commands) - 1]), route)
        frames = trace["frames"]
        self.assertEqual(frames[-1]["sense"], sense)
        self.assertEqual([f["sense"]["tick"] for f in frames], list(range(sense["tick"] + 1)))
        self.assertEqual(episode["tick"], sense["tick"])
        self.assertEqual(route["tick"], sense["tick"])
        self.check_route(route, frames)
        return route, episode, frames

    def check_route(self, route, frames):
        self.assertEqual(set(route), {"count", "request", "price", "remaining", "initial", "bounds",
                                      "jobs", "cargo", "spent", "tick", "closed"})
        jobs = route["jobs"]
        self.assertTrue(1 <= len(jobs) <= route["count"])
        self.assertEqual(route["remaining"], route["count"] - len(jobs))
        low, high = route["initial"]
        cargo = spent = 0
        attempts = []
        for job in jobs:
            self.assertEqual(set(job), {"probe", "result", "choice", "lifted", "tick", "steps"})
            probe, result = job["probe"], job["result"]
            # An informative trial calls the 19-step guest again on the new bounds.
            self.assertEqual(job["steps"], 38 if probe else 19)
            if probe:
                self.assertTrue(low < probe <= high)
                self.assertIn(result, (0, 1))
                attempts.append((probe, result, None))
                spent += route["price"]
                if result:
                    low = probe
                else:
                    high = probe - 1
            else:
                self.assertEqual(result, -1)
            self.assertEqual(job["choice"], min(low, route["request"]))
            self.assertEqual(job["lifted"], 1)
            attempts.append((job["choice"], job["lifted"], job["tick"]))
            cargo += job["choice"]
        self.assertEqual(route["bounds"], [low, high])
        self.assertEqual((route["cargo"], route["spent"]), (cargo, spent))
        # Match the job ledger to the actual rested lifts, excluding earlier contracts.
        lifts = [f["sense"] for f in frames[:jobs[-1]["tick"] + 1] if f["action"] == "lift"]
        current = lifts[-len(attempts):]
        self.assertEqual(len(current), len(attempts))
        for sensor, (weight, lifted, tick) in zip(current, attempts):
            self.assertEqual((sensor["effort"], sensor["raised"]), (weight, lifted))
            i = sensor["tick"]
            self.assertEqual(frames[i - 1]["sense"]["fresh"], 1)
            if tick is None:
                self.assertEqual([f["action"] for f in frames[i - 4:i]], ["rest"] * 3 + ["grip"])
            else:
                self.assertEqual(i, tick)
        if not route["closed"]:
            self.assertEqual(jobs[-1]["tick"], route["tick"])

    def reject(self, *commands):
        original = self.state.read_bytes()
        for command, reply in zip(commands, self.chat(*commands)):
            self.assertFalse(reply.startswith("{"), (command, reply))
        self.assertEqual(self.state.read_bytes(), original)

    def test_checkpointed_route_finishes_identically_one_job_at_a_time(self):
        _, diagnosis, trace, memory = self.chat(
            "Body learn", "Body episode 2 1 3 trace", "Body trace", "Body memory")
        first = self.snapshot("Body route 4 6 2 trace")
        route, episode, frames = first
        self.assertEqual(episode, dict(json.loads(diagnosis), tick=route["tick"]))
        prior = json.loads(trace)["frames"]
        self.assertEqual(frames[:len(prior)], prior)
        self.assertEqual((route["count"], route["request"], route["price"]), (4, 6, 2))
        self.assertEqual((route["initial"], route["bounds"]), ([1, 5], [3, 5]))
        job = route["jobs"][0]
        self.assertEqual((job["probe"], job["result"], job["choice"]), (3, 1, 3))
        self.assertEqual((route["remaining"], route["spent"], route["cargo"]), (3, 2, 3))
        self.assertEqual(self.snapshot(), first)
        journal = self.state.read_bytes()
        self.assertIn("Pi checkpoint saved", self.chat("Checkpoint Pi")[0])
        previous = first
        for cmd in ("Body continue trace", "Body auto", "Body continue"):
            current = self.snapshot(cmd)
            self.assertEqual(current[0]["jobs"][:-1], previous[0]["jobs"])
            self.assertEqual(current[2][:len(previous[2])], previous[2])
            previous = current
        done = previous
        self.assertEqual((done[0]["remaining"], done[0]["closed"], done[0]["cargo"]), (0, 0, 12))
        finished = self.state.read_bytes()
        self.assertEqual(self.snapshot("Rollback Pi"), first)
        self.assertEqual(self.state.read_bytes(), journal)
        self.assertEqual(self.snapshot("Body finish trace"), done)
        self.assertEqual(self.state.read_bytes(), finished)
        self.assertEqual(self.snapshot(), done)
        self.assertEqual(self.chat("Body memory"), [memory])
        self.reject("Body continue trace", "Body finish trace", "Body next 6 trace")

    def test_explanation_prices_the_first_test_against_the_initial_bounds(self):
        _, _, skip, _, probe = self.chat(
            "Body episode 2 1 3", "Body route 1 6 2", "Why?", "Body route 4 6 2", "Why?")
        self.assertIn("6/5", skip)
        self.assertIn("skipped", skip)
        self.assertIn("24/5", probe)
        self.assertIn("3 lifted", probe)
        status, reason = self.chat("Body status", "Why?")
        self.assertIn("Energy", status)
        self.assertEqual(reason, probe)
        _, pose = self.chat("Body lower", "Body status")
        self.assertIn("lowered", pose)
        self.assertIn("closed", pose)

    def test_short_order_skips_probe_then_failed_probe_narrows_later_orders(self):
        _, delivery = self.chat("Body episode 2 1 5", "Body next 6 trace")
        short, episode, history = self.snapshot("Body route 1 6 2 trace")
        self.assertEqual(episode, dict(json.loads(delivery), tick=short["tick"]))
        self.assertEqual((short["initial"], short["bounds"]), ([1, 5], [1, 5]))
        self.assertEqual((short["jobs"][0]["probe"], short["spent"], short["cargo"]), (0, 0, 1))
        longer, _, frames = self.snapshot("Body route 4 6 2")
        self.assertEqual(frames[:len(history)], history)
        job = longer["jobs"][0]
        self.assertEqual((job["probe"], job["result"], job["choice"]), (3, 0, 1))
        self.assertEqual((longer["bounds"], longer["spent"]), ([1, 2], 2))
        complete, _, history = self.snapshot("Body finish")
        new, _, frames = self.snapshot("Body route 1 2 99 trace")
        self.assertEqual(new["initial"], complete["bounds"])
        self.assertEqual(frames[:len(history)], history)
        self.assertEqual((new["spent"], new["cargo"]), (0, 1))

    def test_priced_checks_on_five_indistinguishable_weakened_bodies(self):
        # Price 0 probes whenever useful, 99 never probes. Score all three
        # policies at two cargo units per check and count actual motion separately.
        totals = {price: [0, 0, 0, 0] for price in (2, 0, 99)}
        start = None
        for delta in range(1, 6):
            commands = []
            for price in totals:
                commands.extend((f"Body episode 2 1 {delta} trace", f"Body route 4 6 {price} trace",
                                 "Body finish trace", "Body trace"))
            replies = map(json.loads, self.chat(*commands))
            for price, total in totals.items():
                with self.subTest(delta=delta, price=price):
                    episode, first, route, trace = (next(replies) for _ in range(4))
                    frames = trace["frames"]
                    prefix = frames[:episode["tick"] + 1]
                    if start is None:
                        start = episode, prefix
                    self.assertEqual((episode, prefix), start)
                    self.assertEqual((first["initial"], first["remaining"]), ([1, 5], 3))
                    self.assertEqual(first["jobs"], route["jobs"][:1])
                    self.assertEqual((route["price"], route["remaining"]), (price, 0))
                    self.assertEqual(route["tick"], len(frames) - 1)
                    self.check_route(route, frames)
                    probes = sum(job["probe"] != 0 for job in route["jobs"])
                    total[0] += route["cargo"]
                    total[1] += probes
                    total[2] += route["cargo"] - 2 * probes
                    total[3] += len(frames) - len(prefix)
        self.assertEqual(totals, {2: [44, 5, 34, 106], 0: [55, 12, 31, 148], 99: [20, 0, 20, 75]})

    def test_work_history_crosses_64_ticks_but_stops_at_48_jobs(self):
        self.chat("Body episode 2 0 1")
        route = ("Body route 12 6 0", "Body finish trace")
        replies = self.chat(*(route * 4))
        for reply in replies[1::2]:
            result = json.loads(reply)
            self.assertEqual(result["initial"], [6, 6])
            self.assertEqual((result["cargo"], result["remaining"], result["spent"]), (72, 0, 0))
            self.assertEqual([j["probe"] for j in result["jobs"]], [0] * 12)
        done = self.snapshot()
        self.assertGreater(done[0]["tick"], 64)
        self.assertEqual(done[0], json.loads(replies[-1]))
        self.reject("Body route 1 2 0 trace")
        self.assertEqual(self.snapshot(), done)

    def test_manual_intervention_closes_the_route_and_preserves_pose(self):
        self.chat("Body episode 2 2 5")
        route, _, history = self.snapshot("Body route 4 6 2 trace")
        self.assertEqual(route["initial"], [6, 6])
        closed = self.snapshot("Body lower")
        self.assertEqual(closed[0], dict(route, closed=1, tick=route["tick"] + 1))
        self.assertEqual(closed[2][:-1], history)
        self.assertEqual(closed[2][-1]["sense"]["event"], "lowered")
        self.reject("Body continue trace", "Body finish trace", "Body route 1 6 2 trace", "Body next 6")
        self.assertEqual(self.snapshot(), closed)
        self.chat("Body episode 1 0 1", "Body lower")
        self.reject("Body route 1 6 2 trace")
        self.chat("Body start 1 6")
        self.reject("Body route trace", "Body continue trace", "Body route 1 2 0 trace")
        self.assertEqual(json.loads(self.chat("Body sense")[0])["tick"], 0)

    def test_bad_requests_and_rehearsals_leave_contract_unchanged(self):
        self.chat("Body learn", "Body episode 2 1 3")
        invalid = ["Body route " + args + " trace" for args in (
            "0 6 1", "13 6 1", "1 1 1", "1 7 1", "1 2 -1", "1 2 100",
            "01 2 0", "1 02 0", "1 2 00", "1 2 x", "1 2", "1 2 0 extra")]
        self.reject(*invalid, "Body continue trace", "Body finish trace")
        first = self.snapshot("Body route 4 6 2 trace")
        self.reject("Body route 1 2 0 trace", "Body next 6 trace", "Body continue 2", "Body finish extra")
        work, probe = map(json.loads, self.chat("Body work 19 trace", "Body diagnose 1 0 1 trace"))
        self.assertEqual(sum(work["loads"]), 19)
        self.assertEqual(probe["prediction"], 0)
        self.assertEqual(self.snapshot(), first)

    def test_correct_checksum_cannot_authorize_impossible_work_history(self):
        self.chat("Body episode 2 1 3")
        original = self.snapshot("Body route 4 6 2 trace")
        valid = self.state.read_bytes()
        payload = valid.decode().split("\n", 2)[2]
        self.assertEqual(signed(payload), valid)
        prefix, tail = payload.rsplit(" / route ", 1)
        self.assertEqual(tail, "4 6 2 1 end")
        for bad in ("4 6 2 0 end", "4 6 2 5 end", "4 6 2 1 1 2 0 1 end",
                    "4 6 2 1", "4 6 2 1 end lower auto", "4 6 2 1 end" + " rest" * 65):
            with self.subTest(tail=bad):
                forged = signed(prefix + " / route " + bad)
                self.state.write_bytes(forged)
                for reply in self.chat("Body route trace", "Body continue"):
                    self.assertIn("could not verify", reply)
                self.assertEqual(self.state.read_bytes(), forged)
        self.state.write_bytes(valid)
        self.assertEqual(self.snapshot(), original)


if __name__ == "__main__":
    unittest.main()
