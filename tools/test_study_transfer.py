"""Check self-directed walk measurements and transfer in managed native chat."""
import json
from pathlib import Path
import sys
import unittest

from test_object_chat import ManagedChat, STATIONS


CHAT = Path(sys.argv.pop(1)).resolve() if __name__ == "__main__" and len(sys.argv) > 1 else None
STUDY = "Body study trace"


@unittest.skipUnless(CHAT, "supply native chat")
class StudyTransfer(ManagedChat):
    binary = CHAT

    def readings(self):
        path = self.state.with_name("demonstrations.txt")
        return [line for line in path.read_text(encoding="utf-8").splitlines() if line]

    def measured(self, frames, start, visit):
        # Scan forward by changed position, independently of the study's
        # event labels. Rest, gripping and lifting also change energy.
        at, end = visit["from"], visit["to"]
        direction = 1 if end > at else -1
        cost = 0
        self.assertEqual(frames[start]["sense"]["x"] + 1, at)
        for i in range(start + 1, visit["tick"] + 1):
            before, after = frames[i - 1]["sense"], frames[i]["sense"]
            if before["x"] != after["x"]:
                self.assertEqual(after["x"] - before["x"], direction)
                cost += before["energy"] - after["energy"]
        final = frames[visit["tick"]]["sense"]
        self.assertEqual((final["x"] + 1, final["contact"], final["target"]), (end, 1, end))
        self.assertEqual(cost, 2 * abs(end - at))
        return cost

    def test_six_walks_from_every_origin_predict_an_unseen_trip(self):
        # Restore the empty checkpoint so no earlier origin can supply a
        # program, observations or labels to the next experiment.
        self.assertIn("Pi checkpoint saved", self.chat("Checkpoint Pi")[0])
        for origin in range(1, 13):
            with self.subTest(origin=origin):
                _, _, start, reply, proof, stops, body, forecast = self.chat(
                    "Rollback Pi", f"Body episode {origin} 0 1", "Body sense",
                    "Body study 6", STUDY, STATIONS, "Body trace", "walk from 12 to 1?")
                self.assertTrue(reply.startswith("I studied walking energy"), reply)
                study, stations, trace = map(json.loads, (proof, stops, body))
                self.assertEqual(study["verified"], 1)
                self.assertEqual((study["observations"], len(study["trials"])), (6, 6))
                self.assertEqual(len(stations["visits"]), 6)
                self.assertEqual((stations["lessons"], stations["teachable"]), ([], 0))
                expected = []
                pairs = set()
                at, tick = origin, json.loads(start)["tick"]
                for trial, visit in zip(study["trials"], stations["visits"]):
                    end = visit["to"]
                    self.assertEqual((visit["from"], trial["from"], trial["to"]), (at, at, end))
                    self.assertEqual(visit["steps"], 10)
                    self.assertTrue(trial["reason"])
                    spent = self.measured(trace["frames"], tick, visit)
                    self.assertEqual(trial["spent"], spent)
                    lo, hi = sorted((at, end))
                    self.assertNotIn((lo, hi), pairs)
                    pairs.add((lo, hi))
                    expected.append(f"answer|walk from {lo} to {hi}|body-energy|{spent}|end")
                    at, tick = end, visit["tick"]
                self.assertEqual(self.readings(), expected)
                last = study["trials"][-1]
                self.assertTrue(all(t["forecasts"] == [] for t in study["trials"][:-1]))
                self.assertNotIn(last["spent"], [t["spent"] for t in study["trials"][:-1]])
                self.assertEqual(last["forecasts"], [last["spent"]])
                self.assertNotIn((1, 12), pairs)
                self.assertEqual(forecast, "22")

    def test_contradiction_withdraws_constant_until_another_trial_succeeds(self):
        adjacent = [f"Body visit {n}" for n in range(2, 7)]
        result = self.chat("Body episode 1 0 1", *adjacent, "Body record energy", "walk from 6 to 11?")
        self.assertEqual(result[-1], "2")
        before = self.readings()
        self.assertEqual(len(before), 5)

        # The first experiment refutes the constant. Even a generous budget
        # cannot authorize movement on that rule after reopening the profile.
        self.chat("Body study 1")
        first, denied = self.inspect(STUDY, "Body visit 12 within 99")
        failed = json.loads(first)
        self.assertEqual(failed["verified"], 0)
        self.assertEqual(failed["observations"], 6)
        trial, = failed["trials"]
        self.assertEqual((trial["from"], trial["forecasts"]), (6, [2]))
        self.assertGreater(trial["spent"], 2)
        self.assertIn("verified", denied)

        self.chat("Body study 1")
        second, rejected = self.inspect(STUDY, "Body teach sava nera")
        revised = json.loads(second)
        self.assertEqual(revised["verified"], 1)
        self.assertEqual(revised["observations"], 7)
        check, = revised["trials"]
        self.assertEqual(check["from"], trial["to"])
        self.assertEqual((check["forecasts"], check["spent"]), ([6], 6))
        self.assertIn("Body visit", rejected)
        saved = self.readings()
        self.assertEqual((saved[:5], len(saved)), (before, 7))

        # Test the revised program directly through the budget gate before
        # asking a numerical question that could trigger a new discovery.
        at = check["to"]
        target = 12 if at <= 6 else 1
        lo, hi = sorted((at, target))
        self.assertFalse(any(f"|walk from {lo} to {hi}|" in line for line in saved))
        cost = 2 * (hi - lo)
        self.assertIn("No changes made.", self.inspect(f"Body visit {target} within {cost - 1}")[0])
        reply, stations, trace = self.chat(f"Body visit {target} within {cost}", STATIONS, "Body trace")
        self.assertIn(f"Spent {cost} of {cost}", reply)
        visits = json.loads(stations)["visits"]
        self.assertEqual((len(visits), visits[-1]["from"], visits[-1]["to"]), (8, at, target))
        frames = json.loads(trace)["frames"]
        for i, experiment in enumerate((trial, check), start=5):
            visit = visits[i]
            lo, hi = sorted((visit["from"], visit["to"]))
            spent = self.measured(frames, visits[i - 1]["tick"], visit)
            self.assertEqual(experiment["spent"], spent)
            self.assertEqual(saved[i], f"answer|walk from {lo} to {hi}|body-energy|{spent}|end")
        self.assertEqual(self.measured(frames, visits[-2]["tick"], visits[-1]), cost)
        self.assertEqual(self.readings(), saved)


if __name__ == "__main__":
    unittest.main()
