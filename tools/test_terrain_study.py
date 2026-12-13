"""Exercise terrain experiments through native chat across profile restarts."""
import json
from pathlib import Path
import sys
import unittest

from test_body_chat import signed
from test_object_chat import ManagedChat, STATIONS
from test_terrain_replay import TERRAIN, TRACE, stride


CHAT = Path(sys.argv.pop(1)).resolve() if __name__ == "__main__" and len(sys.argv) > 1 else None
STUDY = "Body study trace"


@unittest.skipUnless(CHAT, "supply native chat")
class TerrainStudy(ManagedChat):
    binary = CHAT

    def lessons(self):
        paths = [self.state.with_name(name) for name in ("demonstrations.txt", "cognition.txt")]
        return [p.read_bytes() if p.exists() else None for p in paths]

    def test_learn_both_directions_then_test_a_new_trip(self):
        _, _, start, _, first, rates = self.chat(
            "Body episode 4 0 1", "Body terrain ridge 1", "Body sense", "Body study 1", STUDY, TERRAIN)
        initial = json.loads(first)
        self.assertEqual(initial["verified"], 0)
        trial, = initial["trials"]
        self.assertEqual(trial["from"], 4)
        self.assertIn(trial["to"], (3, 5))
        surface, cost = stride("ridge", 1, 4, trial["to"])
        self.assertEqual((trial["forecasts"], trial["spent"]), ([], cost))
        self.assertEqual(json.loads(rates)["costs"], {surface: cost})
        self.assertEqual(self.lessons(), [None, None])

        # Reopening the profile must retain the first reading and select
        # a trip across the other surface before making a prediction.
        _, proof, rates, stops, body = self.chat("Body study 6", STUDY, TERRAIN, STATIONS, TRACE)
        study, model, stations, trace = map(json.loads, (proof, rates, stops, body))
        self.assertEqual(study["verified"], 1)
        trials = study["trials"]
        self.assertEqual(trials[0], trial)
        self.assertEqual(len(trials), 3)
        self.assertEqual(len(stations["visits"]), len(trials))
        self.assertEqual((stations["lessons"], stations["teachable"]), ([], 0))

        # Rebuild the information available before each trip. The final
        # forecast must be obtainable without any readings from that trip.
        known, pairs = {}, set()
        frames = trace["frames"]
        tick = json.loads(start)["tick"]
        for i, (trial, visit) in enumerate(zip(trials, stations["visits"])):
            a, b = trial["from"], trial["to"]
            self.assertEqual((visit["from"], visit["to"]), (a, b))
            self.assertEqual(frames[tick]["sense"]["x"] + 1, a)
            self.assertNotIn((a, b), pairs)
            pairs.add((a, b))
            self.assertTrue(trial["reason"])
            direction = 1 if b > a else -1
            route = [stride("ridge", 1, x, x + direction)[0] for x in range(a, b, direction)]
            if i < 2:
                self.assertTrue(set(route) - known.keys())
                self.assertEqual(trial["forecasts"], [])
            else:
                self.assertGreaterEqual(len(route), 2)
                self.assertEqual(set(route), {"uphill", "downhill"})
                self.assertEqual(trial["forecasts"], [sum(known[s] for s in route)])

            spent, crossed = 0, []
            for j in range(tick + 1, visit["tick"] + 1):
                before, after = frames[j - 1]["sense"], frames[j]["sense"]
                if before["x"] == after["x"]:
                    continue
                name = after["surface"]
                crossed.append(name)
                delta = before["energy"] - after["energy"]
                self.assertEqual(known.setdefault(name, delta), delta)
                spent += delta
            self.assertEqual(crossed, route)
            self.assertEqual(trial["spent"], spent)
            tick = visit["tick"]
        self.assertEqual(known, {"uphill": 5, "downhill": 3})
        self.assertEqual(model["costs"], known)

        # No proposed move can label itself. A second study must stop
        # without revising the already checked prediction or the body.
        again = self.inspect("Body teach sava nera", "Body study 6", STUDY, STATIONS,
                             "walk from 5 to 11?", "walk from 11 to 5?")
        self.assertEqual(again[2:], [proof, stops, "20", "28"])
        self.assertEqual(self.lessons(), [None, None])

    def test_a_known_surface_still_needs_an_unused_ordered_trip(self):
        # The two nearest two-step options at 3 are 1 and 5. Only 3 to 1
        # was taken in that direction. Its reverse and 5 to 3 are evidence
        # for the rate, but neither counts as a check of 3 to 5.
        proof, stops = self.chat("Body episode 5 0 1", "Body terrain plain 2",
                                 "Body visit 3", "Body visit 1", "Body visit 3",
                                 "Body study 1", STUDY, STATIONS)[-2:]
        study = json.loads(proof)
        self.assertEqual(study["verified"], 1)
        trial, = study["trials"]
        self.assertEqual((trial["from"], trial["to"]), (3, 5))
        self.assertEqual((trial["forecasts"], trial["spent"]), ([8], 8))
        self.assertEqual([v["to"] for v in json.loads(stops)["visits"]], [3, 1, 3, 5])
        self.assertEqual(self.lessons(), [None, None])

    def test_replay_rejects_forecasts_that_invent_or_erase_prior_knowledge(self):
        proof = self.chat("Body episode 1 0 1", "Body terrain plain 1", "Body study 6", STUDY)[-1]
        original = self.state.read_bytes()
        payload = original.decode().split("\n", 2)[2]
        self.assertEqual(signed(payload), original)
        # Even the correct cost of 3 was unknowable before the first step.
        # The second trip had a known cost of 6 before it started.
        for old, new in (("survey 2 1 0", "survey 2 1 3"),
                         ("survey 2 2 6", "survey 2 2 0"),
                         ("survey 2 2 6", "survey 2 2 7"),
                         # Neither an arbitrary first walk nor another
                         # survey after verification was chosen by Pi.
                         ("survey 2 1 0", "survey 2 2 0"),
                         ("survey 2 2 6", "survey 2 2 6 survey 2 2 6")):
            with self.subTest(change=new):
                self.assertIn(old, payload)
                self.state.write_bytes(signed(payload.replace(old, new, 1)))
                for reply in self.inspect(STUDY, "Body study 1"):
                    self.assertIn("could not verify", reply)
        self.state.write_bytes(original)
        self.assertEqual(self.inspect(STUDY), [proof])
        self.assertEqual(self.lessons(), [None, None])

    def test_last_visit_can_learn_a_rate_but_cannot_verify_itself(self):
        # A verified flat rule must neither authorize terrain transfer nor
        # be overwritten by a study that runs out of visits.
        self.chat("Body episode 4 0 1", "Body study 6")
        flat = self.lessons()
        self.assertNotIn(None, flat)
        moves = ("Body visit 2", "Body visit 1") * 5 + ("Body visit 2",)
        _, proof, rates, stops = self.chat("Body episode 1 0 1", "Body terrain rough 3",
                                           *moves, "Body study 6", STUDY, TERRAIN, STATIONS)[-4:]
        study = json.loads(proof)
        self.assertEqual(study["verified"], 0)
        trial, = study["trials"]
        self.assertEqual((trial["from"], trial["to"], trial["spent"]), (2, 5, 17))
        self.assertEqual(trial["forecasts"], [])
        self.assertEqual(json.loads(rates)["costs"], {"level": 5, "rough": 7})
        self.assertEqual(len(json.loads(stops)["visits"]), 12)
        self.assertEqual(self.inspect("Body study 1", STUDY, STATIONS)[1:], [proof, stops])
        self.assertEqual(self.lessons(), flat)


if __name__ == "__main__":
    unittest.main()
