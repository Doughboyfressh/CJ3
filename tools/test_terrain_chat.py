"""Measure terrain trips from the simulated body's public frames across restarts."""
from collections import Counter
import json
from pathlib import Path
import sys
import unittest

from test_object_chat import ManagedChat, OBJECTS, STATIONS
from test_terrain_replay import stride


CHAT = Path(sys.argv.pop(1)).resolve() if __name__ == "__main__" and len(sys.argv) > 1 else None
TERRAIN = "Body terrain trace"
QUESTION = "How much energy would it take to walk from station 5 to station 11?"


@unittest.skipUnless(CHAT, "supply native chat")
class TerrainChat(ManagedChat):
    binary = CHAT

    def lessons(self):
        files = [self.state.with_name(name) for name in ("demonstrations.txt", "cognition.txt")]
        return [path.read_bytes() if path.exists() else None for path in files]

    def start(self, terrain, pack, at=1):
        # Save the original frames. Terrain starts after the lift episode's
        # initial observations, which must keep their original sensor values.
        _, body = self.chat(f"Body episode {at} 0 1", "Body trace")
        self.prefix = json.loads(body)["frames"]
        self.terrain, self.pack = terrain, pack
        self.chat(f"Body terrain {terrain} {pack}")
        self.check_trips([])

    def check_trips(self, trips):
        model, stations, trace = map(json.loads, self.inspect(TERRAIN, STATIONS, "Body trace"))
        frames = trace["frames"]
        self.assertEqual(frames[:len(self.prefix)], self.prefix)
        self.assertEqual((model["terrain"], model["pack"]), (self.terrain, self.pack))
        self.assertEqual(model["conflicts"], [])
        self.assertEqual(len(stations["visits"]), len(trips))
        tick = len(self.prefix) - 1
        counts, costs = Counter(), {}
        for visit, (target, total) in zip(stations["visits"], trips):
            start = frames[tick]["sense"]["x"] + 1
            self.assertEqual((visit["from"], visit["to"]), (start, target))
            direction = 1 if target > start else -1
            spent = 0
            # Walk forward by position changes. Stops to rest, release or
            # lift can change the energy reading without moving a foot.
            for i in range(tick + 1, visit["tick"] + 1):
                a, b = frames[i-1]["sense"], frames[i]["sense"]
                self.assertEqual((b["tick"], b["terrain"], b["pack"]), (i, self.terrain, self.pack))
                if a["x"] == b["x"]:
                    self.assertNotIn("surface", b)
                    continue
                self.assertEqual(b["x"] - a["x"], direction)
                surface, expected = stride(self.terrain, self.pack, a["x"] + 1, b["x"] + 1)
                delta = a["energy"] - b["energy"]
                self.assertEqual((b["event"], b["surface"]), ("walked", surface))
                self.assertEqual(delta, expected)
                counts[surface] += 1
                costs[surface] = delta
                spent += delta
            self.assertEqual(spent, total)
            tick = visit["tick"]
            final = frames[tick]["sense"]
            self.assertEqual((final["x"] + 1, final["contact"], final["raised"]), (target, 1, 1))
        self.assertEqual(tick, len(frames) - 1)
        self.assertEqual(model["costs"], costs)
        self.assertEqual(model["counts"], dict(counts))
        return frames

    def test_ridge_transfer_hidden_crates_and_replay(self):
        self.start("ridge", 1)
        self.chat("Body call luna", "Body visit 6")
        self.check_trips([(6, 25)])
        # Only uphill steps have been observed. Even a generous budget
        # cannot supply the missing downhill rate.
        self.assertIn("measured downhill", self.inspect("Body visit 11 within 99")[0])
        self.chat("Body visit 5", "Body call sol")
        learned = [(6, 25), (5, 3)]
        self.check_trips(learned)
        self.assertIn("No changes made", self.inspect("Body visit 11 within 19")[0])
        self.assertIn("Spent 20 of 20", self.chat("Body visit 11 within 20")[0])
        spoken, reason, forward, reverse = self.inspect(
            QUESTION, "Why?", "walk from 5 to 11?", "walk from 11 to 5?")
        self.assertIn("20 walking energy units", spoken)
        self.assertEqual((reason.count("uphill 5"), reason.count("downhill 3")), (1, 5))
        self.assertEqual((forward, reverse), ("20", "28"))
        trips = learned + [(11, 20)]
        before = self.check_trips(trips)
        objects, saved = self.inspect(OBJECTS, "Checkpoint Pi")
        self.assertIn("checkpoint saved", saved)
        anchor = self.state.read_bytes()

        # A hidden exchange must leave the last contact unchanged.
        self.assertIn("offscreen", self.chat("Body swap 1 5")[0])
        self.assertEqual(self.inspect(OBJECTS)[0], objects)
        found, updated = self.chat("Body find luna", OBJECTS)
        self.assertIn("found luna at station 5", found)
        marks = json.loads(updated)
        self.assertEqual(marks["seen"][4], marks["names"]["luna"])
        self.assertEqual(marks["seen"][0], marks["names"]["sol"])
        after = self.check_trips(trips + [(1, 40), (5, 20)])
        self.assertEqual(after[:len(before)], before)
        self.assertEqual(self.lessons(), [None, None])

        self.chat("Rollback Pi")
        self.assertEqual(self.state.read_bytes(), anchor)
        self.assertEqual(self.check_trips(trips), before)
        self.assertEqual(self.inspect(OBJECTS)[0], objects)
        self.assertIn("Spent 28 of 28", self.chat("Body visit 5 within 28")[0])
        self.check_trips(trips + [(5, 28)])

    def test_rough_edges_change_price_without_rewriting_flat_lessons(self):
        self.chat("Body episode 4 0 1", "Body study 6")
        self.assertEqual(self.inspect("walk from 5 to 11?"), ["12"])
        flat = self.lessons()
        self.start("rough", 2)
        for unknown in self.inspect("Body visit 11 within 99", QUESTION,
                                    "walk from 5 to 11?", "Imagine: walk from 5 to 11"):
            self.assertIn("rough", unknown)
        self.chat("Body visit 4")
        self.check_trips([(4, 12)])
        self.assertIn("measured rough", self.inspect("Body visit 5 within 99")[0])
        route = "route 2 0 for walk from 5 to 4"
        self.assertIn("No changes made", self.inspect("Body act " + route)[0])
        self.chat("Body visit 5")
        direct, imagined = self.inspect("walk from 5 to 11?", "Imagine: walk from 5 to 11")
        self.assertEqual(direct, "32")
        self.assertIn("Simulated prediction: 32.", imagined)
        self.assertIn("No changes made", self.inspect("Body visit 12 within 35")[0])
        self.assertIn("Spent 36 of 36", self.chat("Body visit 12 within 36")[0])
        self.assertIn("Spent 46 of 46", self.chat("Body visit 3 within 46")[0])
        self.check_trips([(4, 12), (5, 6), (12, 36), (3, 46)])
        self.inspect("Body record energy")
        # Planning and acting must both use the new price of six for
        # this edge even though the flat rule would produce two jobs.
        self.assertIn("1 of 6", self.inspect("Body plan " + route)[0])
        self.assertIn("1 of 6", self.chat("Body act " + route)[0])
        self.assertEqual(self.lessons(), flat)
        self.assertEqual(self.chat("Body episode 4 0 1", "walk from 5 to 11?")[-1], "12")

    def test_new_pack_starts_with_no_observed_rates(self):
        self.start("plain", 0, at=9)
        self.chat("Body visit 10")
        self.check_trips([(10, 2)])
        self.start("plain", 3, at=9)
        self.inspect("Body terrain ridge 3", "Body visit 10 within 99")
        self.chat("Body visit 10")
        self.assertIn("Spent 45 of 45", self.chat("Body visit 1 within 45")[0])
        self.check_trips([(10, 5), (1, 45)])
        self.assertEqual(self.lessons(), [None, None])

    def test_alternate_question_forms_cannot_reuse_flat_predictions(self):
        self.chat("Body episode 4 0 1", "Body study 6")
        flat = self.lessons()
        self.start("ridge", 1)
        direct = ("walk  from 5 to 11?", "walk\tfrom 5 to 11?", "walk from 5 to 11??",
                  "walk from 5 to 11?.", "walk from 5 to 11 ? ?")
        imagined = "Imagine: walk  from 11 to 5?"
        unsupported = ("Compare models: walk from 5 to 11", "Compare models: walk\tfrom 11 to 5?",
                       "Imagine: walk  from 5 to 11 | set @a = 10")
        for answer in self.inspect(*direct, imagined):
            self.assertIn("need a measured", answer)
        for answer in self.inspect(*unsupported):
            self.assertIn("directly on this terrain", answer)

        # The same evidence must distinguish uphill from downhill even
        # when a saved flat rule would price both directions at 12.
        self.chat("Body visit 6", "Body visit 5")
        self.check_trips([(6, 25), (5, 3)])
        self.assertEqual(self.inspect(*direct), ["20"] * len(direct))
        self.assertIn("Simulated prediction: 28.", self.inspect(imagined)[0])
        for answer in self.inspect(*unsupported):
            self.assertIn("directly on this terrain", answer)
        self.assertEqual(self.lessons(), flat)


if __name__ == "__main__":
    unittest.main()
