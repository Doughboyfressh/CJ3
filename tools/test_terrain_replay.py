"""Check directed strides and replay in disposable native chat profiles."""
from collections import Counter
import json
from pathlib import Path
import sys
import unittest

from test_body_chat import signed
from test_object_chat import ManagedChat, OBJECTS, STATIONS


CHAT = Path(sys.argv.pop(1)).resolve() if __name__ == "__main__" and len(sys.argv) > 1 else None
TERRAIN = "Body terrain trace"
TRACE = "Body trace"
OUT_BACK = ("Body visit 12", "Body visit 1")
EDGES = [(i, i + 1) for i in range(1, 12)] + [(i, i - 1) for i in range(12, 1, -1)]


def stride(terrain, pack, start, end):
    """Price a single directed edge using 1-based stations."""
    if terrain == "ridge":
        ascent = start < end <= 6 or start > end >= 6
        return ("uphill", 4 + pack) if ascent else ("downhill", 2 + pack)
    if terrain == "rough" and 4 <= min(start, end) <= 8:
        return "rough", 4 + pack
    return "level", 2 + pack


@unittest.skipUnless(CHAT, "supply native chat")
class TerrainReplay(ManagedChat):
    binary = CHAT

    def check_frames(self, before, after, terrain, pack, automatic=True):
        """Reconstruct energy, heat and fatigue independently of the visit log."""
        self.assertEqual(after[:len(before)], before)
        edges = []
        counts = Counter()
        costs = {}
        for tick in range(len(before), len(after)):
            old = after[tick - 1]["sense"]
            action, now = after[tick]["action"], after[tick]["sense"]
            self.assertEqual((now["tick"], now["terrain"], now["pack"]), (tick, terrain, pack))
            if old["x"] != now["x"]:
                a, b = old["x"] + 1, now["x"] + 1
                self.assertEqual((action, now["event"]), ("right" if b > a else "left", "walked"))
                self.assertEqual(abs(b - a), 1)
                if automatic:
                    self.assertEqual(old["fresh"], 1)
                    self.assertGreaterEqual(old["balance"], 75)
                surface, cost = stride(terrain, pack, a, b)
                self.assertEqual(now["surface"], surface)
                edges.append((a, b))
                counts[surface] += 1
                costs[surface] = cost
            else:
                self.assertNotIn("surface", now)
                self.assertNotEqual(now["event"], "walked")
                cost = {"rested": -30, "touched": 2, "gripped": 1,
                        "lifted": 2 + 2 * now["effort"]}.get(now["event"], 0)
            heat = -12 if cost < 0 else (cost + 2) // 3
            self.assertEqual(now["energy"], min(100, old["energy"] - cost))
            self.assertEqual(now["temperature"], max(20, min(50, old["temperature"] + heat)))
            self.assertEqual(now["fatigue"], max(0, min(100, old["fatigue"] + cost + now["effort"])))
        return edges, costs, counts

    def test_all_directed_edges_for_every_terrain_and_pack(self):
        for terrain in ("plain", "rough", "ridge"):
            for pack in range(4):
                with self.subTest(terrain=terrain, pack=pack):
                    replies = self.chat("Body episode 1 0 1", TRACE, f"Body terrain {terrain} {pack}",
                                        TERRAIN, *OUT_BACK, TRACE, TERRAIN)
                    before, cold, after, learned = (json.loads(replies[i]) for i in (1, 3, 6, 7))
                    self.assertEqual((cold["terrain"], cold["pack"]), (terrain, pack))
                    self.assertFalse(cold["counts"] or cold["costs"] or cold["conflicts"])
                    edges, costs, counts = self.check_frames(before["frames"], after["frames"], terrain, pack)
                    self.assertEqual(edges, EDGES)
                    self.assertEqual(learned["counts"], counts)
                    self.assertEqual(learned["costs"], costs)
                    self.assertFalse(learned["conflicts"])

    def test_loaded_round_trips_recover_and_stop_at_twelve_visits(self):
        self.chat("Body episode 1 0 1", "Body terrain ridge 3", "Body call luna",
                  "Body route 2 6 2", "Body finish", "Checkpoint Pi")
        original = self.state.read_bytes()
        before = json.loads(self.inspect(TRACE)[0])["frames"]
        reports = (TRACE, TERRAIN, STATIONS, OBJECTS)
        saved = self.chat(*(OUT_BACK * 6), *reports)[-4:]
        trace, learned, stations, objects = map(json.loads, saved)
        frames = trace["frames"]
        edges, costs, counts = self.check_frames(before, frames, "ridge", 3)
        self.assertEqual(edges, EDGES * 6)
        self.assertEqual((learned["costs"], learned["counts"]), (costs, counts))
        self.assertTrue(any(f["sense"]["event"] == "rested" for f in frames[len(before):]))
        self.assertEqual([v["to"] for v in stations["visits"]], [12, 1] * 6)
        for v, reading in zip(stations["visits"], objects["observations"][1:]):
            self.assertEqual(reading[:2], [v["tick"], v["to"]])
            self.assertEqual(frames[v["tick"]]["sense"]["raised"], 1)
        self.assertEqual(len(objects["observations"]), 13)
        self.assertEqual(self.inspect("Body visit 12", "Body terrain rough 0", *reports)[-4:], saved)
        self.chat("Rollback Pi")
        self.assertEqual(self.state.read_bytes(), original)
        self.assertEqual(self.chat(*(OUT_BACK * 6), *reports)[-4:], saved)

    def test_manual_stride_failure_rest_and_retry_do_not_teach_a_visit(self):
        self.chat("Body episode 12 0 1", "Body terrain ridge 3")
        before, cold = self.inspect(TRACE, TERRAIN)
        commands = ["lower", "release", "retract"] + ["rest"] * 3 + ["left"] * 11 + ["rest", "left"]
        after, learned = self.chat(*(f"Body {a}" for a in commands), TRACE, TERRAIN)[-2:]
        frames = json.loads(after)["frames"]
        history = json.loads(before)["frames"]
        self.check_frames(history, frames, "ridge", 3, automatic=False)
        tail = frames[len(history):]
        self.assertEqual([f["action"] for f in tail], commands)
        self.assertIn("exhausted", [f["sense"]["event"] for f in tail])
        self.assertLess(min(f["sense"]["energy"] for f in tail), 50)
        self.assertEqual([f["sense"]["event"] for f in tail[-2:]], ["rested", "walked"])
        self.assertEqual(learned, cold)
        self.assertEqual(self.inspect(TRACE, TERRAIN), [after, cold])

    def test_resigned_invalid_terrain_cannot_replace_the_world(self):
        self.chat("Body episode 1 0 1")
        self.inspect("Body terrain ridge -1", "Body terrain rough 4", "Body terrain plain 01",
                     "Body terrain ridge", "Body terrain unknown 1")
        self.chat("Body terrain ridge 1")
        self.inspect("Body terrain rough 0")
        expected = self.chat("Body call luna", "Body visit 12", TRACE)[-1]
        valid = self.state.read_bytes()
        version, _, payload = valid.decode().split("\n", 2)
        marker = " terrain ridge 1"
        self.assertIn("/" + marker + " route", payload)
        # Removing terrain or changing to pack 3 is syntactically valid,
        # but the different rest schedule breaks the saved contact tick.
        for change in (" terrain ridge -1", " terrain ridge 4", " terrain ridge 01",
                       " terrain ridge", " terrain ocean 1", marker + marker, "", " terrain ridge 3"):
            with self.subTest(change=change):
                blob = signed(payload.replace(marker, change, 1)).replace(b"pi-body-1", version.encode(), 1)
                self.state.write_bytes(blob)
                for reply in self.inspect(TRACE, "Body visit 1"):
                    self.assertIn("could not verify", reply)
        self.state.write_bytes(valid)
        self.assertEqual(self.inspect(TRACE), [expected])

    def test_unmarked_episode_replays_and_a_new_episode_clears_the_pack(self):
        # A command journal from before optional terrain was introduced.
        old = signed("now episode 1 0 1 26 -1 0 1 1 2 0 0 0 / route visit 2 11 0 visit 1 11 0 end")
        self.state.write_bytes(old)
        baseline = self.inspect(TRACE)[0]
        self.assertEqual(self.state.read_bytes(), old)
        rough = self.chat("Body episode 1 0 1", "Body terrain rough 2", *OUT_BACK, TRACE)[-1]
        normal = self.chat("Body episode 1 0 1", *OUT_BACK, TRACE)[-1]
        self.assertEqual(normal, baseline)
        # The new scene clears the pack. Its command journal is still
        # identical, while the common clock retains both completed scenes.
        local = len(json.loads(baseline)["frames"]) - 1
        base = local + len(json.loads(rough)["frames"]) - 1
        original = old.decode().split("\n", 2)[2]
        self.assertEqual(self.state.read_bytes(), signed(f"clock {base} {local}\n{original}"))
        for frame in json.loads(normal)["frames"]:
            self.assertTrue({"terrain", "surface", "pack"}.isdisjoint(frame["sense"]))


if __name__ == "__main__":
    unittest.main()
