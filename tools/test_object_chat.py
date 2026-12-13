"""Exercise contact, recall and search across managed native chat restarts."""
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
OBJECTS = "Body objects trace"
STATIONS = "Body stations trace"


class ManagedChat(unittest.TestCase):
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

    def chat(self, *commands):
        # Reopen the profile and start a new native process on every call.
        with self.store.session():
            output = subprocess.check_output(
                [self.binary], input="\n".join(commands) + "\n", cwd=self.root, encoding="utf-8", timeout=60)
        replies = output.splitlines()
        self.assertEqual(len(replies), len(commands) + 1, output)
        self.assertTrue(replies[-1].startswith("Goodbye."), output)
        return replies[:-1]

    def inspect(self, *commands):
        before = self.state.read_bytes()
        replies = self.chat(*commands)
        self.assertEqual(self.state.read_bytes(), before)
        return replies


@unittest.skipUnless(CHAT, "supply native chat")
class ObjectChat(ManagedChat):
    binary = CHAT

    def snapshot(self, *commands):
        replies = self.chat(*commands, OBJECTS, STATIONS, "Body trace")
        objects, stations, trace = map(json.loads, replies[-3:])
        frames = trace["frames"]
        sense = frames[-1]["sense"]
        self.assertNotIn("bays", objects)
        self.assertEqual((objects["at"], objects["tick"]), (stations["at"], stations["tick"]))
        self.assertEqual(stations["at"], sense["x"] + 1)
        self.assertEqual(stations["tick"], sense["tick"])
        self.assertEqual([f["sense"]["tick"] for f in frames], list(range(len(frames))))
        for tick, at, mark in objects["observations"]:
            observed = frames[tick]["sense"]
            self.assertEqual((observed["contact"], observed["target"], observed["x"] + 1), (1, at, at))
            self.assertIn(mark, range(1, 13))
        return objects, stations, frames

    def check_search(self, before, after, stops):
        objects, stations, frames = after
        prior, old_stations, history = before
        self.assertEqual(frames[:len(history)], history)
        self.assertEqual(objects["names"], prior["names"])
        self.assertEqual(stations["lessons"], old_stations["lessons"])
        self.assertEqual(stations["teachable"], 0)
        visits = stations["visits"]
        n = len(old_stations["visits"])
        self.assertEqual(visits[:n], old_stations["visits"])
        self.assertEqual([v["to"] for v in visits[n:]], stops)
        observations = objects["observations"]
        self.assertEqual(observations[:-len(stops)], prior["observations"])
        self.assertEqual([obs[:2] for obs in observations[-len(stops):]],
                         [[v["tick"], v["to"]] for v in visits[n:]])
        start = prior["at"]
        for visit in visits[n:]:
            end = visit["to"]
            self.assertEqual((visit["from"], visit["steps"]), (start, 10))
            self.assertEqual((visit["action"], visit["stride"]), (1 if end < start else 2, abs(end - start)))
            sense = frames[visit["tick"]]["sense"]
            self.assertEqual((sense["x"] + 1, sense["target"], sense["contact"], sense["raised"]),
                             (end, end, 1, 1))
            start = end
        self.assertEqual((objects["at"], objects["tick"]), (start, len(frames) - 1))

    def test_hidden_swap_requires_contact_and_rollback_restores_both_worlds(self):
        original = self.snapshot("Body episode 2 0 1", "Body call luna", "Body visit 4",
                                 "Body call sol", "Body visit 11")
        objects = original[0]
        luna, sol = (objects["names"][word] for word in ("luna", "sol"))
        self.assertNotEqual(luna, sol)
        self.assertEqual((objects["seen"][1], objects["seen"][3]), (luna, sol))
        self.assertEqual([i + 1 for i, mark in enumerate(objects["seen"]) if mark], [2, 4, 11])
        where = self.inspect("Body where luna", "Body where sol")
        for text, station in zip(where, (2, 4)):
            self.assertIn(f"station {station}", text)
        self.assertIn("Pi checkpoint saved", self.chat("Checkpoint Pi")[0])
        saved = self.state.read_bytes()

        # Neither the observations nor the body's clock change during a hidden swap.
        self.assertEqual(self.snapshot("Body swap 2 4"), original)
        self.assertNotEqual(self.state.read_bytes(), saved)
        self.assertEqual(self.inspect("Body where luna", "Body where sol"), where)
        result, why = self.chat("Body find luna", "Why?")
        self.assertIn("found luna at station 4", result)
        self.assertIn("last known location", why)
        self.assertIn("previous location of the replacement", why)
        found = self.snapshot()
        self.check_search(original, found, [2, 4])
        self.assertEqual((found[0]["seen"][1], found[0]["seen"][3]), (sol, luna))
        self.assertEqual(self.snapshot(), found)
        self.inspect("Body teach false lesson")
        self.assertIn("station 4", self.inspect("Body where luna")[0])

        # An unseen exchange is not a new action by Pi. It must not
        # invalidate the example from which Pi can learn the search verb.
        self.assertEqual(self.snapshot("Body swap 10 11"), found)
        self.assertIn(b"swap 10 11\n", self.state.read_bytes())
        self.chat("Body verb busca luna")
        self.assertEqual(self.inspect("Interpret busca sol"), ["find sol"])

        # From the same visible state, the unswapped world needs only one stop.
        self.assertEqual(self.snapshot("Rollback Pi"), original)
        self.assertEqual(self.state.read_bytes(), saved)
        direct = self.snapshot("Body find luna")
        self.check_search(original, direct, [2])
        self.assertEqual(direct[0]["seen"][1], luna)
        # Compare all motor commands and sensor frames with the two explicit walks.
        manual = self.snapshot("Rollback Pi", "Body swap 2 4", "Body visit 2", "Body visit 4")
        self.assertEqual(manual[2], found[2])

    def test_unfamiliar_replacement_triggers_a_nearest_first_search(self):
        before = self.snapshot("Body episode 3 0 1", "Body call amber", "Body visit 11", "Body swap 3 5")
        amber = before[0]["names"]["amber"]
        # Station 5 is unobserved. A planner reading the simulator's layout
        # could jump straight there. On a tie Pi tries the lower station.
        after = self.snapshot("Body find amber")
        self.check_search(before, after, [3, 2, 1, 4, 5])
        self.assertEqual(after[0]["seen"][4], amber)
        self.assertNotIn(amber, after[0]["seen"][:4])

    def test_unverified_hint_survives_budget_exhaustion_and_a_weaker_episode(self):
        # Leave exactly one visit. Checking the remembered bay displaces
        # the old belief, but the replacement's former bay is only a clue.
        before = self.snapshot("Body episode 2 0 1", "Body call amber", "Body visit 4",
                               "Body call jade", *(("Body visit 10", "Body visit 11") * 5),
                               "Body swap 2 4")
        amber, jade = (before[0]["names"][word] for word in ("amber", "jade"))
        after = self.snapshot("Body find amber")
        self.check_search(before, after, [2])
        memory = after[0]
        self.assertEqual((memory["seen"][1], memory["seen"][3]), (jade, 0))
        self.assertNotIn(amber, memory["seen"])
        self.assertEqual(memory["hints"][amber - 1], 4)
        where, _, _ = self.inspect("Body where amber", "Body find amber", "Body verb seek amber")
        self.assertIn("don't know", where)
        self.assertIn("check station 4", where)
        self.assertEqual(self.snapshot(), after)
        restarted = self.snapshot("Body episode 11 1 3")
        recovered = self.snapshot("Body find amber")
        self.check_search(restarted, recovered, [4])
        self.assertEqual(recovered[0]["seen"][3], amber)
        self.assertEqual(recovered[0]["hints"][amber - 1], 0)
        self.assertEqual(recovered[1]["visits"][0]["load"], 1)

    def test_multilingual_aliases_follow_a_mark_observed_on_a_learned_walk(self):
        before = self.snapshot("Body episode 2 0 1", "Body call Caja", "Body call 箱",
                               "Body visit 4", "Body teach derecha dos", "Body call sol",
                               "Body visit 11", "Body swap 2 4", "Body visit 2")
        objects = before[0]
        mark = objects["names"]["caja"]
        self.assertEqual(objects["names"]["箱"], mark)
        self.assertEqual(objects["seen"][1], objects["names"]["sol"])
        self.assertNotIn(mark, objects["seen"])
        after, stations, _ = self.snapshot("Body follow dos derecha")
        self.assertEqual(stations["at"], 4)
        self.assertEqual(after["seen"][3], mark)
        for text in self.inspect("Body where caja", "Body where 箱"):
            self.assertIn("station 4", text)

    def test_first_name_upgrades_a_walk_journal_and_recalibration_preserves_a_hidden_change(self):
        *_, stations, trace, saved = self.chat("Body learn", "Body episode 2 0 1", "Body visit 4",
                                               "Body teach derecha dos", STATIONS, "Body trace", "Checkpoint Pi")
        self.assertIn("Pi checkpoint saved", saved)
        legacy = self.state.read_bytes()
        self.assertTrue(legacy.startswith(b"pi-body-3\n"))
        objects, active, frames = self.snapshot("Body call luna")
        self.assertTrue(self.state.read_bytes().startswith(b"pi-body-4\n"))
        self.assertEqual((active, frames), (json.loads(stations), json.loads(trace)["frames"]))
        mark = objects["names"]["luna"]
        self.assertEqual(objects["observations"], [[active["tick"], 4, mark]])

        self.chat("Body visit 11", "Body swap 2 4", "Body adapt 5", "Body adapt 6")
        resumed, _, _ = self.snapshot("Body episode 11 0 1")
        self.assertEqual(resumed["seen"][3], mark)
        self.assertIn("station 4", self.inspect("Body where luna")[0])
        moved, _, _ = self.snapshot("Body visit 2", "Body follow dos derecha")
        self.assertEqual((moved["at"], moved["seen"][1]), (4, mark))
        self.assertNotEqual(moved["seen"][3], mark)
        self.assertIn("station 2", self.inspect("Body where luna")[0])

        self.assertEqual(self.chat("Rollback Pi", STATIONS, "Body trace")[-2:], [stations, trace])
        self.assertEqual(self.state.read_bytes(), legacy)

    def test_invalid_names_swaps_and_searches_leave_the_journal_untouched(self):
        self.chat("Body call first", "Body find first", "Body swap 1 11")
        self.assertFalse(self.state.exists())
        before = self.snapshot("Body episode 7 0 1", "Body call first")
        self.inspect("Body call", "Body call first", "Body call two words", "Body call " + "a" * 49,
                     "Body find missing", "Body where missing", "Body find first extra",
                     "Body swap 1", "Body swap 1 1", "Body swap 1 6", "Body swap 0 11",
                     "Body swap 1 13", "Body swap 2 11", "Body swap 1 10", "Body swap 1 11 extra")
        self.assertEqual(self.snapshot(), before)
        original = self.state.read_bytes()
        self.assertEqual(self.snapshot("Body swap 1 11"), before)
        self.assertNotEqual(self.state.read_bytes(), original)
        self.chat("Body visit 11", "Body call second")
        self.inspect("Body call first")
        pending = self.snapshot("Body route 3 6 2")
        self.inspect("Body find first")
        self.assertEqual(self.snapshot(), pending)
        ready = self.snapshot("Body finish")
        found = self.snapshot("Body find first")
        self.check_search(ready, found, [7])
        self.chat("Body lower")
        self.inspect("Body find second")

    def reject_edit(self, *changes):
        valid = self.state.read_bytes()
        version, _, payload = valid.decode().split("\n", 2)
        self.assertIn(version, ("pi-body-4", "pi-body-5"))
        for old, new in changes:
            self.assertIn(old, payload)
            payload = payload.replace(old, new, 1)
        self.state.write_bytes(signed(payload).replace(b"pi-body-1", version.encode(), 1))
        try:
            for reply in self.inspect(OBJECTS, "Body visit 5"):
                self.assertIn("could not verify", reply)
        finally:
            self.state.write_bytes(valid)

    def test_replay_rejects_impossible_events_with_valid_checksums(self):
        before = self.snapshot("Body episode 2 0 1", "Body call luna", "Body visit 4",
                               "Body visit 11", "Body swap 2 4", "Body find luna")
        payload = self.state.read_bytes().decode().split("\n", 2)[2]
        rack = next(line for line in payload.splitlines() if line.startswith("rack "))
        parts = rack.split()
        first, home, original = before[0]["observations"][0]
        tick, at, mark = before[0]["observations"][-1]
        touch = f"touch {tick} {at} {mark}"
        changes = [
            (rack, " ".join(parts[:-1])),
            (rack, " ".join(parts[:1] + [parts[2]] + parts[2:])),
            (f"touch {first} {home} {original}", f"touch {first - 1} {home} {original}"),
            ("call luna", "swap 9 10\ncall luna"),
            (touch, f"touch {tick} {at} {mark % 12 + 1}"),
            (touch, f"touch {tick - 1} {at} {mark}"),
            ("swap 2 4", "swap 2 11"),
            ("find luna", "find unknown"),
            ("hunt 1 9 0", "visit 1 9 0"),
            ("visit 2 2 0", "hunt 2 2 0"),
        ]
        for old, new in changes:
            with self.subTest(change=new):
                self.reject_edit((old, new))
        self.assertEqual(self.snapshot(), before)

        # Once names persist, a new episode must observe the starting
        # crate even if a later visit would also be a valid contact.
        objects, _, _ = self.snapshot("Body episode 6 0 1", "Body visit 9")
        first, second = objects["observations"]
        self.assertEqual((first[1], second[1]), (6, 9))
        self.reject_edit((f"touch {first[0]} 6 {first[2]}\n", ""))

    def test_archive_requires_a_surviving_contact(self):
        self.chat("Body episode 2 0 1", "Body call luna", "Body start 8 6")
        rack = next(line for line in self.state.read_text().splitlines() if line.startswith("rack "))
        parts = rack.split()
        self.assertEqual(parts[14], "3")
        parts[14] = "0"
        self.reject_edit((rack, " ".join(parts)))
        self.assertIn("station 2", self.inspect("Body where luna")[0])

    def test_replay_rejects_a_delivery_hidden_inside_a_search(self):
        # Use real visits and a real order so every individual tick and
        # mark is consistent. Only the alleged search is impossible.
        before = self.snapshot("Body episode 2 0 1", "Body call luna", "Body visit 4",
                               "Body visit 11", "Body swap 2 4", "Body visit 2",
                               "Body route 1 6 2", "Body visit 4")
        self.reject_edit(("swap 2 4\n", "swap 2 4\nfind luna\n"),
                         ("visit 1 9 0", "hunt 1 9 0"),
                         ("1 6 2 1 visit 2 2 0", "1 6 2 1 hunt 2 2 0"))
        self.assertEqual(self.snapshot(), before)


if __name__ == "__main__":
    unittest.main()
