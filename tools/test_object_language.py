"""Use action demonstrations to interpret new phrases about named crates."""
import json
from pathlib import Path
import sys
import unittest

from test_body_chat import signed
from test_object_chat import ManagedChat


CHAT = Path(sys.argv.pop(1)).resolve() if __name__ == "__main__" and len(sys.argv) > 1 else None
OBJECTS = "Body objects trace"
TWO_NAMES = ("Body episode 4 0 1", "Body call caja", "Body visit 9", "Body call 箱")


@unittest.skipUnless(CHAT, "supply native chat")
class ObjectLanguage(ManagedChat):
    binary = CHAT

    def test_search_verb_transfers_to_a_new_noun_after_restart(self):
        self.chat(*TWO_NAMES, "Body find caja", "Body verb BuScA caja")
        learned = json.loads(self.chat(OBJECTS)[0])
        self.assertEqual(learned["verbs"], {"busca": "caja"})
        self.assertEqual(learned["at"], 4)
        first, why, reverse = self.inspect("Interpret busca 箱", "Why?", "Interpret 箱 busca")
        self.assertEqual((first, reverse), ("find 箱", "find 箱"))
        for witness in ("busca", "caja", "箱", str(learned["names"]["箱"])):
            self.assertIn(witness, why)
        self.assertIn("Pi checkpoint saved", self.chat("Checkpoint Pi")[0])
        _, moved, frames = self.chat("Body do 箱 busca", OBJECTS, "Body trace")
        self.assertEqual(json.loads(moved)["at"], 9)
        self.inspect("Body verb 箱 other")
        # Compare the whole motion with a direct request, including recovery.
        _, _, direct = self.chat("Rollback Pi", "Body find 箱", "Body trace")
        self.assertEqual(direct, frames)

    def test_only_a_demonstrated_search_can_teach(self):
        self.chat(*TWO_NAMES)
        self.inspect("Body verb busca caja", "Body do busca caja")
        self.chat("Body find caja")
        self.inspect("Body verb busca 箱", "Body verb caja 箱", "Body verb caja caja",
                     "Body verb busca", "Body verb busca caja now", "Body verb caja " + "w" * 49)
        _, taught = self.chat("Body verb caja busca", OBJECTS)
        self.assertEqual(json.loads(taught)["verbs"], {"busca": "caja"})
        self.inspect("Body verb another caja", "Body call busca", "Body do caja 箱",
                     "Body do busca busca", "Body do busca unknown", "Body do unknown 箱",
                     "Body do busca 箱 now", "Body do busca")
        self.chat("Body find 箱")
        self.inspect("Body verb busca 箱")
        _, taught = self.chat("Body verb 箱 探す", OBJECTS)
        self.assertEqual(json.loads(taught)["verbs"], {"busca": "caja", "探す": "箱"})
        self.inspect("Body do busca 探す")
        self.assertEqual(self.inspect("Interpret 探す caja"), ["find caja"])

    def test_taught_text_has_priority_without_becoming_a_motor_command(self):
        self.chat(*TWO_NAMES, "Body find caja", "Body verb locate() caja",
                  "Teach language locate() 箱 => pause")
        self.assertEqual(self.inspect("Interpret locate() 箱"), ["pause"])
        self.inspect("Body do pause 箱")
        _, moved = self.chat("Body do locate() 箱", OBJECTS)
        self.assertEqual(json.loads(moved)["at"], 9)

    def test_existing_walk_meaning_is_stable_when_the_words_also_name_a_search(self):
        self.chat(*TWO_NAMES, "Body teach busca 箱", "Body find caja", "Body verb busca caja",
                  "Body episode 2 0 1")
        self.assertEqual(self.inspect("Interpret busca 箱", "Interpret busca caja"),
                         ["right 5", "find caja"])
        _, walk, _, search = self.chat("Body follow busca 箱", OBJECTS, "Body do busca 箱", OBJECTS)
        self.assertEqual((json.loads(walk)["at"], json.loads(search)["at"]), (7, 9))

    def test_a_delivery_or_manual_step_closes_the_action_example(self):
        self.chat(*TWO_NAMES, "Body find caja", "Body route 1 6 2")
        self.inspect("Body verb busca caja")
        _, before, _, after = self.chat("Body find 箱", OBJECTS, "Body lower", "Body sense")
        self.assertEqual(json.loads(before)["at"], 9)
        self.assertGreater(json.loads(after)["tick"], json.loads(before)["tick"])
        self.inspect("Body verb busca 箱")
        self.assertEqual(json.loads(self.chat(OBJECTS)[0])["verbs"], {})

    def test_verb_tracks_the_named_crate_when_its_station_changes(self):
        self.chat("Body episode 2 0 1", "Body call caja", "Body visit 4", "Body call 箱",
                  "Body find caja", "Body verb busca caja", "Body episode 11 1 3")
        original, _, changed = self.chat(OBJECTS, "Body swap 2 4", OBJECTS)
        before, after = map(json.loads, (original, changed))
        self.assertEqual(after["seen"], before["seen"])
        self.assertEqual(after["seen"][3], before["names"]["箱"])
        # A physical search must check the remembered location first.
        _, report, stations = self.chat("Body do busca 箱", OBJECTS, "Body stations trace")
        result = json.loads(report)
        self.assertEqual(result["at"], 2)
        self.assertEqual(result["seen"][1], before["names"]["箱"])
        self.assertEqual(result["verbs"], {"busca": "caja"})
        self.assertEqual([v["to"] for v in json.loads(stations)["visits"]], [4, 2])

    def test_replay_requires_a_demonstration_before_using_the_verb(self):
        self.chat(*TWO_NAMES, "Body find caja", "Body verb busca caja", "Body do busca 箱")
        original = self.state.read_bytes()
        payload = original.decode().split("\n", 2)[2]
        for old, new in (("verb busca caja", "verb busca 箱"),
                         ("verb busca caja\n", ""),
                         ("do busca 箱", "do busca caja"),
                         ("do busca 箱", "do other 箱")):
            with self.subTest(change=new):
                self.assertIn(old, payload)
                changed = signed(payload.replace(old, new, 1))
                self.state.write_bytes(changed.replace(b"pi-body-1", original.splitlines()[0], 1))
                self.assertIn("could not verify", self.inspect(OBJECTS)[0])
        self.state.write_bytes(original)
        self.assertEqual(self.inspect("Interpret 箱 busca"), ["find 箱"])


if __name__ == "__main__":
    unittest.main()
