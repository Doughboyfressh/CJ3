"""Ordinary Tongue readings can break ties. Simulated movement cannot."""
import json
from pathlib import Path
import sys
import unittest

from test_grounded_chat import LESSONS
from test_object_chat import ManagedChat, STATIONS
from test_route_tongue import START, TRACE
from test_shared_tasks import PACK


CHAT = Path(sys.argv.pop(1)).resolve() if __name__ == "__main__" and len(sys.argv) > 1 else None
DELIVERY = ("Teach language go => continue", "Teach language stop => wait",
            "Teach language two stop => wait wait", "Teach language stop more => wait continue")
SEARCH = ("Teach language stop => wait", "Teach language red flag => busca",
          "Teach language flag blue => busca", "Teach language red stop => wait nova")


@unittest.skipUnless(CHAT, "supply native chat")
class ActionMeanings(ManagedChat):
    binary = CHAT

    def reject(self, phrase):
        # ManagedChat reopens both the native process and the profile.
        for reply in self.inspect("Body plan " + phrase, "Body act " + phrase):
            self.assertIn("unambiguous", reply)
            self.assertIn("No changes made.", reply)

    def test_route_shortcut_cannot_bypass_a_second_meaning(self):
        # A translated action that can itself be translated is unsafe on
        # both surfaces. Check the same live route before and after rollback.
        self.chat(*START, "Teach language entrega => continue", "Checkpoint Pi")
        before, = self.inspect(TRACE)
        self.chat("Teach language continue => wait")
        self.reject("entrega")
        reply, after = self.inspect("Body say entrega", TRACE)
        self.assertIn("No moves made", reply)
        self.assertEqual(after, before)
        self.chat("Rollback Pi")
        self.assertIn("continue 1", self.inspect("Body plan entrega")[0])
        self.assertEqual(json.loads(self.chat("Body say entrega", TRACE)[1])["remaining"], 4)

    def test_two_rules_predict_three_or_four_deliveries(self):
        self.chat(*START, *DELIVERY, "Checkpoint Pi")
        # (two go) more adds one to two. two (go more) doubles two.
        # Each uses two unfamiliar fittings. Five jobs fit either reading.
        phrase = "two go more"
        first = "continue continue continue"
        gloss, plain, _, refusal, before = self.inspect(
            "Interpret " + phrase, phrase, "Please " + phrase, "Body say " + phrase, TRACE)
        self.assertEqual((gloss, plain), (first, first))
        self.assertIn("No moves made", refusal)
        self.assertEqual(json.loads(before)["remaining"], 5)
        self.reject(phrase)
        self.assertEqual(self.inspect(TRACE), [before])

        self.chat("Teach language two go more => continue continue continue continue")
        plan, = self.inspect("Body plan " + phrase)
        self.assertIn("continue 4", plan)
        done, trace = self.chat("Body act " + phrase, TRACE)
        self.assertIn("Task complete", done)
        self.assertEqual(json.loads(trace)["remaining"], 1)
        self.chat("Rollback Pi")
        self.reject(phrase)
        self.chat("Teach language two go more => wait", "Teach language two go more => continue")
        self.assertEqual(self.inspect("Interpret " + phrase), ["continue"])
        self.assertEqual(json.loads(self.chat("Body say " + phrase, TRACE)[1])["remaining"], 4)

    def test_different_splits_of_one_rule_and_nested_ties(self):
        # X near Y expands to X Y X. Two applications give five or
        # seven jobs depending on the split, even with one root pattern.
        self.chat("Body episode 2 0 1", "Body route 12 6 3", *DELIVERY,
                  "Teach language rest => idle", "Teach language stop near rest => wait idle wait")
        for phrase in ("go near go near go", "two two go more"):
            with self.subTest(phrase=phrase):
                gloss, reply = self.inspect("Interpret " + phrase, "Body say " + phrase)
                self.assertEqual(gloss.split(), ["continue"] * 5)
                self.assertIn("No moves made", reply)
                self.reject(phrase)

    def test_search_tie_cannot_move_or_start_a_route(self):
        # (red flag) blue names luna. red (flag blue) names nova.
        self.chat(*LESSONS, *SEARCH, "Teach language stop blue => wait luna",
                  *PACK, "pack 11 crates with 7 extras?")
        phrase = "red flag blue"
        gloss, plain, *_ = self.inspect("Interpret " + phrase, phrase, "Can you red flag blue?",
                                        "Please red flag blue.")
        self.assertEqual((gloss, plain), ("busca nova", "busca nova"))
        self.reject(phrase)
        route = "route 6 2 for pack 5 crates with 1 extras"
        self.assertIn("job 1 of 6", self.inspect("Body plan " + route)[0])
        self.reject(route + " | " + phrase)
        self.reject("busca luna | " + phrase)
        self.chat("Teach language red flag blue => busca luna")
        done, trace = self.chat("Body act " + phrase, STATIONS)
        self.assertIn("found luna", done)
        self.assertEqual(json.loads(trace)["at"], 6)

    def test_two_word_orders_with_the_same_action_are_safe(self):
        # Both "busca nova" and "nova busca" identify the same crate.
        self.chat(*LESSONS, *SEARCH, "Teach language stop blue => nova wait")
        self.assertIn("find nova", self.inspect("Body plan red flag blue")[0])
        done, trace = self.chat("Body act red flag blue", STATIONS)
        self.assertIn("found nova", done)
        self.assertEqual(json.loads(trace)["at"], 2)

    def test_explicit_search_request_cannot_override_a_tied_translation(self):
        self.chat(*LESSONS, "Body find luna", "Body verb red luna",
                  "Teach language stop => wait", "Teach language red => busca",
                  "Teach language nova => busca", "Teach language red stop => wait nova",
                  "Teach language stop nova => wait luna")
        gloss, plain, *replies = self.inspect("Interpret red nova", "red nova",
                                              "Please red nova.", "Can you red nova?")
        self.assertEqual((gloss, plain), ("busca nova", "busca nova"))
        for reply in replies:
            self.assertIn("I did not move", reply)
        self.reject("red nova")
        self.assertIn("found nova", self.chat("Please find nova.")[0])


if __name__ == "__main__":
    unittest.main()
