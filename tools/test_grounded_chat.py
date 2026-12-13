"""Conversation and explicit body commands must share evidence and motion."""
import json
from pathlib import Path
import sys
import unittest

from test_object_chat import ManagedChat, OBJECTS, STATIONS
from test_walk_budget import WALKS
from test_walk_study import energy


CHAT = Path(sys.argv.pop(1)).resolve() if __name__ == "__main__" and len(sys.argv) > 1 else None
LESSONS = ("Body episode 2 0 1", "Body call nova", "Body visit 6", "Body call luna",
           "Body find nova", "Body verb busca nova", "Body episode 12 0 1")
RECALL = ("Where is nova?", "What do you remember about nova?",
          "Where did you last touch Nova?", "Where did you last see nova?")
TRACES = (OBJECTS, STATIONS, "Body trust trace", "Body trace")
ESTIMATE = "How much energy would it take to walk from station 5 to station 11?"


@unittest.skipUnless(CHAT, "supply native chat")
class GroundedChat(ManagedChat):
    binary = CHAT

    def evidence(self):
        # The latest conversational answer and its reason may change.
        files, _ = self.store.inventory()
        return {k: p.read_bytes() for k, p in files.items() if k != "pi_chat.state"}

    def unchanged(self, *commands):
        before = self.evidence()
        replies = self.chat(*commands)
        self.assertEqual(self.evidence(), before)
        return replies

    def compare_action(self, natural, direct):
        saved = self.evidence()
        self.chat("Checkpoint Pi")
        reply, = self.chat(natural)
        # Ask why after restarting, before any intervening question.
        reason, *traces = self.unchanged("Why?", *TRACES)
        after = self.evidence()
        self.assertNotEqual(saved["body.state"], after["body.state"])
        self.chat("Rollback Pi")
        self.assertEqual(self.evidence(), saved)
        self.assertEqual(self.chat(direct, "Why?", *TRACES), [reply, reason, *traces])
        self.assertEqual(self.evidence(), after)
        return reply, reason, *map(json.loads, traces)

    def test_recall_then_find_uses_only_contact_and_replays_the_search(self):
        self.chat("Body episode 4 0 1", "Body study 6", *LESSONS)
        prior = self.unchanged("Body where nova", "Why?")
        self.assertIn("mark 3", prior[0])
        self.assertIn("station 2", prior[0])
        self.assertIn("out of date", prior[1])
        self.chat("Body swap 2 6", "Body swap 6 1")
        self.assertEqual(self.unchanged(*(q for ask in RECALL for q in (ask, "Why?"))),
                         prior * len(RECALL))

        result, why, objects, stations, trust, trace = self.compare_action(
            "Can you find Nova?", "Body find nova")
        self.assertRegex(self.unchanged(ESTIMATE)[0], r"\b12 walking energy units\b")
        self.assertIn("found nova at station 1", result)
        self.assertIn("I looked for mark 3", why)
        self.assertEqual(trust["samples"], [[3, 6, 6, 8]])
        visits = stations["visits"]
        self.assertEqual([v["to"] for v in visits], [2, 6, 5, 4, 3, 1])
        self.assertEqual(objects["observations"][-1][1:], [1, 3])
        contacts = objects["observations"][1:]
        self.assertEqual(len(contacts), len(visits))
        for visit, (tick, station, mark) in zip(visits, contacts):
            self.assertEqual((tick, station), (visit["tick"], visit["to"]))
            sense = trace["frames"][tick]["sense"]
            self.assertEqual((sense["contact"], sense["x"] + 1), (1, station))
            self.assertIn(f"At station {station} ", why)
            self.assertIn(f"felt mark {mark}.", why)
        current, = self.unchanged("Body where nova")
        self.assertIn("station 1", current)
        self.assertEqual(self.unchanged(*RECALL), [current] * len(RECALL))
        self.chat("Rollback Pi")
        self.assertEqual(self.unchanged(RECALL[1], "Why?"), prior)

    def test_translation_reuses_a_demonstrated_search_with_another_crate(self):
        self.chat(*LESSONS, "Body swap 2 6", "Teach language seek() => luna busca")
        gloss, why, alias = self.unchanged("busca luna", "Why?", "seek()")
        self.assertEqual((gloss, alias), ("find luna", "luna busca"))
        for witness in ("busca", "nova", "luna", "mark 9"):
            self.assertIn(witness, why)
        reply, _, objects, stations, *_ = self.compare_action(
            "Could you please seek()?", "Body do luna busca")
        self.assertIn("found luna", reply)
        self.assertEqual(objects["observations"][-1][1:], [2, 9])
        self.assertEqual([v["to"] for v in stations["visits"]], [6, 2])
        self.chat("Rollback Pi")
        self.assertEqual(self.chat("Please busca luna."), [reply])

    def test_mentions_negation_and_ambiguous_actions_never_move(self):
        mentions = ('"seek()"', "'seek()'", "‘seek()’", "“seek()”", "never seek()", "don't seek()",
                    "plan search", "imagine search", "preview search", "explain search")
        self.chat(*LESSONS, "Teach language seek() => busca luna", "Teach language again => seek()",
                  "Teach language reset => body find nova",
                  *(f"Teach language {term} => busca nova" for term in mentions))
        self.assertEqual(self.unchanged(*(f"Interpret {term}" for term in mentions)),
                         ["busca nova"] * len(mentions))
        replies = self.unchanged(
            "Can you find Orion?", "Where is orion?", "What do you remember about Orion?",
            "Don't find nova.", "Do not find nova.", "Please don't find nova.",
            '"Can you find Nova?"', "Please 'find nova'", "What if you find nova?",
            "How would you find nova?", "Plan to find nova.", "Can you find nova and luna?",
            "Please busca nova | busca luna", "Please again.", "Can you reset?",
            *(f"Please {term}" for term in mentions))
        for reply in replies:
            self.assertNotIn("I found", reply)
            self.assertNotIn("I checked", reply)
        self.chat("Body visit 10", "Body teach busca luna", "Teach language find nova => wait")
        self.assertEqual(json.loads(self.unchanged(STATIONS)[0])["lessons"][0][:2], ["busca", "luna"])
        self.unchanged("Can you busca luna?", "Please seek().", "Please find nova.")

    def test_ordinary_facts_and_taught_answers_keep_their_meanings(self):
        self.chat(*LESSONS, "Nova is Mira's parent.", "Mira is Ada's parent.")
        question = "Who is Ada's grandparent?"
        self.assertEqual(self.unchanged(question), ["Nova is Ada's grandparent."])
        self.unchanged("Can you find Mira?")
        self.assertIn("found nova", self.chat("Find Nova.")[0])
        self.chat("Body visit 6", "Teach language where is nova => outside",
                  "Teach language can you find nova => a question")
        self.assertEqual(self.unchanged(RECALL[0], "Can you find Nova?", question),
                         ["outside", "a question", "Nova is Ada's grandparent."])

    def test_energy_question_uses_verified_learning_without_training(self):
        # The examples suffice to train a program. This phrasing must only
        # inspect existing programs, even when all the evidence is available.
        self.chat("Body episode 4 0 1", *WALKS, "Body record energy", "Checkpoint Pi")
        self.assertNotIn("cognition.txt", self.evidence())
        self.assertNotRegex(self.unchanged(ESTIMATE)[0], r"\d+ walking energy units")
        self.assertEqual(self.chat("walk from 2 to 9?"), ["14"])
        self.assertNotIn(b"walk from 5 to 11|", self.evidence()["demonstrations.txt"])
        estimate, = self.unchanged(ESTIMATE)
        proof, reverse = self.unchanged("Why?", "How much energy to walk from 11 to 5?")
        for prediction in (estimate, reverse):
            self.assertRegex(prediction, r"\b12 walking energy units\b")
        self.assertIn("examples", proof)
        self.assertIn("station 5 to 11", proof)
        invalid = ("0 to 11", "5 to 13", "05 to 11", "5 to 5", "5 to 11 and then from 11 to 7")
        for answer in self.unchanged(*(f"How much energy to walk from {pair}?" for pair in invalid)):
            self.assertNotRegex(answer, r"\d+ walking energy units")

        # Check the held-out prediction against sensor deltas on an actual walk.
        _, initial, _, trace = self.chat("Body episode 5 0 1", "Body sense",
                                         "Body visit 11 within 12", "Body trace")
        frames = json.loads(trace)["frames"]
        self.assertEqual(frames[-1]["sense"]["x"] + 1, 11)
        self.assertEqual(energy(frames, json.loads(initial)["tick"], len(frames) - 1), 12)
        self.chat("Example: walk from 4 to 6 => 99")
        self.assertNotRegex(self.unchanged(ESTIMATE)[0], r"\d+ walking energy units")
        self.chat("Rollback Pi")
        self.assertNotRegex(self.unchanged(ESTIMATE)[0], r"\d+ walking energy units")


if __name__ == "__main__":
    unittest.main()
