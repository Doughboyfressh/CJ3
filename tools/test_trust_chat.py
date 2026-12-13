"""Use physical searches to train, transfer and reconsider a displacement clue."""
import json
from pathlib import Path
import sys
import unittest

from test_object_chat import ManagedChat, OBJECTS, STATIONS
from test_trust_transfer import oracle


CHAT = Path(sys.argv.pop(1)).resolve() if __name__ == "__main__" and len(sys.argv) > 1 else None
TRUST = "Body trust trace"
AWAY = "Body episode 12 0 1"
SETUP = ("Body episode 2 0 1", "Body call luna", "Body visit 6", "Body find luna",
         "Body verb busca luna", AWAY)
# At the remembered station 2, Pi will encounter the crate last felt at
# station 6. A second unseen exchange moves luna from 6 to 1.
SWAP = "Body swap 2 6"
ROTATE = (SWAP, "Body swap 6 1")
# Restore the exact layout, touch the two relevant marks and start with
# all 12 visits again. These are ordinary contacts, never search outcomes.
REFRESH = (SWAP, "Body visit 6", "Body visit 2", AWAY)
RESTORE = (AWAY, "Body swap 6 1", *REFRESH)
MISSES = (*ROTATE, "Body find luna", *RESTORE)
# [wanted mark, clue station, observed station, observed mark]
MISLED = [3, 6, 6, 8]
ELSEWHERE = [3, 6, 1, 3]
CONFIRMED = [3, 6, 6, 3]


@unittest.skipUnless(CHAT, "supply native chat")
class TrustChat(ManagedChat):
    binary = CHAT

    def report(self, samples, *commands):
        state = json.loads(self.chat(*commands, TRUST)[-1])
        self.assertEqual(state["samples"], samples)
        self.assertEqual(state["total"], len(samples))
        self.assertEqual(state["hits"], sum(w == m and h == s for w, h, s, m in samples))
        return state["last"]

    def route(self, expected, *commands, prior_visits=0):
        result, why, status, trace, objects, trust = self.chat(
            *commands, "Why?", STATIONS, "Body trace", OBJECTS, TRUST)[-6:]
        visits = json.loads(status)["visits"][prior_visits:]
        self.assertEqual([v["to"] for v in visits], expected, result)
        frames = json.loads(trace)["frames"]
        seen = json.loads(objects)["observations"][prior_visits + 1:]
        self.assertEqual(len(seen), len(visits))
        for visit, (tick, station, _) in zip(visits, seen):
            sense = frames[tick]["sense"]
            self.assertEqual((tick, station), (visit["tick"], visit["to"]))
            self.assertEqual((sense["x"] + 1, sense["contact"], sense["raised"]), (station, 1, 1))
            self.assertEqual(visit["steps"], 10)
            self.assertIn(f"station {station} ", why)
        state = json.loads(trust)
        last = state["last"]
        if last is not None:
            if last["total"]:
                self.assertIn(f'{last["hits"]} out of {last["total"]}', why)
            else:
                self.assertIn("no earlier results", why)
            outcome = last["result"]
            if outcome == "unresolved":
                self.assertIsNone(last["witness"])
            else:
                row = state["samples"][-1]
                self.assertEqual(last["witness"], row)
                self.assertIn(row[2:], [obs[1:] for obs in seen])
                self.assertEqual(outcome, "hit" if row[1] == row[2] and row[0] == row[3] else "miss")
        return state, frames

    def decision(self, trust, samples, hint=6, home=2, budget=11):
        # Compare to the independent oracle using ONLY outcomes before the walk.
        expected = oracle(samples, home, hint, [12, home], budget)
        last = trust["last"]
        self.assertEqual({k: last[k] for k in expected}, expected)

    def train_two_misses(self):
        self.assertIsNone(self.report([MISLED] * 2, *SETUP, *MISSES, *MISSES))

    def test_repeated_errors_change_the_walk_and_evidence_can_reverse_it(self):
        self.assertIsNone(self.report([], *SETUP))
        # Same marks, layout, strength, geometry and budget on every trial.
        prior = []
        for i in range(3):
            path = [2, 6, 5, 4, 3, 1] if i < 2 else [2, 1]
            trust, frames = self.route(path, *ROTATE, "Body find luna")
            self.decision(trust, prior)
            prior.append(MISLED if i < 2 else ELSEWHERE)
            self.assertEqual(trust["samples"], prior)
            if i == 0:
                cold = frames
            elif i == 1:
                self.assertEqual(frames, cold)
            else:
                self.assertLess(len(frames), len(cold))
            self.assertIsNone(self.report(prior, *RESTORE))

        # When the clue is right again, nearest-first initially costs
        # more. Contact with the target there changes the NEXT decision.
        learned, _ = self.route([2, 1, 3, 4, 5, 6], SWAP, "Body find luna")
        self.decision(learned, prior)
        prior.append(CONFIRMED)
        self.assertEqual(learned["samples"], prior)
        summary, why = self.inspect("Body trust", "Why?")
        self.assertIn("1 out of 4", summary)
        self.assertIn("0 out of 3", why)
        self.assertIsNone(self.report(prior, AWAY, *REFRESH))
        recovered, _ = self.route([2, 6], SWAP, "Body find luna")
        self.decision(recovered, prior)
        self.assertEqual(recovered["samples"], prior + [CONFIRMED])

    def test_transfer_with_a_learned_verb_to_a_new_mark_after_restart_and_rollback(self):
        self.train_two_misses()
        self.chat("Body episode 5 0 1", "Body episode 3 0 1", "Body call 箱",
                  "Body episode 12 1 3", "Checkpoint Pi")
        saved = self.state.read_bytes()
        self.assertEqual(self.inspect("Interpret 箱 busca"), ["find 箱"])
        # The same plan must be chosen before Pi can distinguish a simple
        # swap from a rotation. Neither hidden command supplies a sample.
        before = self.inspect(OBJECTS, TRUST, "Body where 箱")
        self.assertEqual(self.chat("Body swap 3 5", "Body swap 5 2", OBJECTS, TRUST, "Body where 箱")[-3:],
                         before)
        rotated, short = self.route([3, 2], "Body do 箱 busca")
        self.decision(rotated, [MISLED] * 2, hint=5, home=3)
        self.assertEqual(rotated["samples"], [MISLED, MISLED, [11, 5, 2, 11]])
        self.assertEqual(short[-1]["sense"]["effort"], 1)
        self.assertEqual(json.loads(self.inspect(TRUST)[0]), rotated)

        self.chat("Rollback Pi")
        self.assertEqual(self.state.read_bytes(), saved)
        swapped, long = self.route([3, 2, 1, 4, 5], "Body swap 3 5", "Body find 箱")
        self.decision(swapped, [MISLED] * 2, hint=5, home=3)
        self.assertEqual(swapped["last"]["result"], "hit")
        self.assertEqual(rotated["last"]["result"], "miss")
        self.assertEqual(long[:len(short)], short)
        self.assertEqual(swapped["samples"], [MISLED, MISLED, [11, 5, 5, 11]])
        self.assertEqual(self.chat("Rollback Pi", "Body visit 3", "Body visit 2", TRUST)[-1], before[1])

    def test_two_searches_share_an_episode_and_replay_in_order(self):
        first, history = self.route([2, 6, 5, 4, 3, 1], *SETUP, *ROTATE, "Body find luna")
        # Keep the same clock and body. Neither a delivery nor a direct
        # walk should count as another outcome of the earlier search.
        during = self.chat("Body route 4 6 2", "Body finish", "Body visit 12",
                           "Body swap 6 1", SWAP, "Body visit 6", "Body visit 2",
                           "Body visit 12", TRUST)
        self.assertEqual(json.loads(during[-1]), first)
        second, frames = self.route([2, 6], SWAP, "Body do busca luna", prior_visits=10)
        self.decision(second, [MISLED], budget=1)
        self.assertEqual(second["samples"], [MISLED, CONFIRMED])
        self.assertEqual(frames[:len(history)], history)
        replay, trace = map(json.loads, self.inspect(TRUST, "Body trace"))
        self.assertEqual(replay, second)
        self.assertEqual(trace["frames"], frames)

    def test_one_remaining_visit_favors_success_over_lower_cost(self):
        self.train_two_misses()
        # With a full budget the nearby plan costs less. Under this
        # deadline it also leaves more probability on unvisited stations.
        self.chat(*(("Body visit 11", "Body visit 12") * 5))
        trust, _ = self.route([2, 6], *ROTATE, "Body find luna", prior_visits=10)
        self.decision(trust, [MISLED] * 2, budget=1)
        plan = trust["last"]
        self.assertGreater(plan["clue_cost"], plan["near_cost"])
        self.assertLess(plan["clue_misses"], plan["near_misses"])
        self.assertEqual(trust["samples"], [MISLED] * 3)
        self.assertIn("don't know", self.inspect("Body where luna")[0])
        self.inspect("Body find luna", "Body do busca luna", "Body verb find luna")
        self.assertEqual(json.loads(self.inspect(TRUST)[0]), trust)

    def test_exhaustion_without_a_decisive_contact_never_votes(self):
        # One stop is just enough to contradict the old location.
        self.chat(*SETUP, "Body episode 11 0 1", "Body visit 12",
                  *(("Body visit 11", "Body visit 12") * 5))
        untested, _ = self.route([2], SWAP, "Body find luna", prior_visits=11)
        self.assertEqual(untested["samples"], [])
        self.assertIsNone(untested["last"])
        resumed, _ = self.route([6], AWAY, "Body find luna")
        self.assertEqual(resumed["samples"], [CONFIRMED])

        # A real decision was taken, yet it reached neither the target
        # nor the clue. A failed search alone is not evidence against it.
        self.chat(AWAY, *REFRESH)
        self.chat(*(MISSES * 8), *(("Body visit 11", "Body visit 12") * 5))
        before = json.loads(self.inspect(TRUST)[0])
        self.assertEqual(before["total"], 8)
        self.assertEqual(before["hits"], 0)
        unknown, _ = self.route([2, 1], SWAP, "Body swap 6 4", "Body find luna", prior_visits=10)
        self.decision(unknown, before["samples"], budget=1)
        self.assertEqual(unknown["last"]["result"], "unresolved")
        self.assertEqual(unknown["samples"], before["samples"])
        self.assertIn("don't know", self.inspect("Body where luna")[0])


if __name__ == "__main__":
    unittest.main()
