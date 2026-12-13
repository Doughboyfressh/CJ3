"""Let verified predictions guide visits, with observed energy as a hard limit."""
from pathlib import Path
import json
import sys
import unittest

from test_object_chat import ManagedChat, OBJECTS, STATIONS

CHAT = Path(sys.argv.pop(1)).resolve() if __name__ == "__main__" and len(sys.argv) > 1 else None
PATH = (4, 6, 3, 7, 1, 8, 2)
WALKS = tuple(f"Body visit {n}" for n in PATH[1:])


@unittest.skipUnless(CHAT, "supply native chat")
class WalkBudget(ManagedChat):
    binary = CHAT

    def learn(self):
        self.chat("Body episode 4 0 1", "Body call luna", *WALKS, "Body record energy")
        self.assertEqual(self.chat("walk from 2 to 9?"), ["14"])

    def test_learned_cost_guides_a_new_walk_across_restart(self):
        self.learn()
        self.chat("Checkpoint Pi")
        before = self.state.read_bytes()
        for budget in ("13", "0", "014", "-1", "100"):
            self.assertIn("No changes made.", self.inspect(f"Body visit 9 within {budget}")[0])
        reply, why, objects, travel, trace = self.chat(
            "Body visit 9 within 14", "Why?", OBJECTS, STATIONS, "Body trace")
        self.assertIn("Spent 14 of 14", reply)
        self.assertIn("verified", why)
        self.assertEqual(json.loads(objects)["observations"][-1][1], 9)
        stops = json.loads(travel)["visits"]
        frames = json.loads(trace)["frames"]
        cost = sum(frames[i - 1]["sense"]["energy"] - frames[i]["sense"]["energy"]
                   for i in range(stops[-2]["tick"] + 1, stops[-1]["tick"] + 1)
                   if frames[i]["sense"]["x"] != frames[i-1]["sense"]["x"])
        self.assertEqual(cost, 14)
        self.assertEqual(self.inspect(OBJECTS, STATIONS, "Body trace"), [objects, travel, trace])
        self.assertIn("Spent 14 of 14", self.chat("Body visit 2 within 14")[0])
        self.chat("Rollback Pi")
        self.assertEqual(self.state.read_bytes(), before)
        self.assertEqual(self.chat("Body visit 9", OBJECTS, STATIONS, "Body trace")[1:],
                         [objects, travel, trace])

    def test_no_implicit_learning_or_unsound_low_estimate(self):
        self.chat("Body episode 1 0 1")
        command = "Body visit 9 within 8"
        self.assertIn("verified", self.inspect(command)[0])
        self.assertFalse(self.state.with_name("demonstrations.txt").exists())
        # A consistent user-taught model can still underestimate this body.
        self.chat(*(f"Example: walk from {min(a,b)} to {max(a,b)} => {abs(a-b)*min(a,b)}"
                    for a, b in zip(PATH, PATH[1:])))
        self.assertEqual(self.chat("walk from 1 to 9?"), ["8"])
        self.assertIn("simulated steps", self.inspect(command)[0])
        self.assertIn("Spent 16 of 16", self.chat("Body visit 9 within 16")[0])

    def test_correction_withdraws_permission(self):
        self.learn()
        self.chat("Example: walk from 4 to 6 => 20")
        self.assertIn("No changes made.", self.inspect("Body visit 9 within 14")[0])

    def test_budget_preserves_direction_for_a_user_taught_rule(self):
        self.chat("Body episode 9 0 1",
                  *(f"Example: walk from {min(a,b)} to {max(a,b)} => {min(a,b)+2*max(a,b)}"
                    for a, b in zip(PATH, PATH[1:])))
        self.assertEqual(self.chat("walk from 1 to 9?", "walk from 9 to 1?"), ["19", "11"])
        self.assertIn("simulated steps", self.inspect("Body visit 1 within 15")[0])
        reply, why = self.chat("Body visit 1 within 16", "Why?")
        self.assertIn("Predicted 11 walking energy units. Spent 16 of 16", reply)
        self.assertIn("from 9 to 1", why)
        self.assertIn("prediction of 19", self.inspect("Body visit 9 within 16")[0])


if __name__ == "__main__":
    unittest.main()
