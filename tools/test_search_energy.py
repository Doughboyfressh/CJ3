"""Check search prices from public sensor deltas and replay old choices."""
import json
from pathlib import Path
import sys
import unittest

from test_object_chat import ManagedChat, OBJECTS, STATIONS
from test_terrain_replay import TERRAIN, TRACE, stride
from test_trust_chat import CONFIRMED, ELSEWHERE, MISLED, MISSES, ROTATE, SETUP, SWAP, TRUST
from test_trust_history import journal
from test_trust_transfer import oracle


CHAT = Path(sys.argv.pop(1)).resolve() if __name__ == "__main__" and len(sys.argv) > 1 else None
TRACES = (TRUST, STATIONS, OBJECTS, TERRAIN, TRACE)

# Captured on 506b45d using SETUP, MISSES, ridge 0, ROTATE, Body find luna.
# Repricing this distance plan on the ridge would change its first choice.
LEGACY = """rack 8 3 11 6 1 9 4 12 5 2 10 7 0 3 11 6 1 9 0 0 0 0 0 7 0 0 0 0 0 0 0 0 0 0 0 0
noun luna 3
action busca luna
trust 1
case 3 6 6 8
touch 23 12 7
swap 2 6
swap 6 1
plan find luna
touch 41 2 9
touch 52 6 8
touch 60 5 1
touch 68 4 6
touch 76 3 11
touch 85 1 3
now episode 12 0 1 2 25 -1 1 2 0 0 0 0 / terrain ridge 0 route hunt 1 10 0 hunt 2 4 0 hunt 1 1 0 hunt 1 1 0 hunt 1 1 0 hunt 1 2 0 end"""


def price(path, at, terrain, rates):
    """Use the public map for labels and observed prices for all edges."""
    costs = []
    for stop in path:
        step = 1 if stop > at else -1
        cost = 0
        for x in range(at, stop, step):
            label, _ = stride(terrain, 0, x, x + step)
            if label not in rates:
                return None
            cost += rates[label]
        costs.append(cost)
        at = stop
    return costs


def energy_oracle(samples, checked, n, terrain, rates, handling):
    """Simulate both routes separately for every possible target location."""
    at, hint = checked[-1], 6
    result = oracle(samples, at, hint, checked, 12 - n)
    walks = {k: price(result[k + "_path"], at, terrain, rates) for k in ("clue", "near")}
    if handling is None or None in walks.values():
        return dict(result, basis="distance")
    result["basis"] = "energy"
    targets = set(range(1, 13)) - set(checked)
    hits = result["hits"]
    clue_weight = (2 * hits + 1) * (len(targets) - 1) or 1
    other_weight = 2 * (len(samples) - hits) + 1
    for key, legs in walks.items():
        result[key + "_walk"] = legs
        cost = 0
        for target in targets:
            weight = clue_weight if target == hint else other_weight
            for stop, walk in zip(result[key + "_path"], legs):
                cost += weight * (handling + walk)
                if stop == target:
                    break
        result[key + "_cost"] = cost
    clue = result["clue_misses"], result["clue_cost"]
    near = result["near_misses"], result["near_cost"]
    result["clue"] = int(not samples or clue <= near)
    return result


@unittest.skipUnless(CHAT, "supply native chat")
class SearchEnergy(ManagedChat):
    binary = CHAT

    def check_search(self, command, prior, outcome, terrain, pack, stops, n=1, checked=(12, 2)):
        reply, why, *reports = self.chat(command, "Why?", *TRACES)
        self.assertEqual(self.inspect(*TRACES), reports)
        trust, stations, objects, model, trace = map(json.loads, reports)
        self.assertEqual(trust["samples"], prior + [outcome])
        last = trust["last"]
        self.assertEqual((last["witness"], last["checked"]), (outcome, list(checked)))
        visits = stations["visits"]
        frames = trace["frames"]
        previous = n - (len(checked) - 1)
        self.assertEqual([v["to"] for v in visits[previous:]], stops, reply)
        self.assertEqual((model["terrain"], model["pack"]), (terrain, pack))
        self.assertEqual((last["terrain"], last["pack"], last["visits"]), (terrain, pack, n))
        rates, handling = {}, None
        # Rebuild the price table from completed visits through the decision.
        # A later leg may discover a cheaper rate or an entirely new surface.
        start = objects["observations"][0][0]
        for visit in visits[:n]:
            handling = 0
            for tick in range(start + 1, visit["tick"] + 1):
                before, after = frames[tick - 1]["sense"], frames[tick]["sense"]
                delta = before["energy"] - after["energy"]
                if before["x"] != after["x"]:
                    self.assertEqual(rates.setdefault(after["surface"], delta), delta)
                elif after["event"] in ("touched", "gripped", "lifted"):
                    handling += delta
            start = visit["tick"]
        self.assertEqual((last["rates"], last["handling"]), (rates, handling))
        expected = energy_oracle(prior, checked, n, terrain, rates, handling)
        self.assertEqual({k: last[k] for k in expected}, expected)
        if expected["basis"] == "energy":
            for key in ("clue_cost", "near_cost"):
                self.assertIn(str(expected[key]), why)
            # Check each actual leg against the route priced before moving.
            chosen = "clue" if expected["clue"] else "near"
            for i, visit in enumerate(visits[n:]):
                self.assertEqual(visit["to"], expected[chosen + "_path"][i])
                spent = sum(frames[j - 1]["sense"]["energy"] - frames[j]["sense"]["energy"]
                            for j in range(start + 1, visit["tick"] + 1)
                            if frames[j]["sense"]["event"] == "walked")
                self.assertEqual(spent, expected[chosen + "_walk"][i])
                start = visit["tick"]
        else:
            self.assertNotIn("near_walk", last)
            self.assertNotIn("clue_walk", last)
            self.assertIn("distance", why)
        return last, frames

    def test_only_the_map_changes_the_choice_and_checkpoint_restores_it(self):
        self.chat(*SETUP, *MISSES, "Checkpoint Pi")
        saved = self.state.read_bytes()
        for terrain, stops, outcome in (("plain", [2, 6, 5, 4, 3, 1], MISLED),
                                        ("ridge", [2, 1], ELSEWHERE)):
            self.chat(f"Body terrain {terrain} 0", *ROTATE)
            self.assertEqual(json.loads(self.inspect(TERRAIN)[0])["costs"], {})
            last, _ = self.check_search("Body find luna", [MISLED], outcome, terrain, 0, stops)
            self.assertEqual((last["basis"], last["handling"]), ("energy", 17))
            self.assertIn(b"\nenergy find luna\n", self.state.read_bytes())
            self.chat("Rollback Pi")
            self.assertEqual(self.state.read_bytes(), saved)

        # No terrain means the original distance policy, even after restart.
        self.chat(*ROTATE, "Body find luna")
        self.assertIn(b"\nplan find luna\n", self.state.read_bytes())
        trust, stations = map(json.loads, self.inspect(TRUST, STATIONS))
        old = oracle([MISLED], 2, 6, [12, 2], 11)
        self.assertEqual({k: trust["last"][k] for k in old}, old)
        self.assertEqual([v["to"] for v in stations["visits"]], [2, 6, 5, 4, 3, 1])

    def test_first_clue_takes_priority_even_with_higher_measured_cost(self):
        self.chat(*SETUP, "Body episode 12 1 3", "Body terrain rough 3", *ROTATE)
        last, _ = self.check_search("Body do busca luna", [], MISLED, "rough", 3, [2, 6, 5, 4, 3, 1])
        self.assertEqual((last["handling"], last["clue"], last["steps"]), (7, 1, 0))
        self.assertGreater(last["clue_cost"], last["near_cost"])
        self.assertIn(b"\nenergy do busca luna\n", self.state.read_bytes())

    def test_partial_or_absent_rates_cannot_be_filled_by_the_search_itself(self):
        self.chat(*SETUP, SWAP, "Body visit 2", "Body episode 3 0 1", "Body terrain rough 1",
                  "Checkpoint Pi")
        cold, _ = self.check_search("Body find luna", [], CONFIRMED, "rough", 1, [6], n=0, checked=(3,))
        self.assertEqual((cold["rates"], cold["handling"]), ({}, None))
        self.chat("Rollback Pi", *(("Body visit 2", "Body visit 3") * 5), "Body visit 2")
        # One visit remains. The nearby leg is priced, the clue leg is not.
        last, _ = self.check_search("Body find luna", [], CONFIRMED, "rough", 1, [6], n=11, checked=(2,))
        self.assertEqual((last["rates"], last["basis"]), ({"level": 3}, "distance"))
        self.assertEqual(json.loads(self.inspect(TERRAIN)[0])["costs"], {"level": 3, "rough": 5})

    def test_legacy_ridge_plan_and_new_energy_plan_share_a_replay(self):
        self.state.write_bytes(journal(LEGACY))
        before, stations, trace = map(json.loads, self.inspect(TRUST, STATIONS, TRACE))
        self.assertEqual([v["to"] for v in stations["visits"]], [2, 6, 5, 4, 3, 1])
        old = oracle([MISLED], 2, 6, [12, 2], 11)
        self.assertEqual({k: before["last"][k] for k in old}, old)
        # A valid checksum cannot rescue movements inconsistent with the policy.
        self.state.write_bytes(journal(LEGACY.replace("plan find", "energy find")))
        self.assertIn("could not verify", self.inspect(TRUST)[0])
        self.state.write_bytes(journal(LEGACY))
        self.chat("Body visit 12", "Body swap 6 1", SWAP, "Body visit 6", "Body visit 2",
                  "Body visit 12", *ROTATE)
        last, frames = self.check_search("Body do busca luna", [MISLED] * 2, MISLED,
                                         "ridge", 0, [2, 6], n=11)
        self.assertEqual(frames[:len(trace["frames"])], trace["frames"])
        self.assertLess(last["clue_misses"], last["near_misses"])
        self.assertGreater(last["clue_cost"], last["near_cost"])
        saved = self.state.read_bytes()
        self.assertIn(b"\nplan find luna\n", saved)
        self.assertIn(b"\nenergy do busca luna\n", saved)


if __name__ == "__main__":
    unittest.main()
