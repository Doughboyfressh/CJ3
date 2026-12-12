"""Native chat investigations on fresh profiles. Pass the compiled chat path."""
import json
from pathlib import Path
import sys
import tempfile
import unittest

from benchmark_costs import invoke


CHAT = Path(sys.argv.pop(1)).resolve()


class ProbeGames(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root = Path(work.name)
        self.profile = self.root / ".pi-profile"
        self.profile.mkdir()
        (self.profile / "active").write_text("1\n")

    def play(self, *turns):
        return invoke(self.root, CHAT, turns=turns)[0].splitlines()[:-1]

    def test_orchard_triggers_research_and_adapts_second_question(self):
        policy = self.profile / "probe_search.state"
        self.assertFalse(policy.exists())
        for color, feature, weeks in [(0, "stripe", [32, 35, 37]), (1, "seed", [39, 40, 42])]:
            for reading, week in enumerate(weeks):
                with self.subTest(color=color, reading=reading):
                    replies = self.play("Investigate orchard", f"Probe result {color}",
                                        f"Probe result {reading}", "Why?")
                    self.assertIn("Read fruit color", replies[0])
                    self.assertIn(f"Read {feature} count", replies[1])
                    self.assertEqual(replies[2], f"Harvest week {week}.")
                    self.assertIn(f"{feature} count = {reading}", replies[-1])
                    self.assertIn("Plan resolves 6 of 6", replies[-1])
                    self.assertTrue(policy.exists())

    def test_freight_stops_on_consensus_and_does_not_reuse_evidence(self):
        replies = self.play("Investigate freight", "Probe result 5", "Why?", "Probe result 8")
        self.assertIn("Read carrier code", replies[0])
        self.assertEqual(replies[1], "Depot 11.")
        self.assertIn("Remaining rows [0,1]", replies[2])
        self.assertIn("Start an investigation", replies[3])
        replies = self.play("Investigate freight", "Probe result 8", "Probe result 3")
        self.assertIn("Read zone code", replies[1])
        self.assertEqual(replies[2], "Depot 13.")

    def test_unknown_reading_or_uncertain_leaf_never_guesses(self):
        start = 'Investigate {"budget":1, "targets":[1, 2, 3], "rows":[[0],[0],[1]]}'
        for n in (0, 7):
            replies = self.play(start, "Probe result -1", f"Probe result {n}", "Probe result 1")
            self.assertIn("Read column 1", replies[0])
            self.assertIn("Give a reading", replies[1])
            self.assertTrue(replies[2].startswith("Unknown."))
            self.assertIn("Start an investigation", replies[3])
        self.assertEqual(self.play(start, "Probe result 1")[1], "Target 3.")
        self.assertIn("Start an investigation", self.play(start, "Cancel investigation", "Probe result 1")[2])
        self.assertIn("Start an investigation", self.play(start, "Investigate {", "Probe result 1")[2])
        self.play(start)
        self.assertIn("Start an investigation", self.play("Probe result 1")[0])

    def test_new_request_or_rollback_discards_old_plan(self):
        for command in ("Investigate bananas", "Rollback probe search"):
            with self.subTest(command=command):
                turns = self.play("Investigate orchard", command, "Probe result 0")
                self.assertIn("Read fruit color", turns[0])
                self.assertIn("Start an investigation", turns[-1])

    def test_strict_json_subset_before_planning(self):
        good = json.dumps(dict(rows=[[1000000]], targets=[0], budget=3))
        self.assertEqual(self.play("Investigate " + good), ["Target 0."])
        bad = [good.replace("1000000", x) for x in
               ('"1', "01", "1 2", "1000001", "[]", "[1]", "-1", "true", "0.1", "1,")]
        bad += [good[:-1], good + "{}", good.replace('"rows"', '"budget"'),
                good.replace("[0]", "[0,1]"), good.replace("3}", "4}"),
                good.replace("[0]", "[" * 1000 + "]" * 1000), "{" + "1" * 4100 + "}"]
        replies = self.play(*("Investigate " + payload for payload in bad))
        self.assertEqual(len(replies), len(bad))
        for reply in replies:
            self.assertIn("JSON object", reply)
        self.assertFalse((self.profile / "probe_search.state").exists())


if __name__ == "__main__":
    unittest.main()
