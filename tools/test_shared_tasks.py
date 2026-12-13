"""Run learned language, search and numeric delivery plans in a managed profile."""
import json
from pathlib import Path
import sys
import unittest

from test_object_chat import ManagedChat, OBJECTS, STATIONS
from test_station_chat import LESSONS as WALKS
from test_trust_chat import CONFIRMED, MISLED, ROTATE, SETUP, SWAP, TRUST


CHAT = Path(sys.argv.pop(1)).resolve() if __name__ == "__main__" and len(sys.argv) > 1 else None
PACK = tuple(f"Example: pack {a} crates with {b} extras => {(a + b) * b}"
             for a, b in ((2, 3), (3, 4), (4, 2), (5, 3), (6, 4), (7, 2)))
ROUTE = "route 6 2 for pack @station crates with 1 extras"
TASK = f"busca luna | {ROUTE} | entrega"
SENSORS = (OBJECTS, STATIONS, TRUST, "Body trace")
REPORTS = (*SENSORS, "Body route trace")


@unittest.skipUnless(CHAT, "supply native chat")
class SharedTasks(ManagedChat):
    binary = CHAT

    def teach(self, *moves):
        # The numeric rule is learned in chat. Neither of the two inputs
        # used for delivery nor the query that triggers discovery is taught.
        replies = self.chat(*PACK, "pack 11 crates with 7 extras?",
                            "Teach language entrega => continue", *SETUP, *moves, "Checkpoint Pi")
        self.assertEqual(replies[len(PACK)], "126")
        self.assertIn("Pi checkpoint saved", replies[-1])

    def evidence(self):
        # The ordinary dialogue checkpoint records the answer for Why?.
        # No journal, rule, lesson, report or saved world may change.
        files, dirs = self.store.inventory()
        return dirs, {k: p.read_bytes() for k, p in files.items() if k != "pi_chat.state"}

    def unchanged(self, *commands):
        before = self.evidence()
        replies = self.chat(*commands)
        self.assertEqual(self.evidence(), before)
        return replies

    def reject(self, task):
        reply, = self.unchanged("Body act " + task)
        self.assertTrue(reply.startswith("Task stopped."), reply)
        self.assertIn("No changes made.", reply)

    def reject_both(self, task):
        preview, = self.unchanged("Body plan " + task)
        self.assertTrue(preview.startswith("Task stopped."), preview)
        self.reject(task)

    def test_contact_selects_the_count_and_preview_cannot_see_the_swap(self):
        self.teach()
        baseline = self.evidence()
        preview = self.unchanged("Body plan " + TASK, "Why?")
        self.assertTrue(preview[0].startswith("Plan only."), preview)
        self.assertIn("luna", preview[0])
        self.assertIn("after contact", preview[0])
        self.assertIn("@station", preview[0])
        # Same observations, different hidden contents. The first request
        # is issued on opening the route. Only entrega starts the second.
        for change, path, witness in ((ROTATE, [2, 6, 5, 4, 3, 1], MISLED),
                                      ((SWAP,), [2, 6], CONFIRMED)):
            with self.subTest(change=change):
                destination = path[-1]
                count = destination + 1
                self.chat(*change)
                self.assertEqual(self.unchanged("Body plan " + TASK, "Why?"), preview)
                reply, why, *reports = self.chat("Body act " + TASK, "Why?", *REPORTS)
                self.assertTrue(reply.startswith("Task complete."), reply)
                self.assertIn(f"station {destination}", reply)
                self.assertIn(f"2 of {count}", reply)
                self.assertIn("mark 3", why)
                self.assertIn(f"pack {destination} crates with 1 extras", why)
                self.assertIn("verified", why.lower())
                objects, stations, trust, trace, route = map(json.loads, reports)
                self.assertEqual([v["to"] for v in stations["visits"]], path)
                self.assertEqual(trust["samples"], [witness])
                tick, touched, mark = objects["observations"][-1]
                self.assertEqual((touched, mark), (destination, objects["names"]["luna"]))
                sense = trace["frames"][tick]["sense"]
                self.assertEqual((sense["contact"], sense["target"]), (1, destination))
                self.assertLess(tick, route["jobs"][0]["tick"])
                self.assertEqual((route["count"], route["request"], route["price"]), (count, 6, 2))
                self.assertEqual((len(route["jobs"]), route["remaining"], route["cargo"]),
                                 (2, count - 2, 12))
                self.assertEqual(self.unchanged(*REPORTS), reports)

                # Roll back the contact history together with the physical
                # scene and run the individual actions from the same start.
                self.chat("Rollback Pi")
                self.assertEqual(self.evidence(), baseline)
                explicit = self.chat(*change, "Body do busca luna", f"Body route {count} 6 2",
                                     "Body continue", *REPORTS)
                self.assertEqual(explicit[-len(REPORTS):], reports)
                self.chat("Rollback Pi")
                self.assertEqual(self.evidence(), baseline)

    def test_late_failure_discards_search_feedback_and_opened_route(self):
        self.teach(*ROTATE, "Teach language doble => continue continue")
        # An unknown station must not mask a known invalid literal.
        self.reject_both("busca luna | route 6 2 for pack @station crates with 1000001 extras")
        # Finding the target at 1 gives two jobs. After the first job only
        # one remains, so trying two more must discard even the search.
        self.reject(f"busca luna | {ROUTE} | doble")
        self.assertEqual(json.loads(self.inspect(TRUST)[0])["samples"], [])
        self.assertTrue(self.chat("Body act " + TASK)[0].startswith("Task complete."))

    def test_a_corrected_observation_invalidates_the_cached_program(self):
        self.teach(SWAP)
        self.assertIn("Plan only.", self.unchanged("Body plan " + TASK)[0])
        cache = self.state.parent / "cognition.txt"
        old = cache.read_bytes()
        self.chat("Example: pack 2 crates with 3 extras => 99")
        self.assertEqual(cache.read_bytes(), old)
        self.assertIn("need a verified program", self.unchanged("Body plan " + TASK)[0])
        self.reject(TASK)
        self.chat("Rollback Pi")
        reply, route = self.chat("Body act " + TASK, "Body route trace")
        self.assertIn("2 of 7", reply)
        self.assertEqual(json.loads(route)["remaining"], 5)

    def test_measured_walking_energy_becomes_a_rule_for_future_deliveries(self):
        visits = [f"Body visit {s}" for s in (4, 10, 12, 9, 8, 5, 1, 7)]
        self.chat("Body episode 2 0 1", *visits, "Body record energy")
        journal = self.state.parent / "demonstrations.txt"
        examples = journal.read_bytes()
        self.assertEqual(examples.count(b"answer|walk from "), len(visits))
        self.assertNotIn(b"walk from 2 to 6|", examples)
        self.assertEqual(self.chat("walk from 2 to 7?"), ["10"])
        self.chat("Teach language entrega => continue", *SETUP, SWAP)
        # A program returning zero jobs is ineligible, even if evaluating
        # it required a search. No trial or contact may survive that error.
        self.reject("busca luna | route 6 2 for walk from @station to @station")
        task = "busca luna | route 6 2 for walk from @visits to @station | entrega"
        self.assertIn("after contact", self.unchanged("Body plan " + task)[0])
        reply, why, *reports = self.chat("Body act " + task, "Why?", *REPORTS)
        self.assertTrue(reply.startswith("Task complete."), reply)
        self.assertIn("walk from 2 to 6", why)
        # The two visits end at station 6. The second walk is exactly the
        # held-out pair. Check its actual energy apart from lifting and rest.
        _, stations, _, trace, route = map(json.loads, reports)
        first, second = stations["visits"]
        self.assertEqual((first["to"], second["to"]), (2, 6))
        frames = trace["frames"]
        spent = sum(frames[i - 1]["sense"]["energy"] - frames[i]["sense"]["energy"]
                    for i in range(first["tick"] + 1, second["tick"] + 1)
                    if frames[i]["sense"]["event"] == "walked")
        self.assertEqual(spent, 8)
        self.assertEqual((route["count"], route["remaining"]), (spent, spent - 2))
        self.assertEqual(journal.read_bytes(), examples)
        self.assertEqual(self.unchanged(*REPORTS), reports)

    def test_study_drives_a_translated_delivery_without_a_numeric_prompt(self):
        self.chat("Teach language entrega => continue", "Body episode 4 0 1",
                  "Body call luna", "Body study 6", "Checkpoint Pi")
        # No ordinary question or manual export between the study and
        # execution. The program takes one argument from the last contact.
        task = "route 6 2 for walk from 6 to @station | entrega"
        journal = self.state.parent / "demonstrations.txt"
        examples = journal.read_bytes()
        self.assertNotIn(b"walk from 2 to 6|", examples)
        self.assertIn("job 1 of 8", self.unchanged("Body plan " + task)[0])
        reply, why, route = self.chat("Body act " + task, "Why?", "Body route trace")
        self.assertIn("2 of 8", reply)
        self.assertIn("walk from 2 to 6", why)
        self.assertEqual(json.loads(route)["remaining"], 6)
        self.assertEqual(journal.read_bytes(), examples)
        self.chat("Rollback Pi", "Example: walk from 2 to 5 => 99")
        self.assertFalse(json.loads(self.unchanged("Body study trace")[0])["verified"])
        self.reject(task)

    def test_overshoot_and_ninth_clause_leave_the_walk_unstarted(self):
        self.chat("Body episode 4 0 1", *WALKS, "Body episode 9 0 1",
                  "Teach language avanza => sava nera")
        # From 9, right two is legal once but the second move would end at 13.
        self.reject("avanza | sava nera")
        # All nine moves would fit. Reject only the excessive sequence.
        cycle = " | ".join(["avanza", "miro nera"] * 4)
        self.reject(cycle + " | avanza")
        reply, stations = self.chat("Body act " + cycle, STATIONS)
        self.assertTrue(reply.startswith("Task complete."), reply)
        self.assertEqual([v["to"] for v in json.loads(stations)["visits"]], [11, 9] * 4)

    def test_preview_counts_reserved_jobs_across_all_four_contracts(self):
        self.teach()
        commands = ("Body route 12 6 2", "Body finish", "Body route trace") * 4
        for report in self.chat(*commands)[2::3]:
            route = json.loads(report)
            self.assertEqual((len(route["jobs"]), route["remaining"]), (12, 0))
        self.reject_both("route 6 2 for pack 11 crates with 1 extras")

    def test_at_twelve_visits_search_can_only_confirm_the_current_contact(self):
        self.teach("Body call sol", *(("Body visit 11", "Body visit 12") * 6))
        stations, objects = map(json.loads, self.inspect(STATIONS, OBJECTS))
        self.assertEqual((len(stations["visits"]), stations["at"]), (12, 12))
        self.assertEqual(objects["observations"][-1][2], objects["names"]["sol"])
        self.reject_both("busca luna")
        plan, result = self.unchanged("Body plan busca sol", "Body act busca sol")
        self.assertTrue(plan.startswith("Plan only."), plan)
        self.assertTrue(result.startswith("Task complete."), result)
        self.assertIn("station 12", result)

    def test_last_walk_can_supply_the_search_contact(self):
        self.chat("Body episode 4 0 1", *WALKS, *SETUP,
                  *(("Body visit 11", "Body visit 12") * 5), "Body visit 4")
        task = "miro nera | busca luna"
        plan, = self.unchanged("Body plan " + task)
        self.assertIn("last stop", plan)
        result, trace = self.chat("Body act " + task, STATIONS)
        self.assertTrue(result.startswith("Task complete."), result)
        self.assertEqual(len(json.loads(trace)["visits"]), 12)
        self.assertIn("already touching luna", result)

    def test_preview_reserves_the_last_visit_for_a_distinct_mark(self):
        self.chat("Body episode 4 0 1", *WALKS, *SETUP,
                  *(("Body visit 11", "Body visit 12") * 5), "Body visit 4", "Body call sol")
        self.reject_both("busca luna | sava nera")
        self.reject_both("busca luna | busca sol")
        # Rechecking the same mark after the search needs no further visit.
        task = "busca luna | busca luna"
        self.assertIn("keep contact", self.unchanged("Body plan " + task)[0])
        result, stations = self.chat("Body act " + task, STATIONS)
        self.assertIn("Task complete.", result)
        self.assertEqual(len(json.loads(stations)["visits"]), 12)

    def test_exhausted_search_keeps_real_contacts_but_never_starts_delivery(self):
        self.teach(*ROTATE, *(("Body visit 11", "Body visit 12") * 5))
        reply, *reports = self.chat("Body act " + TASK, *SENSORS)
        self.assertTrue(reply.startswith("Search incomplete."), reply)
        self.assertNotIn("No changes made.", reply)
        objects, stations, trust, _ = map(json.loads, reports)
        self.assertEqual(len(stations["visits"]), 12)
        self.assertEqual([obs[1] for obs in objects["observations"][-2:]], [2, 6])
        self.assertEqual(trust["samples"], [MISLED])
        saved = self.state.read_bytes()
        self.assertEqual(self.inspect(*SENSORS), reports)
        direct = self.chat("Rollback Pi", "Body do busca luna", *SENSORS)
        self.assertEqual(direct[-len(SENSORS):], reports)
        self.assertEqual(self.state.read_bytes(), saved)


if __name__ == "__main__":
    unittest.main()
