"""Run learned language, search and numeric delivery plans in a managed profile."""
import json
from pathlib import Path
import subprocess
import sys
import unittest

import sequence_lessons as seq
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

    def teach_charge(self, *moves):
        self.chat(*seq.examples(seq.WEIGH, seq.SOURCES, seq.weight), seq.WEIGH.format(a=5, b=4),
                  *seq.examples("charge {a} beams with {b} struts", [(i, i) for i in range(1, 6)],
                                lambda a, b: seq.weight(a, b) - 7), "charge 1 beams with 0 struts",
                  *SETUP, *ROTATE, *moves)

    def teach_rival(self):
        # Both explanations agree on every charge lesson. At (1, 0)
        # they require 3 and 10 jobs, each individually legal.
        self.chat(*seq.examples("score {a} beams with {b} struts", seq.SOURCES,
                                lambda a, b: seq.weight(a, b) + 7 * (a - b)),
                  "score 5 beams with 4 struts", "Checkpoint Pi")

    def test_disputed_count_stops_a_search_before_it_can_spend_the_last_visits(self):
        # The search will stop before reaching the route, but this count
        # is knowable without finding the crate.
        goal = "charge 1 beams with 0 struts"
        task = "busca luna | route 6 2 for " + goal
        self.teach_charge(*(("Body visit 11", "Body visit 12") * 5))
        self.assertIn("job 1 of 3", self.unchanged("Body plan " + task)[0])
        self.teach_rival()
        # A saved forecast may weigh both branches. Even a recommendation
        # for the same inputs cannot supply a delivery count.
        before = self.evidence()
        with self.store.session():
            forecast = subprocess.check_output(
                [self.binary], cwd=self.root, encoding="utf-8", timeout=60,
                input="Compare futures: charge 1 beams with 0 to 0 struts | 1 step | budget 0 | maximize\n")
        self.assertIn("Final 3 to 10.", forecast)
        self.assertEqual(self.evidence(), before)
        preview, why, action, reason = self.unchanged(
            "Body plan " + task, "Why?", "Body act " + task, "Why?")
        self.assertEqual((action, reason), (preview, why))
        self.assertIn("Task stopped.", preview)
        self.assertIn(goal, why)
        self.assertIn("single", why)
        self.assertEqual(json.loads(self.inspect(TRUST)[0])["samples"], [])

        self.chat("Example: charge 0 beams with 1 struts => 1")
        plan, proof = self.unchanged("Body plan " + task, "Why?")
        self.assertIn("job 1 of 3", plan)
        self.assertIn(f"'{goal}' gave 3 jobs", proof)
        result, trust = self.chat("Body act " + task, TRUST)
        self.assertIn("Search incomplete.", result)
        self.assertEqual(json.loads(trust)["samples"], [MISLED])
        self.chat("Rollback Pi")
        self.reject_both(task)

    def test_disputed_contact_count_does_not_reveal_a_discarded_search(self):
        self.teach_charge()
        self.teach_rival()
        query = "charge @station beams with 0 struts"
        task = "busca luna | route 6 2 for " + query
        preview, refused, why = self.unchanged("Body plan " + task, "Body act " + task, "Why?")
        # No positive station agrees with both rules at zero struts.
        self.assertTrue(preview.startswith("Task stopped."), preview)
        self.assertEqual(preview, refused)
        self.assertIn("after contact", preview)
        self.assertIn("No changes made.", refused)
        for message in (refused, why):
            self.assertIn(query, message)
            self.assertNotIn("charge 1 beams", message)
        self.chat("Example: charge 0 beams with 1 struts => 1")
        done, proof, trust = self.chat("Body act " + task, "Why?", TRUST)
        self.assertIn("1 of 3", done)
        self.assertIn("'charge 1 beams with 0 struts' gave 3 jobs", proof)
        self.assertEqual(json.loads(trust)["samples"], [MISLED])

    def test_contact_slot_cannot_bypass_a_disputed_last_stop(self):
        self.teach_charge(*(("Body visit 11", "Body visit 12") * 5), "Body visit 11")
        self.teach_rival()
        prefix = "busca luna | route 6 2 for charge "
        # A successful search must end on visit 12 at station 2. The
        # equivalent literal and placeholder requests must both stop.
        for a in ("2", "@station", "12", "@visits"):
            self.reject_both(prefix + a + " beams with 0 struts")
        self.assertEqual(json.loads(self.inspect(STATIONS)[0])["at"], 11)
        self.chat("Example: charge 0 beams with 1 struts => 1")
        task = prefix + "@station beams with 0 struts"
        self.assertIn("Plan only.", self.unchanged("Body plan " + task)[0])
        self.assertIn("Search incomplete.", self.chat("Body act " + task)[0])

    def test_measured_walking_energy_becomes_a_rule_for_future_deliveries(self):
        visits = [f"Body visit {s}" for s in (4, 10, 12, 9, 8, 5, 1, 7)]
        self.chat("Body episode 2 0 1", *visits, "Body record energy")
        journal = self.state.parent / "demonstrations.txt"
        examples = journal.read_bytes()
        self.assertEqual(examples.count(b"answer|walk from "), len(visits))
        self.assertNotIn(b"walk from 2 to 6|", examples)
        self.assertEqual(self.chat("walk from 2 to 7?"), ["10"])
        self.chat("Teach language entrega => continue", *SETUP, SWAP)
        self.reject_both("busca luna | route 6 2 for walk from @station to @station")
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

    def test_identical_walk_slots_cannot_spend_visits_waiting_for_contact(self):
        self.chat(*SETUP, "Body terrain ridge 1", *ROTATE, *(("Body visit 11", "Body visit 12") * 5))
        for slot in ("@station", "@visits"):
            self.reject_both(f"busca luna | route 6 2 for walk from {slot} to {slot}")

    def test_last_search_visit_constrains_both_contact_slots(self):
        self.chat(*SETUP, "Body terrain ridge 1", *ROTATE,
                  *(("Body visit 11", "Body visit 12") * 5), "Body visit 11")
        prefix = "busca luna | route 6 2 for walk from "
        # Visit 12 would check the remembered location, station 2.
        # A successful search cannot supply any other pair of inputs.
        for question in ("12 to 12", "@visits to 12", "@station to 2",
                         "@station to @visits"):
            with self.subTest(question=question):
                self.reject_both(prefix + question)
        before = json.loads(self.inspect(STATIONS)[0])
        self.assertEqual((before["at"], len(before["visits"])), (11, 11))
        # A feasible suffix may still follow an unsuccessful search.
        task = prefix + "@visits to 11"
        self.assertIn("Plan only.", self.unchanged("Body plan " + task)[0])
        result, trace = self.chat("Body act " + task, STATIONS)
        self.assertIn("Search incomplete.", result)
        self.assertEqual(json.loads(trace)["visits"][-1]["to"], 2)

    def test_search_must_leave_a_reachable_walk_and_a_valid_delivery(self):
        self.chat("Body episode 4 0 1", *WALKS, *SETUP, "Body terrain plain 0",
                  "Teach language entrega => continue",
                  *(("Body visit 11", "Body visit 12") * 5))
        # With only two visits left, the walk must start at the first
        # search stop. Going left two from station 2 is impossible.
        self.reject_both("busca luna | miro nera")
        prefix = "busca luna | sava nera | route 6 2 for walk from "
        for question in ("@visits to 12", "@station to 4"):
            self.reject_both(prefix + question)
        task = prefix + "@station to 6"
        # Four jobs cannot be finished by starting one and doing one more.
        self.reject_both(task + " | entrega | busca luna")
        self.assertIn("Plan only.", self.unchanged("Body plan " + task)[0])
        done, trace = self.chat("Body act " + task, STATIONS)
        self.assertIn("1 of 4", done)
        self.assertEqual([v["to"] for v in json.loads(trace)["visits"][-2:]], [2, 4])

    def test_search_cannot_make_four_three_station_walks_fit(self):
        self.chat("Body episode 4 0 1", *WALKS, *SETUP, *ROTATE)
        self.reject_both("busca luna" + " | sava tala" * 4)
        self.assertIn("Plan only.", self.unchanged("Body plan busca luna" + " | sava tala" * 3)[0])

    def test_missing_rate_cannot_hide_too_many_jobs_after_search(self):
        self.chat(*SETUP, "Body terrain rough 0", *ROTATE,
                  *(("Body visit 11", "Body visit 12") * 5), "Body visit 11",
                  "Teach language tres => continue continue continue")
        # Only station 2 can be checked on visit 12. Two level steps cost
        # four in total. The unmeasured rough step adds at least one.
        # The final search needs a completed route, so four jobs cannot fit.
        for start in ("@station", "2"):
            task = f"busca luna | route 6 2 for walk from {start} to 5"
            with self.subTest(start=start):
                self.reject_both(task + " | tres | busca luna")
                self.assertIn("Plan only.", self.unchanged("Body plan " + task + " | tres")[0])

    def test_walk_can_defer_a_rate_but_cannot_erase_the_minimum(self):
        self.chat("Body episode 4 0 1", *WALKS, "Body episode 4 0 1", "Body terrain plain 0",
                  "Teach language doble => continue continue",
                  "Teach language tres => continue continue continue")
        task = "sava nera | route 6 2 for walk from 4 to 6"
        # Both level steps have yet to be measured. Even the lowest
        # possible count would still leave one job after opening the route.
        self.reject_both(task + " | sava nera")
        # Both steps have the same integer rate, so three is impossible.
        self.reject_both(task + " | doble | sava nera")
        self.assertIn("Plan only.", self.unchanged("Body plan " + task + " | tres | sava nera")[0])
        self.assertIn("Plan only.", self.unchanged("Body plan " + task)[0])
        self.assertIn("1 of 4", self.chat("Body act " + task)[0])

    def test_last_search_visit_cannot_supply_a_rate_it_never_crosses(self):
        # Luna was last seen at 10. Even if the search succeeds, the
        # final leg from 11 to 10 cannot measure a rough step.
        self.chat("Body episode 10 0 1", "Body call luna", "Body visit 6", "Body find luna",
                  "Body verb busca luna", "Body episode 1 0 1", "Checkpoint Pi")
        prefix = "busca luna | route 6 2 for walk from "
        for change in ((), ("Body swap 10 6",)):
            self.chat("Rollback Pi", *change, "Body episode 12 0 1", "Body terrain rough 1",
                      *(("Body visit 11", "Body visit 12") * 5), "Body visit 11")
            self.reject_both(prefix + "5 to 6")
            self.reject_both(prefix + "@station to 8")
            self.assertIn("Plan only.", self.unchanged("Body plan " + prefix + "@station to 11")[0])
        # A feasible request can still spend the visit and learn the
        # remembered location is stale. It must keep that observation.
        reply, trace = self.chat("Body act " + prefix + "@station to 11", STATIONS)
        self.assertIn("Search incomplete.", reply)
        self.assertEqual(json.loads(trace)["at"], 10)

    def test_all_deferred_contracts_share_the_same_step_rates(self):
        self.chat("Body episode 4 0 1", *WALKS, "Body episode 5 0 1", "Body terrain ridge 0",
                  "Teach language uno => continue", "Teach language dos => continue continue",
                  "Teach language tres => continue continue continue",
                  "Teach language cinco => continue continue continue continue continue")
        # The first walk would measure uphill and downhill together.
        # Requiring six jobs in total and four uphill leaves exactly two
        # downhill. Each of the three orders would fit in isolation.
        prefix = ("sava nera | route 6 2 for walk from 5 to 7 | cinco | "
                  "route 6 2 for walk from 5 to 6 | tres | route 6 2 for walk from 6 to 7 | ")
        self.reject_both(prefix + "dos | sava nera")
        task = prefix + "uno | sava nera"
        plan, rates = self.unchanged("Body plan " + task, "Body terrain trace")
        self.assertEqual(plan.count("after measuring"), 3)
        self.assertEqual(json.loads(rates)["costs"], {})
        done, rates = self.chat("Body act " + task, "Body terrain trace")
        for count in (6, 4, 2):
            self.assertIn(f"Finished {count} of {count}", done)
        self.assertEqual(json.loads(rates)["costs"], {"uphill": 4, "downhill": 2})

    def test_user_calculations_can_repeat_a_walk_input(self):
        # Without a body measurement this phrase is an ordinary calculation.
        pairs = ((2, 3), (3, 4), (4, 2), (5, 3), (6, 4), (7, 2))
        self.chat(*seq.examples("walk from {a} to {b}", pairs, lambda a, b: (a + b) * b),
                  "walk from 11 to 7?", "Body episode 2 0 1")
        task = "route 6 2 for walk from @station to @station"
        self.assertIn("job 1 of 8", self.unchanged("Body plan " + task)[0])
        self.assertIn("1 of 8", self.chat("Body act " + task)[0])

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

    def test_walk_planner_reuses_a_translation_and_replays_only_the_selected_walks(self):
        self.chat("Body episode 4 0 1", *WALKS, "Teach language hop => sava nera",
                  "Body episode 4 0 1", "Body study 6", "Body episode 4 0 1", "Checkpoint Pi")
        # The first, longer stride would overshoot after one more walk.
        # Repeating a translated two-step walk is the only way to arrive.
        task = "to 8 within 8 using sava tala | hop"
        plan, why = self.unchanged("Body plan " + task, "Why?")
        self.assertIn("'hop' from station 4 to station 6, then 'hop' from station 6 to station 8", plan)
        self.assertIn("Predicted 8 walking energy units", plan)
        self.assertEqual(why.count("costs 4"), 2)
        self.reject_both(task.replace("within 8", "within 7"))
        done, reason, stations = self.chat("Body act " + task, "Why?", STATIONS)
        self.assertIn("Spent 8 of 8", done)
        self.assertEqual(why, reason)
        self.assertEqual([v["to"] for v in json.loads(stations)["visits"]], [6, 8])
        journal = self.state.read_bytes()
        self.chat("Rollback Pi", "Body follow sava nera", "Body follow sava nera")
        self.assertEqual(self.state.read_bytes(), journal)

        # Fewer visits break an energy tie. If both tie, the supplied
        # phrase order decides even when the chosen walk passes the goal.
        self.chat("Rollback Pi")
        shorter, first, reversed_order = self.unchanged(
            "Body plan to 10 within 12 using hop | sava tala",
            "Body plan to 5 within 10 using sava tala | miro nera",
            "Body plan to 5 within 10 using miro nera | sava tala")
        self.assertEqual(shorter.count("'sava tala'"), 2)
        self.assertIn("to station 7, then", first)
        self.assertIn("to station 2, then", reversed_order)

    def test_walk_planner_reconsiders_a_detour_when_a_surface_is_measured(self):
        self.chat("Body episode 4 0 1", *WALKS, "Body episode 4 0 1", "Body terrain rough 2",
                  "Body visit 6", "Body visit 4")
        task = "to 5 within 30 using sava tala | miro nera"
        # Only rough steps have prices. The detour to station 2 is still
        # unmeasured, so the first preview must go by way of station 7.
        plan, = self.unchanged("Body plan " + task)
        self.assertIn("to station 7, then", plan)
        self.assertIn("Predicted 30", plan)
        self.reject_both(task.replace("within 30", "within 22"))
        self.chat("Body visit 3", "Body visit 4")
        done, why, stations = self.chat("Body act " + task, "Why?", STATIONS)
        self.assertIn("to station 2, then", done)
        self.assertIn("Spent 22 of 30", done)
        self.assertIn("costs 8", why)
        self.assertIn("costs 14", why)
        self.assertEqual([v["to"] for v in json.loads(stations)["visits"]], [6, 4, 3, 4, 2, 5])

    def test_walk_planner_checks_total_spent_before_publishing_any_contact(self):
        # This independent, directional rule predicts costs 1 and 3. The
        # actual walks cost four each, so only the second exceeds the limit.
        pairs = ((2, 3), (3, 4), (4, 2), (5, 3), (6, 4), (7, 2))
        self.chat("Body episode 4 0 1", *WALKS, "Body episode 1 0 1", "Body call luna",
                  *seq.examples("walk from {a} to {b}", pairs, lambda a, b: a), "walk from 11 to 7?")
        task = "to 5 within 6 using sava nera"
        plan, stopped, why = self.unchanged("Body plan " + task, "Body act " + task, "Why?")
        self.assertIn("Predicted 4", plan)
        self.assertIn("No changes made.", stopped)
        self.assertIn("exceeded 6 units in total", why)
        done, = self.chat("Body act " + task.replace("within 6", "within 8"))
        self.assertIn("Predicted 4 walking energy units. Spent 8 of 8.", done)

    def test_walk_planner_rechecks_disputed_costs_before_acting(self):
        self.chat("Body episode 4 0 1", *WALKS, "Body episode 1 0 1",
                  *seq.examples(seq.WEIGH, seq.SOURCES, seq.weight), seq.WEIGH.format(a=5, b=4),
                  *seq.examples("walk from {a} to {b}", [(i, i+1) for i in range(1, 6)],
                                lambda a, b: seq.weight(a, b) - 7), "walk from 1 to 3")
        task = "to 5 within 99 using sava nera"
        self.assertIn("Predicted 74", self.unchanged("Body plan " + task)[0])
        # Both rival totals fit the budget. Neither can authorize a trip.
        self.chat(*seq.examples("score {a} beams with {b} struts", seq.SOURCES,
                                lambda a, b: seq.weight(a, b) - a + b - 1), "score 5 beams with 4 struts")
        self.reject_both(task)
        self.chat("Example: walk from 1 to 4 => 15")
        self.assertIn("Predicted 74 walking energy units. Spent 8 of 99.", self.chat("Body act " + task)[0])

    def test_walk_planner_rejects_unknown_actions_and_respects_remaining_visits(self):
        pairs = ((2, 3), (3, 4), (4, 2), (5, 3), (6, 4), (7, 2), (3, 1), (1, 3))
        self.chat("Body episode 4 0 1", *WALKS, "Teach language entrega => continue",
                  "Body episode 4 0 1", *seq.examples("walk from {a} to {b}", pairs, lambda a, b: (b - a)**2),
                  "walk from 11 to 7?")
        task = "to 8 within 99 using sava nera"
        bad = (task + " | entrega", task + " | unknown", task + " | body visit 8",
               task + " | sava nera" * 8, task.replace("99", "100"), task.replace("to 8", "to 13"))
        replies = self.unchanged(*("Body act " + cmd for cmd in bad))
        self.assertTrue(all("No changes made." in reply for reply in replies), replies)
        # Squared distance favors three short walks (12) over two longer
        # walks (18). With two visits left only the latter are feasible.
        choose = "Body plan to 10 within 99 using sava tala | sava nera"
        self.assertIn("Predicted 12", self.unchanged(choose)[0])
        self.chat(*(("Body visit 5", "Body visit 4") * 5))
        self.assertIn("Predicted 18", self.unchanged(choose)[0])
        self.chat("Body visit 6")
        self.reject_both("to 10 within 99 using sava nera")
        self.assertIn("Spent 4 of 99", self.chat("Body act " + task)[0])
        self.reject_both("to 10 within 99 using sava nera")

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
