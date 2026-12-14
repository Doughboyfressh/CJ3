"""Native chat integration. No Python learner or synthetic tool results.
Each test owns a profile and uses observations through the ordinary chat UI.
"""
from itertools import product
from pathlib import Path
import json
import re
import shutil
import subprocess
import sys
import tempfile
import sequence_lessons as seq
import unittest
from profile_checkpoint import ProfileStore

CHAT = Path(sys.argv.pop(1) if len(sys.argv) > 1 else "out/chat").resolve()


class Cognition(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.fresh_profile(".")

    def fresh_profile(self, name):
        self.root = Path(self.tmp.name) / name
        self.profile = self.root / ".pi-profile"
        self.profile.mkdir(parents=True)
        (self.profile / "active").write_text("1\n")

    def chat(self, *lines, timeout=45):
        r = subprocess.run([CHAT], input="\n".join(lines)+"\n", cwd=self.root,
                           text=True, capture_output=True, timeout=timeout, check=True)
        return r.stdout.removesuffix("Goodbye. I know 0 facts.\n")

    def teach(self, pattern, points, fn):
        return self.chat(*(f"Example: {pattern.format(a=a,b=b)} => {fn(a,b)}" for a,b in points))

    def state(self):
        return json.loads((self.profile / "cognition.txt").read_text().strip().splitlines()[-1][:-4])

    def append_snapshot(self, state):
        with (self.profile / "cognition.txt").open("a") as file:
            file.write("\n"+json.dumps(state)+"|end\n")

    def test_discovery_reuse_explanation_simulation_and_feedback(self):
        p = "pack {a} crates with {b} extras"
        points = [(2,3),(3,4),(4,2),(5,3),(6,4),(7,2)]
        self.teach(p, points, lambda a,b:(a+b)*b)
        r = self.chat(p.format(a=11,b=7), "Why?", "Imagine: "+p.format(a=9,b=6),
                      "Example: "+p.format(a=11,b=7)+" => 126")
        self.assertIn("126\n",r)
        self.assertIn("last two reserved",r)
        self.assertIn("Simulated prediction: 90. This is not an observation.",r)
        self.assertEqual(self.chat(p.format(a=13,b=8)),"168\n")
        self.assertIn("Verified demonstration programs: 1",self.chat("Cognition status"))
        self.assertIn("cognition: verified pack",self.chat("What did you learn?"))
        self.assertEqual((self.profile / "chat_neuron.log").read_text(),"@math\n0\n")
        observations = (self.profile / "demonstrations.txt").read_text()
        self.assertNotIn(p.format(a=9,b=6),observations)

    def test_generated_context_and_counterexample(self):
        p = "route {a} loads across {b} ports"
        points = [(1,4),(4,1),(2,5),(5,2),(3,3),(6,6),(3,7),(7,3)]
        self.teach(p,points,lambda a,b:a if a<b else a*b)
        r = self.chat(p.format(a=9,b=4))
        self.assertEqual(r,"36\n")
        entry = next(iter(self.state()["library"].values()))
        self.assertEqual(entry["tree"][0],"if")
        self.assertEqual(self.chat(p.format(a=4,b=9)),"4\n")
        self.chat("Example: "+p.format(a=9,b=4)+" => 99")
        self.assertIn("Verified demonstration programs: 0",self.chat("Cognition status"))
        self.assertNotEqual(self.chat(p.format(a=9,b=4)),"36\n")

    def test_distinction_transfer_relearns_both_responses_and_loses_support(self):
        source = "charge {a} crates with {b} extras"
        target = "cool {a} units for {b} minutes"
        training = [(1,4),(2,7),(5,3),(1,9),(2,10),(5,6),(3,1),(3,8)]
        few = [(1,4),(6,3),(1,11),(6,8),(3,2),(3,10)]
        self.teach(target, few, lambda a,b: 5*a+13 if a+b < 10 else 7*a+2)
        self.assertIn("No verified program", self.chat("cool 7 units for 9 minutes"))
        self.teach(source, training, lambda a,b: 3*a+7 if a+b < 10 else 2*a+11)
        self.assertEqual(self.chat("charge 7 crates with 9 extras"), "25\n")
        self.assertEqual(self.chat("charge 9 crates with 0 extras"), "34\n")
        result = self.chat("cool 7 units for 9 minutes", "Why?")
        self.assertTrue(result.startswith("51\n"))
        self.assertIn("transferred distinction", result)
        self.assertEqual(self.chat("cool 7 units for 2 minutes"), "48\n")
        entries = self.state()["library"]
        origin = entries["charge @a crates with @b extras"]
        copy = entries["cool @a units for @b minutes"]
        self.assertEqual(origin["tree"][1], ["<",["+",["v",0],["v",1]],["k",10]])
        self.assertEqual(copy["tree"][1], origin["tree"][1])
        self.assertNotEqual(copy["tree"][2:], origin["tree"][2:])
        self.assertLessEqual(max(copy["effort"],origin["effort"]),8192)
        # A borrowed predicate must meet the same checks as direct use
        # of its source, even if both saved expressions still fit.
        original = self.state()
        for key,value in (("call",["use",["missing"],1,0]),("basis","missing"),
                          ("validation",0),("source","imagined")):
            with self.subTest(key=key):
                changed = json.loads(json.dumps(original))
                changed["library"]["charge @a crates with @b extras"][key] = value
                self.append_snapshot(changed)
                reply = self.chat("Cognition status","Imagine: cool 2 units for 3 minutes")
                self.assertIn("Verified demonstration programs: 0",reply)
                self.assertIn("need a verified",reply)
        self.append_snapshot(original)
        journal = self.profile / "demonstrations.txt"
        before = journal.read_bytes()
        self.assertIn("Simulated prediction: 23.",self.chat("Imagine: cool 2 units for 3 minutes"))
        self.assertEqual(before,journal.read_bytes())
        self.chat("Example: charge 1 crates with 4 extras => 777")
        self.assertIn("Reusable distinctions: 0",self.chat("Cognition status"))
        self.assertIn("need a verified",self.chat("Imagine: cool 2 units for 3 minutes"))
        self.assertIn("No verified program",self.chat("cool 7 units for 9 minutes"))

    def teach_role_boundary(self, rival=False):
        points = [(1,4),(2,7),(4,3),(5,9),(8,10),(7,6),(3,1),(6,8)]
        if rival:
            self.teach("stock {a} bundles with {b} labels",[(a+1,b) for a,b in points],
                       lambda a,b:3*b+21 if a<6 else 7*b+31)
            self.assertEqual(self.chat("stock 7 bundles with 9 labels"),"94\n")
        else:
            self.teach("charge {a} crates with {b} extras",points,
                       lambda a,b:3*b+7 if a<5 else 2*b+11)
            self.assertEqual(self.chat("charge 7 crates with 9 extras"),"29\n")

    def test_swapped_distinction_refits_responses_and_requires_its_original(self):
        self.teach_role_boundary()
        target = "cool {a} units for {b} minutes"
        def cool(a,b): return 5*a+13 if b<5 else 7*a+2
        self.teach(target,[(1,4),(6,3),(1,11),(6,8),(3,2)],cool)
        self.assertIn("No verified program",self.chat("cool 7 units for 2 minutes"))
        self.teach(target,[(3,10)],cool)
        origin = "charge @a crates with @b extras"
        name = "cool @a units for @b minutes"
        prompt = "cool 7 units for 2 minutes"
        journal = self.profile/"demonstrations.txt"
        before = journal.read_bytes()
        reply = self.chat(prompt,"Why?")
        self.assertTrue(reply.startswith("48\n"),reply)
        self.assertIn("transferred distinction",reply)
        self.assertIn(origin,reply)
        self.assertIn("swapped",reply)
        self.assertEqual(self.chat("cool 7 units for 9 minutes"),"51\n")
        self.assertEqual(before,journal.read_bytes())
        state = self.state()
        entry = state["library"][name]
        self.assertEqual(entry["basis"],origin)
        self.assertEqual(entry["basis_order"],[1,0])
        self.assertEqual(entry["tree"][1],["<",["v",1],["k",5]])
        self.assertEqual(len(entry["examples"]),6)
        self.assertLessEqual(entry["effort"],8192)
        for key,value in (("basis",name),("basis","missing"),("basis_order",None),
                          ("basis_order",[0,1]),("basis_order",[1,1]),("basis_order","swap")):
            with self.subTest(key=key,value=value):
                changed = json.loads(json.dumps(state))
                changed["library"][name][key] = value
                self.append_snapshot(changed)
                self.assertIn("need a verified",self.chat("Imagine: "+prompt))
        self.append_snapshot(state)
        self.assertIn("Simulated prediction: 48.",self.chat("Imagine: "+prompt))
        self.chat("Example: charge 1 crates with 4 extras => 777")
        self.assertIn("need a verified",self.chat("Imagine: "+prompt))
        self.assertIn("No verified program",self.chat(prompt))

    def test_swapped_difference_preserves_the_integer_boundary(self):
        self.teach("charge {a} crates with {b} extras",
                   [(1,4),(4,2),(8,9),(4,1),(8,4),(7,2),(3,6),(9,1)],
                   lambda a,b:3*b+7 if a-b<3 else 2*b+11)
        self.assertEqual(self.chat("charge 7 crates with 9 extras"),"34\n")
        self.teach("cool {a} units for {b} minutes",[(1,4),(6,12),(1,2),(6,8),(3,2),(3,10)],
                   lambda a,b:5*a+13 if b-a<3 else 7*a+2)
        self.assertEqual(self.chat("cool 5 units for 7 minutes"),"38\n")
        self.assertEqual(self.chat("cool 5 units for 8 minutes"),"37\n")
        entry = self.state()["library"]["cool @a units for @b minutes"]
        self.assertEqual(entry["basis_order"],[1,0])
        self.assertEqual(entry["tree"][1],["<",["-",["v",0],["v",1]],["k",-2]])

    def test_direct_and_swapped_distinctions_require_a_real_decision(self):
        self.teach_role_boundary()
        # Both inputs fall on the same side of five in every observed pair.
        self.teach("cool {a} units for {b} minutes",[(1,2),(4,3),(8,5),(6,8),(3,2),(7,9)],
                   lambda a,b:5*a+13 if b<5 else 7*a+2)
        prompt = "cool 7 units for 2 minutes"
        journal = self.profile/"demonstrations.txt"
        before = journal.read_bytes()
        preview = self.chat("Compare models: "+prompt)
        self.assertIn("Prediction 48",preview)
        self.assertIn("Prediction 51",preview)
        self.assertIn("candidate programs disagree",self.chat(prompt))
        self.assertNotIn("cool @a units for @b minutes",self.state()["library"])
        self.assertEqual(before,journal.read_bytes())
        question = self.state()["pending"][0]
        self.assertIn("Proposed test: "+question,preview)
        _,a,_,_,b,_ = question.split()
        a,b = int(a),int(b)
        self.assertNotEqual(a<5,b<5)
        answer = 5*a+13 if b<5 else 7*a+2
        self.assertEqual(self.chat("Discovery answer: "+str(answer)),"48\n")
        self.assertEqual(self.chat(prompt),"48\n")
        journal.write_bytes(before)
        self.assertIn("need a verified",self.chat("Imagine: "+prompt))

    def test_a_later_distinction_reopens_a_verified_transfer(self):
        self.teach_role_boundary()
        self.teach("cool {a} units for {b} minutes",[(4,1),(3,6),(11,1),(8,6),(2,3),(10,3)],
                   lambda a,b:5*b+13 if a<5 else 7*b+2)
        prompt = "cool 5 units for 7 minutes"
        self.assertEqual(self.chat(prompt),"51\n")
        self.teach_role_boundary(rival=True)
        journal = self.profile/"demonstrations.txt"
        before = journal.read_bytes()
        preview = self.chat("Compare models: "+prompt)
        self.assertIn("Prediction 48",preview)
        self.assertIn("Prediction 51",preview)
        self.assertIn("Verified demonstration programs: 2",self.chat("Cognition status"))
        self.assertIn("need a verified",self.chat("Imagine: "+prompt))
        self.assertIn("candidate programs disagree",self.chat(prompt))
        self.assertEqual(before,journal.read_bytes())
        _,a,_,_,b,_ = self.state()["pending"][0].split()
        self.assertEqual(int(a),5)
        self.assertEqual(self.chat("Discovery answer: "+str(7*int(b)+2)),"51\n")
        self.assertEqual(len(self.state()["library"]["cool @a units for @b minutes"]["examples"]),7)
        self.assertIn("Simulated prediction: 51.",self.chat("Imagine: "+prompt))
        journal.write_bytes(before)
        self.assertIn("need a verified",self.chat("Imagine: "+prompt))

    def test_no_arbitrary_threshold_or_validation_leak(self):
        # The validation examples touch the boundary. The training examples
        # do not. All five candidate axes have even values in training,
        # so none admits a threshold between adjacent integers.
        self.teach("charge {a} crates with {b} extras",
                   [(2,4),(4,4),(6,2),(2,12),(4,10),(6,6),(3,6),(3,7)],
                   lambda a,b: 3*a+7 if a+b < 10 else 2*a+11)
        self.assertIn("No verified program",self.chat("charge 7 crates with 9 extras"))
        self.assertIn("Reusable distinctions: 0",self.chat("Cognition status"))

    def test_large_ambiguous_boundaries_require_a_real_observation(self):
        # Both b < 97 and a+b < 100 fit the rows and the small probe grid.
        self.teach("charge {a} crates with {b} extras",
                   [(1,94),(2,96),(5,94),(1,99),(2,98),(5,97),(3,91),(3,98)],
                   lambda a,b: 3*a+7 if a+b < 100 else 2*a+11)
        before = (self.profile / "demonstrations.txt").read_bytes()
        reply = self.chat("charge 7 crates with 9 extras")
        self.assertIn("disagree", reply)
        self.assertIn("charge 2 crates with 97 extras?",reply)
        self.assertFalse(self.state()["library"])
        self.assertEqual(before,(self.profile / "demonstrations.txt").read_bytes())
        # Both most recent observations now come from the same branch.
        # Pi still needs a reserved observation on each side.
        self.assertEqual(self.chat("15"),"28\n")
        self.assertEqual(self.chat("charge 7 crates with 94 extras"),"28\n")
        self.assertEqual(self.chat("charge 7 crates with 97 extras"),"25\n")

    def test_simple_response_preferred_and_bad_partition_rejected(self):
        points = [(1,4),(2,7),(5,3),(1,9),(2,10),(5,6),(3,1),(3,8)]
        self.teach("charge {a} crates with {b} extras",points,lambda a,b: 31*a+17)
        self.assertEqual(self.chat("charge 7 crates with 9 extras"), "234\n")
        self.assertIn("Reusable distinctions: 0",self.chat("Cognition status"))
        # Shuffle the branch assignments without changing the inputs.
        sides = dict(zip(points,[1,0,1,0,1,0,0,1]))
        self.teach("paint {a} panels with {b} stripes",points,
                   lambda a,b: 3*a+7 if sides[a,b] else 2*a+11)
        self.assertIn("No verified program",self.chat("paint 7 panels with 9 stripes"))

    def test_cubic_uses_independent_rows_and_survives_restart(self):
        p = "balance {a} boxes with {b} plates"
        # Five initial points on a single line do not determine a cubic.
        train = [(0,0),(1,0),(2,0),(3,0),(4,0),(0,1),(1,1),(0,2),(1,2),(2,1),(0,3)]
        def fn(a,b):
            return a**3-2*b**3+3*a*a*b+4*a*b*b+5*a*a-6*a*b+7*b*b+8*a-9*b+10
        self.teach(p,train+[(4,3),(3,5)],fn)
        self.assertEqual(self.chat("balance 5 boxes with 4 plates"),"748\n")
        entry = self.state()["library"]["balance @a boxes with @b plates"]
        self.assertEqual(entry["method"],"learned polynomial")
        self.assertEqual(entry["degree"],3)
        self.assertLessEqual(entry["effort"],8192)
        for a,b in [(1,7),(5,0),(0,9),(11,8)]:
            self.assertEqual(self.chat(p.format(a=a,b=b)),f"{fn(a,b)}\n")
        self.assertIn("cannot simulate",self.chat("Imagine: balance 2000 boxes with 4 plates"))

    def test_reject_rank_deficit_fractional_coefficients_and_bad_validation(self):
        points = [(0,0),(1,0),(0,1),(1,1),(2,0),(0,2),(4,3),(3,5)]
        # No training row separates a and a^2. The last two rows cannot supply rank.
        thin = [(0,0),(1,0),(0,1),(0,2),(1,1),(1,2),(2,0),(3,3)]
        examples = [
            ("weigh",thin,lambda a,b: 3*a*a+2*a*b+b+7),
            ("scale",points,lambda a,b: (a*a-a)//2+19*a*b+4*b+31),
            ("price",points,lambda a,b: 3*a*a+2*a*b+b+7+int(a==4))]
        for verb,rows,fn in examples:
            self.teach(verb+" {a} beams with {b} struts",rows,fn)
            self.assertIn("No verified program",self.chat(verb+" 5 beams with 4 struts"))
        self.assertIn("No verified polynomial",self.chat("Learned operations"))

    def test_compose_two_named_operations_with_source_ablation(self):
        points = [(0,0),(1,0),(0,1),(1,1),(2,0),(0,2),(4,3),(3,5)]
        few = [(1,2),(2,3),(3,1),(4,3),(1,5)]
        first = "weigh {a} beams with {b} struts"
        second = "rate {a} beams with {b} struts"
        target = "price {a} beams with {b} struts"
        def weight(a,b): return 3*a*a+2*a*b+b+7
        def rating(a,b): return 2*b*b-a*b+5*a+13
        def price(a,b): return 3*weight(a,b)*rating(a,b)+4
        self.teach(target,few,price)
        query = "price 5 beams with 4 struts"
        self.assertIn("No verified program",self.chat(query))
        self.teach(first,points,weight)
        self.assertEqual(self.chat("weigh 5 beams with 4 struts"),"126\n")
        self.assertIn("No verified program",self.chat(query))
        self.teach(second,points,rating)
        self.assertEqual(self.chat("rate 5 beams with 4 struts"),"50\n")
        answer = self.chat(query,"Why?")
        self.assertTrue(answer.startswith("18904\n"))
        self.assertIn("operation composition",answer)
        names = ["rate @a beams with @b struts","weigh @a beams with @b struts"]
        self.assertIn("3 * ([" + "] * [".join(names) + "]) + 4",answer)
        name = "price @a beams with @b struts"
        entry = self.state()["library"][name]
        self.assertEqual(entry["call"],["*",names,3,4])
        self.assertLessEqual(entry["effort"],8192)
        self.assertIn(name,self.chat("Learned operations"))
        journal = self.profile/"demonstrations.txt"
        before = journal.read_bytes()
        self.assertIn(f"Simulated prediction: {price(4,6)}.",self.chat("Imagine: price 4 beams with 6 struts"))
        self.assertEqual(before,journal.read_bytes())
        self.assertEqual(self.chat("price 6 beams with 2 struts"),"16501\n")
        self.chat("Example: weigh 1 beams with 1 struts => 99")
        self.assertIn("need a verified",self.chat("Imagine: "+query))
        self.assertIn("No verified program",self.chat(query))
        remaining = self.chat("Learned operations")
        self.assertIn(names[0],remaining)
        self.assertNotIn(names[1],remaining)
        self.assertNotIn(name,remaining)
        self.assertEqual(self.chat("rate 5 beams with 4 struts"),"50\n")

    def test_threshold_on_learned_feature_and_damaged_call(self):
        source = "weigh {a} beams with {b} struts"
        target = "price {a} beams with {b} struts"
        def weight(a,b): return 3*a*a+2*a*b+b+7
        points = [(2,7),(1,12),(3,1),(4,0),(1,15),(2,12),(1,1),(5,1)]
        self.teach(target,points,lambda a,b: 3*a+7 if weight(a,b)<55 else 2*a+11)
        self.assertIn("No verified program",self.chat("price 7 beams with 4 struts"))
        self.teach(source,[(0,0),(1,0),(0,1),(1,1),(2,0),(0,2),(4,3),(3,5)],weight)
        self.chat("weigh 5 beams with 4 struts")
        self.assertEqual(self.chat("price 7 beams with 4 struts","price 1 beams with 5 struts"),"25\n10\n")
        state = self.state()
        name = "price @a beams with @b struts"
        entry = state["library"][name]
        self.assertEqual(entry["call"],["<",["weigh @a beams with @b struts"],55,0])
        # Recompute the predicate with the forced value. Keep both branch
        # formulas bound to the scenario inputs, including simultaneous edits.
        ask = "Imagine: price 7 beams with 4 struts | set weigh = "
        self.assertIn("Simulated prediction: 28.",self.chat(ask+"54"))
        self.assertIn("Simulated prediction: 25.",self.chat(ask+"55"))
        self.assertIn("Simulated prediction: 13.",self.chat(ask+"54 | set @a = 2"))
        # Formula still fits every row. A wrong threshold or cyclic call
        # must nevertheless disable the saved executable interpretation.
        for call in [["<",entry["call"][1],56,0],["<",[name],55,0],None]:
            entry["call"] = call
            with (self.profile/"cognition.txt").open("a") as f:
                f.write("\n"+json.dumps(state)+"|end\n")
            self.assertIn("need a verified",self.chat("Imagine: price 1 beams with 5 struts"))

    def test_interventions_follow_shared_dependencies_without_profile_writes(self):
        table = self.learn_chain()
        files = [self.profile/name for name in ("demonstrations.txt","cognition.txt")]
        before = [p.read_bytes() for p in files]
        goal = "bill 5 beams with 4 struts"
        ask = "Imagine: "+goal+" | set "
        r = self.chat(ask+"weigh = 10")
        self.assertEqual(r.count("weigh @a beams with @b struts: 126 -> 10 (set)"),1)
        self.assertIn("wrap @a beams with @b struts: 15884 -> 108",r)
        self.assertIn("Simulated prediction: 159. Change: -16124.",r)
        for changes,expected in [("wrap = 10",409),("wrap = 10 | set weigh = 10",61),
                                 ("weigh = 10 | set wrap = 10",61),("@a = 3",4059),
                                 ("weigh @a beams with @b struts = 0",29)]:
            self.assertIn(f"Simulated prediction: {expected}.",self.chat(ask+changes))
        for bad in ["bill = 1","other = 7","@a = -2","weigh = 1000001",
                    "wrap = 7 | set wrap = 8","weigh = 9 = 2","weigh = 1000000"]:
            self.assertNotIn("Simulated prediction",self.chat(ask+bad))
        preview = self.chat("Compare models: weigh 5 beams with 4 struts")
        self.assertIn("Prediction 126",preview)
        self.assertNotIn("from [weigh",preview)
        self.assertEqual(self.chat(goal),"16283\n")
        self.assertEqual(before,[p.read_bytes() for p in files])
        table.write_text(table.read_text()+"\n")
        # Even clamping the stale node cannot revive a dependent rule.
        self.assertIn("need a verified",self.chat(ask+"weigh = 10"))
        self.assertEqual(before,[p.read_bytes() for p in files])

    def ambiguous_mix(self):
        self.teach("mix {a} beams with {b} struts",[(i,i) for i in range(1,7)],
                   lambda a,b:(a+b)*b)
        return "mix 9 beams with 4 struts"

    def test_competing_predictions_survive_restart_and_resume_from_example(self):
        goal = self.ambiguous_mix()
        journal = self.profile/"demonstrations.txt"
        before = journal.read_bytes()
        preview = self.chat("Compare models: "+goal)
        self.assertIn("Prediction 52, test reading 6",preview)
        self.assertIn("Prediction 117, test reading 3",preview)
        self.assertFalse((self.profile/"cognition.txt").exists())
        self.assertIn("candidate programs disagree",self.chat(goal))
        state = self.state()
        ask,prompt,trial = state["pending"]
        self.assertEqual(prompt,goal)
        self.assertIn("Proposed test: "+ask,preview)
        self.assertIn([6,52],trial["pairs"])
        self.assertIn([3,117],trial["pairs"])
        self.assertFalse(state["library"])
        self.assertIn("No completed",self.chat("Last experiment"))
        self.chat("Compare models: mix 2 beams with 5 struts","Imagine: "+goal)
        self.assertEqual(state,self.state())
        self.assertEqual(before,journal.read_bytes())
        self.assertEqual(self.chat(f"Example: {ask} => 6"),"52\n")
        self.assertIsNone(self.state()["pending"])
        self.assertEqual(self.state()["last_test"],dict(trial,observed=6))
        report = self.chat("Last experiment")
        self.assertIn("Observed: 6.",report)
        self.assertIn("Remaining predictions for "+goal+": 52.",report)
        self.assertEqual(self.chat("mix 17 beams with 6 struts"),"138\n")
        self.assertNotIn(goal,journal.read_text())

    def test_settled_comparison_refuses_a_late_reply_after_restart(self):
        for mode in ("example", "formula", "estimate"):
            with self.subTest(mode=mode):
                self.fresh_profile(mode)
                goal = self.ambiguous_mix()
                request = goal
                if mode == "estimate":
                    self.chat("Use mix to estimate parcels")
                    request = "How many parcels from 9 beams and 4 struts?"
                self.assertIn("disagree", self.chat(request))
                pending = self.state()["pending"]
                # A new diagonal point still allows every forecast.
                self.chat("Example: mix 7 beams with 7 struts => 98")
                self.assertEqual(self.state()["pending"], pending)
                # A different point settles it without answering the probe.
                answer = "( 7 + 3 ) * 3" if mode == "formula" else "30"
                self.chat("Example: mix 7 beams with 3 struts => "+answer)
                self.assertIsNone(self.state()["pending"])
                self.assertNotIn(pending[0], self.chat("What do you need?"))
                if mode == "estimate":
                    self.assertIn("Estimated 52 parcels", self.chat(request))
                self.assertEqual(self.chat(goal), "52\n")
                journal = self.profile/"demonstrations.txt"
                before = journal.read_bytes()
                self.chat("99")
                self.assertEqual(journal.read_bytes(), before)
                self.assertIn("No completed", self.chat("Last experiment"))
                self.assertEqual(self.chat(goal), "52\n")

    def test_a_changed_table_cannot_supply_an_obsolete_model_trial(self):
        goal = "mix 9 beams with 4 struts"
        diagonal = [(i,i) for i in range(1,7)]
        for mode in ("bare", "explicit", "direct", "estimate", "new example"):
            with self.subTest(mode=mode):
                self.fresh_profile(mode)
                self.chain_table("mix", diagonal, lambda a,b:(a+b)*b)
                request = goal
                if mode == "estimate":
                    self.chat("Use mix to estimate parcels")
                    request = "How many parcels from 9 beams and 4 struts?"
                self.assertIn("disagree", self.chat(request))
                ask = self.state()["pending"][0]
                self.chain_table("mix", diagonal[:4]+[(7,3)], lambda a,b:(a+b)*b)
                journal = self.profile/"demonstrations.txt"
                before = journal.read_bytes()
                self.assertIn("Pending observation: 0", self.chat("Cognition status"))
                self.assertEqual(journal.read_bytes(), before)
                if mode in ("bare", "explicit"):
                    self.chat("99" if mode == "bare" else "Discovery answer: 99")
                    self.assertEqual(journal.read_bytes(), before)
                elif mode == "new example":
                    # A fresh, explicitly labelled lesson still belongs in
                    # the journal, but cannot complete the withdrawn trial.
                    self.chat("Example: "+ask+" => 6")
                    self.assertIn("answer|"+ask+"||6|end", journal.read_text())
                else:
                    reply = self.chat(request)
                    self.assertIn("Measured pair/mix at 7 3: 30.", reply)
                    self.assertIn("Estimated 52 parcels" if mode == "estimate" else "52\n", reply)
                self.assertIsNone(self.state()["pending"])
                self.assertIn("No completed", self.chat("Last experiment"))
                self.assertTrue(self.chat(goal).endswith("52\n"))

    def test_old_pending_questions_and_damaged_forecasts_cannot_supply_answers(self):
        goal = self.ambiguous_mix()
        path = self.profile/"cognition.txt"
        journal = self.profile/"demonstrations.txt"
        rows = journal.read_bytes()
        self.chat(goal)
        initial = self.state()
        for extra in [[],[{"pairs":"damaged"}]]:
            journal.write_bytes(rows)
            state = dict(initial,pending=initial["pending"][:2]+extra)
            with path.open("a") as f:
                f.write("\n"+json.dumps(state)+"|end\n")
            self.assertEqual(self.chat("6"),"52\n")
            self.assertIn("No completed",self.chat("Last experiment"))

    def test_substituted_questions_cannot_receive_a_bare_observation(self):
        goal = self.ambiguous_mix()
        self.chat(goal)
        original = self.state()
        journal = self.profile/"demonstrations.txt"
        before = journal.read_bytes()
        wrong = "mix 8 beams with 2 struts"
        self.assertNotEqual(original["pending"][0], wrong)
        for pending in ([wrong, goal], [wrong, goal, {"pairs": []}],
                        [wrong, goal, dict(original["pending"][2], point=[8, 2])],
                        [3, goal], [wrong, None], ["mix 1\nbeams with 2 struts", goal]):
            with self.subTest(pending=pending):
                self.append_snapshot(dict(original, pending=pending))
                self.assertIn("no longer pending", self.chat("Discovery answer: 99"))
                self.assertEqual(journal.read_bytes(), before)
                self.assertIsNone(self.state()["pending"])

    def test_comparison_honors_the_same_input_limit_as_prediction(self):
        pattern = "square {a} crates with {b} extras"
        points = [(2,3),(3,4),(4,2),(5,3),(6,4),(7,2),(8,5),(10,9)]
        self.teach(pattern,points,lambda a,b:b*b)
        self.assertEqual(self.chat(pattern.format(a=11,b=7)), "49\n")
        before = self.state()
        self.assertIn("Prediction 49", self.chat("Compare models: "+pattern.format(a=1000000,b=7)))
        for a, b in [(1000001,7), (11,1000001)]:
            self.assertIn("cannot verify", self.chat("Compare models: "+pattern.format(a=a,b=b)))
        self.assertEqual(before, self.state())

    def test_refuting_every_forecast_does_not_promote_a_model(self):
        goal = self.ambiguous_mix()
        self.chat(goal)
        self.assertIn("No verified program",self.chat("Discovery answer: 99"))
        self.assertIn("All tested predictions were ruled out",self.chat("Last experiment"))
        self.assertFalse(self.state()["library"])
        self.assertIn("need a verified",self.chat("Imagine: "+goal))

    def test_instrument_uses_one_real_reading_and_rechecks_its_source(self):
        goal = self.ambiguous_mix()
        table = self.chain_table("mix",[(0,0),(1,2),(9,9)],lambda a,b:(a+b)*b)
        journal = self.profile/"demonstrations.txt"
        before = journal.read_bytes()
        self.assertIn("Prediction 52",self.chat("Compare models: "+goal))
        self.assertEqual(before,journal.read_bytes())
        self.assertEqual(self.chat(goal),"Measured pair/mix at 1 2: 6.\n52\n")
        self.assertEqual(journal.read_text().count("instrument|"),1)
        self.assertIn("Remaining predictions for "+goal+": 52.",self.chat("Last experiment"))
        self.assertEqual(self.chat("mix 17 beams with 6 struts"),"138\n")
        table.write_text(table.read_text().replace("1 2 6","1 2 3"))
        self.assertIn("no longer supported",self.chat("Last experiment"))
        self.assertIn("need a verified",self.chat("Imagine: "+goal))

    def test_counterexample_replaces_a_rule_and_explains_why(self):
        grid = [(0,0),(1,0),(0,1),(1,1),(2,0),(0,2),(4,3),(3,5)]
        def weight(a,b): return 3*a*a+2*a*b+b+7
        def score(a,b): return weight(a,b)+7*(a-b)
        self.teach("weigh {a} beams with {b} struts",grid,weight)
        self.assertEqual(self.chat("weigh 5 beams with 4 struts"),"126\n")
        # Both sources agree on the diagonal. Initially only weight is known.
        self.teach("charge {a} beams with {b} struts",[(i,i) for i in range(1,6)],
                   lambda a,b:5*score(a,b)+11)
        goal = "charge 5 beams with 4 struts"
        self.assertEqual(self.chat(goal),"641\n")
        self.teach("score {a} beams with {b} struts",grid,score)
        self.assertEqual(self.chat("score 5 beams with 4 struts"),"133\n")
        preview = self.chat("Compare models: "+goal)
        self.assertIn("Prediction 641, test reading 51",preview)
        self.assertIn("Prediction 676, test reading 16",preview)
        self.assertIn("charge 0 beams with 1 struts?",self.chat(goal))
        self.assertEqual(self.chat("Discovery answer: 16"),"676\n")
        self.assertIn("Remaining predictions for "+goal+": 676.",self.chat("Last experiment"))
        self.assertNotIn(goal,(self.profile/"demonstrations.txt").read_text())
        self.assertEqual(self.chat("charge 3 beams with 5 struts"),"286\n")
        r = self.chat("charge 7 beams with 2 struts","Why?")
        self.assertIn("5 * [score",r)
        self.assertIn("predicted 51 for charge 0 beams with 1 struts. The recorded answer was 16.",r)

    def cycle_source(self,verb="rotate",v=2,table=(17,4,13,8,21)):
        pattern = verb+" {a} trays with {b} steps"
        points = [(a,b) for b in (0,1) for a in range(5)]+[(4,4),(6,2)]
        self.teach(pattern,points,lambda a,b:table[(a+v*b)%5])
        return self.chat(pattern.format(a=11,b=7))

    def cycle_target(self,points=None):
        if points is None:
            points = [(a,0) for a in range(5)]+[(1,3),(3,4)]
        self.teach("sort {a} crates with {b} shifts",points,
                   lambda a,b:[42,9,12,25,6][(a+2*b)%5])
        return "sort 11 crates with 7 shifts"

    def test_coordinate_transfers_without_copying_answers_and_drives_inventory(self):
        prompt = self.cycle_target()
        self.assertIn("No verified program",self.chat(prompt))
        self.assertEqual(self.cycle_source(),"17\n")
        before = self.state()
        preview = self.chat("Compare models: "+prompt)
        self.assertIn("Prediction 42",preview)
        self.assertIn("(@a + 2 * @b) mod 5",preview)
        self.assertEqual(before,self.state())
        reply = self.chat(prompt,"Why?")
        self.assertTrue(reply.startswith("42\n"))
        self.assertIn("transferred cycle",reply)
        source = "rotate @a trays with @b steps"
        target = "sort @a crates with @b shifts"
        lib = self.state()["library"]
        self.assertEqual(lib[source]["method"],"learned cycle")
        self.assertEqual(lib[target]["basis"],source)
        self.assertIn("Repeating coordinates: 1",self.chat("Cognition status"))
        self.assertEqual(lib[target]["axis"],[5,1,2])
        self.assertEqual(lib[target]["levels"],[42,9,12,25,6])
        self.assertLessEqual(max(e["effort"] for e in lib.values()),8192)
        journal = self.profile/"demonstrations.txt"
        history = journal.read_bytes()
        result = self.chat("Imagine: "+prompt+" | set @position = 3",
                           "Imagine: "+prompt+" | set @b = 3")
        self.assertIn("Position: 0 -> 3 (set)",result)
        self.assertIn("Simulated prediction: 25.",result)
        self.assertIn("Simulated prediction: 12.",result)
        self.assertIn("0 through 4",self.chat("Imagine: "+prompt+" | set @position = 5"))
        self.assertEqual(lib,self.state()["library"])
        self.chat("Use sort to estimate parcels")
        goal = "Using our inventory, find the fewest crates from 1 to 20 for at least 40 parcels"
        result = self.chat("We have 10 crates","We have 3 shifts",goal,"Why?")
        self.assertIn("4 crates, yielding 42 parcels",result)
        self.assertIn("coordinate from ["+source+"]",result)
        self.assertIn("position 0",result)
        self.assertEqual(history,journal.read_bytes())
        self.assertNotIn(prompt.encode(),history)
        self.chat("Example: rotate 1 trays with 1 steps => 0")
        self.assertIn("Verified demonstration programs: 0",self.chat("Cognition status"))
        self.assertIn("cannot establish a minimum",self.chat("We have 10 crates","We have 3 shifts",goal))

    def test_cycle_extrapolates_all_supported_orientations(self):
        import math
        cases = 0
        for p in range(2,9):
            axes = [(1,k) for k in range(1,p)]
            axes += [(k,1) for k in range(2,p) if math.gcd(p,k)!=1]
            for u,v in axes:
                for file in ("cognition.txt","demonstrations.txt"):
                    (self.profile/file).unlink(missing_ok=True)
                levels = [17,4,13,8,21,52,38,91][:p]
                train = [(a,b) if u==1 else (b,a) for b in (0,1) for a in range(p)]
                pattern = "rotate {a} trays with {b} steps"
                def fn(a,b): return levels[(u*a+v*b)%p]
                self.teach(pattern,train+[(p+2,p+1),(p+3,p+2)],fn)
                self.assertEqual(self.chat(pattern.format(a=11,b=7)),f"{fn(11,7)}\n")
                entry = self.state()["library"][pattern.format(a="@a",b="@b")]
                self.assertEqual(entry["axis"],[p,u,v])
                self.assertEqual(entry["levels"],levels)
                fresh = [(100+a,89+b) for a in range(p) for b in range(p)]
                reply = self.chat(*(pattern.format(a=a,b=b) for a,b in fresh))
                self.assertEqual(reply.splitlines(),[str(fn(a,b)) for a,b in fresh])
                cases += 1
        self.assertEqual(cases,35)

    def test_cycle_rejects_shuffled_labels_and_missing_training_support(self):
        import random
        records = [(a,b) for b in (0,1) for a in range(5)]+[(4,4),(6,2)]
        def fn(a,b): return [17,4,13,8,21][(a+2*b)%5]
        shuffled = [fn(a,b) for a,b in records]
        random.Random(68).shuffle(shuffled)
        pattern = "rotate {a} trays with {b} steps"
        # Validation cannot fill a training gap, and duplicate input
        # settings cannot count as additional support.
        for points,formula in [
            (records,lambda a,b:shuffled[records.index((a,b))]),
            (records[:3]+records[4:],fn),
            (records[:5]*2+records[-2:],fn),
            ([(i,1) for i in range(12)],fn),
            (records,lambda a,b:45 if (a,b)==records[-1] else fn(a,b)),
        ]:
            self.teach(pattern,points,formula)
            self.assertIn("No verified program",self.chat(pattern.format(a=11,b=7)))
            (self.profile/"demonstrations.txt").unlink()
        self.teach(pattern,records,lambda a,b:3)
        self.assertEqual(self.chat("rotate 11 trays with 7 steps"),"3\n")
        self.assertNotIn("axis",next(iter(self.state()["library"].values())))

    def test_new_coordinate_reopens_a_disputed_transfer_and_resumes(self):
        self.assertEqual(self.cycle_source(),"17\n")
        prompt = self.cycle_target([(a,0) for a in range(7)])
        self.assertEqual(self.chat(prompt),"42\n")
        self.assertEqual(self.cycle_source("tumble",3,[53,18,7,54,19]),"7\n")
        self.assertNotIn("sort @a",self.chat("Learned operations"))
        self.assertIn("need a verified",self.chat("Imagine: "+prompt))
        preview = self.chat("Compare models: "+prompt)
        self.assertIn("Prediction 42",preview)
        self.assertIn("Prediction 12",preview)
        self.assertIn("candidate programs disagree",self.chat(prompt))
        question = self.state()["pending"][0]
        self.assertIn("Proposed test: "+question,preview)
        _,a,_,_,b,_ = question.split()
        actual = [42,9,12,25,6][(int(a)+2*int(b))%5]
        self.assertEqual(self.chat("Discovery answer: "+str(actual)),"42\n")
        self.assertIsNone(self.state()["pending"])
        self.assertEqual(self.chat(prompt),"42\n")

    def test_cycle_measurement_budget_and_source_recheck(self):
        folder = self.root/"examples/native/measurements"
        folder.mkdir(parents=True)
        path = folder/"rotate.pair"
        table = [11,5,32]
        path.write_text("rotate @a trays with @b steps\n"+"".join(
            f"{a} {b} {table[(a+2*b)%3]}\n" for a in range(6) for b in range(6)))
        question = "rotate 11 trays with 7 steps"
        result = self.chat(question)
        self.assertTrue(result.endswith("5\n"),result)
        self.assertEqual(result.count("Measured pair/rotate"),8)
        self.assertNotIn("at 11 7",result)
        self.assertEqual(self.chat(question),"5\n")
        path.write_text(path.read_text()+"\n")
        self.assertIn("need a verified",self.chat("Imagine: "+question))
        refreshed = self.chat(question)
        self.assertEqual(refreshed.count("Measured pair/rotate"),8)
        self.assertTrue(refreshed.endswith("5\n"),refreshed)

    def test_damaged_cycle_metadata_cannot_restore_a_dependent_program(self):
        self.cycle_source()
        prompt = self.cycle_target()
        self.chat(prompt)
        self.teach("budget {a} crates with {b} shifts",[(i,0) for i in range(5)],
                   lambda a,b:3*[42,9,12,25,6][a]+5)
        reply = self.chat("budget 11 crates with 7 shifts","Why?")
        self.assertTrue(reply.startswith("131\n"))
        self.assertIn("(@a + 2 * @b) mod 5",reply)
        self.assertIn("Simulated prediction: 32.",self.chat(
            "Imagine: budget 11 crates with 7 shifts | set sort = 9"))
        original = self.state()
        for key,value in (("basis","missing"),("axis",[0,1,2]),("axis",[5,2,1]),
                          ("levels",[1,2]),("levels",[42,9,12,25,8]),
                          ("method","forward enumeration")):
            changed = json.loads(json.dumps(original))
            changed["library"]["sort @a crates with @b shifts"][key] = value
            with (self.profile/"cognition.txt").open("a") as f:
                f.write("\n"+json.dumps(changed)+"|end\n")
            self.assertIn("Verified demonstration programs: 1",self.chat("Cognition status"))
            self.assertIn("need a verified",self.chat("Imagine: budget 11 crates with 7 shifts"))

    def test_inferred_division_competes_in_model_comparison_and_future_steps(self):
        pattern = "pack {a} crates with {b} extras"
        self.teach(pattern,[(i*i,i) for i in range(1,7)],lambda a,b:b)
        prompt = pattern.format(a=8,b=2)
        compare = "Compare models: "+prompt
        future = "Compare futures: pack 8 to 8 crates with 2 extras | 1 step | budget 8 | maximize"
        journal = self.profile/"demonstrations.txt"
        before = journal.read_bytes()
        self.assertIn("Proposed test: "+prompt,self.chat(compare))
        self.assertIn("No recommendation",self.chat(future))
        self.assertEqual(before,journal.read_bytes())
        # The exact quotient and last-input interpretation agree here.
        self.assertEqual(self.chat("pack 49 crates with 7 extras"),"7\n")
        self.assertIn("Simulated prediction: 7.",self.chat("Imagine: pack 49 crates with 7 extras"))
        self.assertIn("disagree",self.chat(prompt))
        self.assertEqual(self.chat("Discovery answer: 4"),"4\n")
        self.assertEqual(self.chat("pack 18 crates with 2 extras"),"9\n")
        self.assertNotIn("Prediction 2 from",self.chat(compare))
        self.assertNotIn("Simulated prediction:",self.chat("Imagine: "+prompt))

    def test_different_observation_or_worked_formula_can_settle_an_arithmetic_probe(self):
        prompt = "pack 8 crates with 2 extras"
        estimate = "How many parcels from 8 crates and 2 extras?"
        for profile in ("observed","worked"):
            with self.subTest(profile=profile):
                self.fresh_profile(profile)
                self.teach("pack {a} crates with {b} extras",
                           [(i*i,i) for i in range(1,7)],lambda a,b:b)
                self.chat("Use pack to estimate parcels")
                self.assertIn("disagree",self.chat(estimate if profile == "observed" else prompt))
                self.assertEqual(self.state()["pending"][0],prompt)
                # An agreeing point provides no new information.
                self.chat("Example: pack 49 crates with 7 extras => 7")
                self.assertEqual(self.state()["pending"][0],prompt)
                if profile == "observed":
                    self.chat("Example: pack 10 crates with 2 extras => 2")
                    self.assertIn("Estimated 2 parcels",self.chat(estimate))
                else:
                    self.chat("Example: "+prompt+" => 8 / 2")
                    self.assertEqual(self.chat(prompt),"4\n")
                self.assertIsNone(self.state()["pending"])
                journal = self.profile/"demonstrations.txt"
                before = journal.read_bytes()
                self.chat("3")
                self.assertEqual(before,journal.read_bytes())

    def test_changed_instrument_retires_an_arithmetic_question_across_restarts(self):
        prompt = "pack 8 beams with 2 struts"
        estimate = "How many parcels from 8 beams and 2 struts?"
        points = [(i*i,i) for i in range(1,7)]
        for mode in ("bare","direct","estimate"):
            with self.subTest(mode=mode):
                self.fresh_profile(mode)
                self.chain_table("pack",points,lambda a,b:b)
                request = prompt
                if mode == "estimate":
                    self.chat("Use pack to estimate parcels")
                    request = estimate
                self.assertIn("disagree",self.chat(request))
                self.assertEqual(self.state()["pending"][0],prompt)

                # Changing the table invalidates the old readings. A fresh
                # measurement at (10,2) distinguishes b from a/b.
                self.chain_table("pack",points[:4]+[(10,2)],lambda a,b:b)
                if mode != "bare":
                    reply = self.chat(request)
                    self.assertIn("Measured pair/pack at 10 2: 2.",reply)
                    self.assertEqual(reply.splitlines()[-1],
                                     "Estimated 2 parcels from the assumptions." if mode == "estimate" else "2")
                    self.assertIsNone(self.state()["pending"])

                # A late number must never teach an answer to the old
                # question, even before the new table has been measured.
                journal = self.profile/"demonstrations.txt"
                before = journal.read_bytes()
                self.chat("3")
                self.assertEqual(journal.read_bytes(),before)
                self.assertIsNone(self.state()["pending"])
                self.assertTrue(self.chat(prompt).endswith("2\n"))

    def test_arithmetic_comparison_respects_model_limits(self):
        pattern = "pack {a} crates with {b} extras"
        # A large training operand cannot erase an exact quotient rival.
        self.teach(pattern,[(i*i,i) for i in (1,2,3,4,5,1001)],lambda a,b:b)
        self.assertIn("disagree",self.chat("pack 8 crates with 2 extras"))
        self.fresh_profile("sums")
        points = [(i,i%7+2) for i in range(1,130)]
        self.teach(pattern,points[:8],lambda a,b:a+b)
        self.assertEqual(self.chat("pack 1000001 crates with 2 extras"),"1000003\n")
        self.teach(pattern,points[8:],lambda a,b:a+b)
        self.assertEqual(self.chat("pack 200 crates with 2 extras"),"202\n")
        self.fresh_profile("large")
        self.teach(pattern,[(i,i+2) for i in range(1000001,1000009)],lambda a,b:a+b)
        self.assertEqual(self.chat("pack 200 crates with 2 extras"),"202\n")

    def test_arithmetic_still_checks_conflicts_at_full_capacity(self):
        names = ["craft"+a+b for a,b in product("abcd","abcdefgh")]
        points = [(i,i%3+2) for i in range(1,7)]
        lessons = []
        for name in names:
            lessons.extend(f"Example: {name} {a} crates with {b} extras => {a+b}" for a,b in points)
            lessons.append(name+" 8 crates with 2 extras")
        self.chat(*lessons,timeout=120)
        self.assertIn("Verified demonstration programs: 32",self.chat("Cognition status"))
        library = self.state()["library"]

        self.teach("join {a} crates with {b} extras",points,lambda a,b:a+b)
        self.teach("pack {a} crates with {b} extras",
                   [(i*i,i) for i in range(1,7)],lambda a,b:b)
        prompt = "join 8 crates with 2 extras"
        self.assertEqual(self.chat(prompt),"10\n")
        self.assertNotIn("Simulated prediction:",self.chat("Imagine: "+prompt))
        self.assertIn("32-program limit",self.chat("Use join to estimate parcels",
                                                  "How many parcels from 8 crates and 2 extras?"))
        self.assertIn("disagree",self.chat("pack 8 crates with 2 extras"))
        self.assertEqual(self.state()["pending"][0],"pack 8 crates with 2 extras")
        self.assertEqual(self.state()["library"],library)

    def test_inferred_arithmetic_is_checked_inside_a_named_call(self):
        # On these five points a-b*b-11 is also a/b. The next two
        # settings distinguish pointwise agreement from a general law.
        def charge(a,b): return a-b*b-11
        examples = [(30,2),(30,3),(36,4),(70,7),(195,13)]
        self.teach("pack {a} crates with {b} extras",seq.SOURCES,lambda a,b:charge(a,b)+22)
        self.assertEqual(self.chat("pack 7 crates with 3 extras"),"9\n")
        self.teach("charge {a} bins with {b} tags",examples,charge)
        self.assertEqual(self.chat("charge 45 bins with 5 tags"),"9\n")
        self.teach("bill {a} bins with {b} tags",examples,lambda a,b:charge(a,b)**2)
        self.assertEqual(self.chat("bill 45 bins with 5 tags"),"81\n")
        rule = self.state()["library"]["bill @a bins with @b tags"]
        self.assertIn("charge @a bins with @b tags",rule["call"][1])
        prompt = "bill 21 bins with 3 tags"
        route = "Body plan route 6 2 for "+prompt
        self.chat("Body episode 1 0 1")
        self.assertIn("intermediate",self.chat(prompt))
        self.assertIn("cannot verify",self.chat("Trace prediction: "+prompt))
        self.assertNotIn("Simulated prediction:",self.chat("Imagine: "+prompt))
        self.assertIn("No changes made",self.chat(route))
        self.chat("Example: charge 21 bins with 3 tags => 1")
        self.assertEqual(self.chat(prompt),"1\n")
        self.assertIn("job 1 of 1",self.chat(route))

    def test_polynomial_replays_distinct_training_evidence_before_reuse(self):
        self.chat(*seq.lesson())
        original = self.state()
        name = seq.WEIGH.format(a="@a",b="@b")
        self.teach(seq.WEIGH,[(3,0)],seq.weight)
        journal = self.profile / "demonstrations.txt"
        before = journal.read_bytes()
        for fault in ("duplicate","missing rank","different rule","higher degree","different method"):
            with self.subTest(fault=fault):
                journal.write_bytes(before)
                state = json.loads(json.dumps(original))
                entry = state["library"][name]
                if fault == "duplicate":
                    # Eight distinct readings remain, but the saved record
                    # counts its first input twice to replace a lost holdout.
                    rows = [r for r in before.splitlines() if b"weigh 3 beams with 5 struts" not in r]
                    journal.write_bytes(b"\n".join(rows)+b"\n")
                    entry["examples"][-1] = entry["examples"][0]
                elif fault == "missing rank":
                    # Only the two held-out rows now have a nonzero a*b.
                    entry["examples"][3] = [[3,0],seq.weight(3,0)]
                elif fault == "different rule":
                    # Both interpreters agree on the fabricated branch.
                    head = ["op","head",[["v","x"]]]
                    entry["tree"] = ["if",["=",["v",0],["k",5]],["k",999],entry["tree"]]
                    entry["mind"] = ["op","ite",[["op","==",[head,["q",5]]],["q",999],entry["mind"]]]
                elif fault == "higher degree":
                    # Add a polynomial that vanishes at every observed a.
                    extra = ["v",0]
                    body = head = ["op","head",[["v","x"]]]
                    for i in range(1,5):
                        extra = ["*",extra,["-",["v",0],["k",i]]]
                        body = ["op","*",[body,["op","-",[head,["q",i]]]]]
                    entry["tree"] = ["+",entry["tree"],extra]
                    entry["mind"] = ["op","+",[entry["mind"],body]]
                else:
                    entry["method"] = "forward enumeration"
                self.append_snapshot(state)
                reply = self.chat("Cognition status","Imagine: weigh 5 beams with 4 struts",
                                  "Imagine: invoice 5 beams with 4 struts","Imagine: rate 5 grams with 4 struts")
                self.assertIn("Verified demonstration programs: 1",reply)
                self.assertEqual(reply.count("need a verified"),2)
                self.assertIn(f"Simulated prediction: {seq.rate(5,4)}.",reply)
        self.append_snapshot(original)
        self.assertEqual(self.chat("invoice 5 beams with 4 struts"),f"{seq.invoice(5,4)}\n")

    def test_sequence_requires_a_defined_inner_call_on_both_holdouts(self):
        # The second operation uses the intermediate only when b == 3.
        # A flattened expression can return 91 on the other branch
        # without ever computing the out-of-range first operation.
        def rate(a,b): return 3*(b-3)**2+2*(b-3)+7
        def apply(a,b): return 17*a+19 if rate(a,b)<8 else 91
        def invoice(a,b): return apply(seq.weight(a,b),b)
        self.teach(seq.WEIGH,seq.SOURCES,seq.weight)
        self.teach(seq.RATE,seq.SOURCES,rate)
        self.chat("weigh 7 beams with 4 struts","rate 7 grams with 4 struts")
        self.teach("apply {a} grams with {b} extras",
                   [(1,3),(3,3),(8,3),(5,2),(2,5),(3,0),(6,3),(3,4)],apply)
        self.assertEqual(self.chat("apply 7 grams with 4 extras"),"91\n")
        self.teach(seq.INVOICE,[(1,3),(2,3),(4,3),(3,1),(6,3),(7,4)],invoice)
        prompt = "invoice 7 beams with 4 struts"
        self.assertEqual(self.chat(prompt),"91\n")
        self.assertIn("Named operations: 4",self.chat("Cognition status"))
        self.teach(seq.INVOICE,[(601,4)],invoice)
        self.assertIn("Named operations: 3",self.chat("Cognition status"))
        self.assertIn("need a verified",self.chat("Imagine: "+prompt))
        self.assertIn("No verified program",self.chat(prompt))

    def test_sequence_explanations_simulation_and_inventory_use_actual_arguments(self):
        prompt = seq.INVOICE.format(a=5,b=4)
        self.teach(seq.INVOICE,seq.FEW,seq.invoice)
        self.assertIn("No verified program",self.chat(prompt))
        self.chat(*seq.sources())
        journal = self.profile/"demonstrations.txt"
        history = journal.read_bytes()
        snapshot = self.state()
        preview = self.chat("Compare models: "+prompt)
        self.assertIn("Prediction 16907",preview)
        self.assertIn("then [rate @result grams with @b struts]",preview)
        self.assertEqual(self.state(),snapshot)
        r = self.chat(prompt,"Why?")
        self.assertTrue(r.startswith("16907\n"))
        self.assertIn("weigh 5 beams with 4 struts = 126",r)
        self.assertIn("rate 126 grams with 4 struts = 16907",r)
        self.assertIn("Simulated prediction: 263.",self.chat(
            "Imagine: "+prompt+" | set weigh = 12"))
        self.assertIn("Simulated prediction: 132.",self.chat(
            "Imagine: "+prompt+" | set weigh = 8 | set @b = 3"))
        self.assertIn("Simulated prediction: 23.",self.chat(
            "Imagine: "+prompt+" | set rate = 23"))
        self.chat("Use invoice to estimate credits")
        goal = "Using our inventory, find the fewest beams from 1 to 8 for at least 16000 credits"
        r = self.chat("We have 8 beams","We have 4 struts",goal,"Why?")
        self.assertIn("5 beams, yielding 16907 credits",r)
        self.assertIn("rate 126 grams with 4 struts = 16907",r)
        self.assertEqual(journal.read_bytes(),history)
        self.chat("Example: rate 1 grams with 1 struts => 99")
        self.assertIn("need a verified",self.chat("Imagine: "+prompt))
        self.assertIn("cannot establish a minimum",self.chat(
            "We have 8 beams","We have 4 struts",goal))

    def test_sequence_can_feed_a_third_skill_and_share_a_source_at_different_inputs(self):
        self.chat(*seq.lesson())
        def tax(a,b): return 7*a+3*b*b+13
        self.teach("tax {a} credits with {b} struts",seq.SOURCES,tax)
        self.assertEqual(self.chat("tax 10 credits with 9 struts"),"326\n")
        self.teach("bill {a} beams with {b} struts",seq.FEW,lambda a,b:tax(seq.invoice(a,b),b))
        goal = "bill 5 beams with 4 struts"
        r = self.chat(goal,"Why?")
        self.assertTrue(r.startswith("118410\n"))
        self.assertIn("tax 16907 credits with 4 struts = 118410",r)
        self.assertIn("Simulated prediction: 1902.",self.chat("Imagine: "+goal+" | set weigh = 12"))
        # The rate operation is invoked twice on different arguments.
        self.teach("cost {a} beams with {b} struts",seq.FEW,
                   lambda a,b:seq.invoice(a,b)+seq.rate(a,b))
        cost = "cost 5 beams with 4 struts"
        r = self.chat(cost,"Why?")
        self.assertIn("rate 5 grams with 4 struts = 88",r)
        self.assertIn("rate 126 grams with 4 struts = 16907",r)
        self.assertIn("Simulated prediction: 351.",self.chat("Imagine: "+cost+" | set weigh = 12"))
        self.chat("Example: weigh 1 beams with 1 struts => 99")
        for name in (goal,cost):
            self.assertIn("need a verified",self.chat("Imagine: "+name))
        self.assertIn("Named operations: 2",self.chat("Cognition status"))

    def test_new_source_reopens_a_sequence_until_a_real_measurement_decides(self):
        rows = [(1,2),(2,3),(1,4),(4,3),(1,5)]
        prompt = seq.INVOICE.format(a=5,b=4)
        self.chat(*seq.sources(),*seq.examples(seq.INVOICE,rows,seq.invoice))
        self.assertEqual(self.chat(prompt),"16907\n")
        # These five examples have either a=1 or b=3.
        self.teach("mass {a} beams with {b} struts",seq.SOURCES,
                   lambda a,b:seq.weight(a,b)+(a-1)*(b-3))
        self.assertEqual(self.chat("mass 5 beams with 4 struts"),"130\n")
        self.assertIn("need a verified",self.chat("Imagine: "+prompt))
        preview = self.chat("Compare models: "+prompt)
        self.assertIn("Prediction 17963",preview)
        self.assertIn("Prediction 16907",preview)
        self.assertIn("candidate programs disagree",self.chat(prompt))
        question = self.state()["pending"][0]
        self.assertIn("Proposed test: "+question,preview)
        _,a,_,_,b,_ = question.split()
        reading = seq.invoice(int(a),int(b))
        self.assertEqual(self.chat("Discovery answer: "+str(reading)),"16907\n")
        self.assertEqual(self.chat(prompt),"16907\n")
        self.assertIsNone(self.state()["pending"])

    def test_sequence_needs_both_sources_and_a_complete_valid_route(self):
        self.chat(*seq.lesson())
        original = self.state()
        name = seq.INVOICE.format(a="@a",b="@b")
        first,second = original["library"][name]["call"][1]
        for call in (["then",[first,second],0,[1,0]],["then",[first,second],1,[0,1]],
                     ["then",[second,first],0,[0,1]],["then",[name,second],0,[0,1]],
                     ["then",[first,second],0,[-1,0]],["then",[first,second],0,[]],
                     ["then",[first,second],0,1],["then",[first,second],"x",[0,1]]):
            damaged = json.loads(json.dumps(original))
            damaged["library"][name]["call"] = call
            with (self.profile/"cognition.txt").open("a") as file:
                file.write("\n"+json.dumps(damaged)+"|end\n")
            self.assertIn("Named operations: 2",self.chat("Cognition status"))
            self.assertIn("need a verified",self.chat("Imagine: invoice 5 beams with 4 struts"))

    def test_sequence_composes_a_cycle_in_both_directions(self):
        self.teach(seq.WEIGH,seq.SOURCES,seq.weight)
        self.chat(seq.WEIGH.format(a=5,b=4))
        self.cycle_source()
        def rotate(a,b): return [17,4,13,8,21][(a+2*b)%5]
        points = seq.FEW+[(0,0),(2,5)]
        self.teach("label {a} boxes with {b} shifts",points,lambda a,b:seq.weight(rotate(a,b),b))
        self.assertEqual(self.chat("label 5 boxes with 4 shifts"),"267\n")
        self.teach("sort {a} boxes with {b} shifts",points,lambda a,b:rotate(seq.weight(a,b),b))
        goal = "sort 5 boxes with 4 shifts"
        r = self.chat(goal,"Why?")
        self.assertTrue(r.startswith("21\n"))
        self.assertIn("These inputs give position 4",r)
        self.assertIn("rotate 126 trays with 4 steps = 21",r)
        self.assertIn("Simulated prediction: 4.",self.chat("Imagine: "+goal+" | set weigh = 3"))
        self.assertIn("cannot simulate",self.chat("Imagine: "+goal+" | set weigh = -3"))

    def test_sequence_handles_reversed_inputs_and_rejects_a_wrong_holdout(self):
        self.chat(*seq.sources())
        def charge(a,b): return seq.rate(b,seq.weight(b,a))
        self.teach("charge {a} beams with {b} struts",seq.FEW,charge)
        r = self.chat("charge 5 beams with 4 struts","Why?")
        self.assertTrue(r.startswith(str(charge(5,4))+"\n"))
        self.assertIn("weigh 4 beams with 5 struts = 100",r)
        self.assertIn("rate 4 grams with 100 struts = 1127",r)
        self.teach(seq.INVOICE,seq.FEW,lambda a,b:seq.invoice(a,b)+int((a,b)==seq.FEW[-1]))
        self.assertIn("No verified program",self.chat(seq.INVOICE.format(a=5,b=4)))

    def test_retained_program_composition(self):
        p = "pack {a} crates with {b} extras"
        q = "ship {a} pallets with {b} bundles"
        points = [(2,3),(3,4),(4,2),(5,3),(6,4),(7,2)]
        self.teach(p,points,lambda a,b:(a+b)*b)
        self.assertEqual(self.chat(p.format(a=11,b=7)),"126\n")
        self.teach(q,points,lambda a,b:(a+b)*b+a)
        self.assertEqual(self.chat(q.format(a=11,b=7)),"137\n")
        self.assertEqual(self.chat(p.format(a=11,b=7)),"126\n")
        self.assertEqual(len(self.state()["library"]),2)

    def test_pending_question_restart(self):
        p = "mix {a} bags with {b} bins"
        # The diagonal is ambiguous: (a+a), (a+b), and (b+b) fit.
        # Flat demo learning handles this first; use a quadratic ambiguity
        # so the native discovery loop owns the pending question.
        self.teach(p,[(i,i) for i in range(1,7)],lambda a,b:(a+b)*b)
        r = self.chat(p.format(a=9,b=4))
        self.assertIn("candidate programs disagree",r)
        pending = self.state()["pending"]
        self.assertIn(pending[0],self.chat("What do you need?"))
        self.chat("Cancel")
        self.assertIsNone(self.state()["pending"])

    def test_replay_generations_retention_and_rollback(self):
        points = [(2,3),(3,4),(4,2),(5,3),(6,4),(7,2)]
        tasks = [("pack {a} crates with {b} extras",lambda a,b:(a+b)*b),
                 ("ship {a} pallets with {b} bundles",lambda a,b:(a+b)*b+a),
                 ("stack {a} boxes with {b} tiers",lambda a,b:(a+b)*b*a)]
        for p,fn in tasks:
            self.teach(p,points,fn)
            self.assertEqual(self.chat(p.format(a=11,b=7)),str(fn(11,7))+"\n")
        state = self.state()
        self.assertEqual(state["generation"],2)
        for record in state["policies"]:
            self.assertLess(record["after"],record["before"])
        self.assertIn("Restored",self.chat("Rollback cognition"))
        self.assertEqual(self.state()["generation"],1)
        for p,fn in tasks:
            self.assertEqual(self.chat(p.format(a=17,b=9)),str(fn(17,9))+"\n")
        self.assertIn("Restored",self.chat("Rollback cognition"))
        self.assertEqual(self.state()["generation"],0)
        self.assertIn("No earlier",self.chat("Rollback cognition"))

    def test_real_answer_resumes_saved_question(self):
        import re
        p = "mix {a} bags with {b} bins"
        self.teach(p,[(i,i) for i in range(1,7)],lambda a,b:(a+b)*b)
        r = self.chat(p.format(a=9,b=4))
        for _ in range(6):
            pending = self.state()["pending"]
            if pending is None:
                break
            a,b = map(int,re.findall(r"\d+",pending[0]))
            r = self.chat(str((a+b)*b))
        self.assertIsNone(self.state()["pending"])
        self.assertEqual(r,"52\n")
        self.assertEqual(self.chat(p.format(a=17,b=6)),"138\n")

    def test_cognition_record_recovery_preserves_verified_program(self):
        p = "pack {a} crates with {b} extras"
        self.teach(p,[(2,3),(3,4),(4,2),(5,3),(6,4),(7,2)],lambda a,b:(a+b)*b)
        self.assertEqual(self.chat(p.format(a=11,b=7)),"126\n")
        path = self.profile/"cognition.txt"
        with path.open("a") as f:
            f.write('\n{"version":1,"library":{},"generation":7}broken|end\n')
        before = path.read_bytes()
        self.assertIn("Verified demonstration programs: 1", self.chat("Cognition status"))
        self.assertIn("Simulated prediction: 90.", self.chat("Imagine: "+p.format(a=9,b=6)))
        self.assertEqual(path.read_bytes(), before)

    def test_cognition_record_save_round_trips_literal_escapes(self):
        label = {'a\\b"c':[r"one\ntwo", "one\ntwo", 'a"b', "x\\", "\r\t\b\f"]}
        self.append_snapshot({"version":1, "library":{}, "generation":3, "label":label})
        self.assertIn("Search procedure generation: 3.", self.chat("Cognition status"))
        self.assertIn("Curiosity off", self.chat("Curiosity off"))
        self.assertEqual(self.state()["label"], label)
        self.assertIn("Curiosity off", self.chat("Curiosity status"))

    def test_cognition_record_requires_a_complete_unambiguous_snapshot(self):
        path = self.profile/"cognition.txt"
        committed = b'{"version":1,"library":{},"generation":2} |end\r\n'
        bad = [
            '{"version":1,"generation":7}',
            '{"version":1,"generation":7,"library":[]}',
            '{"version":true,"generation":7,"library":{}}',
            '{"version":1,"generation":true,"library":{}}',
            '{"version":1,"generation":07,"library":{}}',
            '{"version":1,"generation":-1,"library":{}}',
            '{"version":1,"library":{},"generation":7,"generation":8}',
            '{"version":1,"library"={}}',
            '{"version":1,"library":{"a":null,"a":{}}}',
            '{"version":1,"library":{},"policy":{}}',
            '{"version":1,"library":{},"solver":[]}',
            '{"version":1,"library":{},"pending":"unfinished',
            r'{"version":1,"library":{},"pending":"\q"}',
            '{"version":1,"library":{},"pending":nuls}',
            '{"version":1,"library":{},"policy":[1,]}',
            '{"version":1,"library":{},"policy":' + '['*100 + ']'*100 + '}',
        ]
        damaged = "".join(line+"|end\n" for line in bad).encode()
        for prefix, generation in ((committed, 2), (b"", 0)):
            with self.subTest(generation=generation):
                path.write_bytes(prefix+damaged)
                self.assertIn(f"Search procedure generation: {generation}.", self.chat("Cognition status"))
                self.assertEqual(path.read_bytes(), prefix+damaged)
        # A fresh, complete old-format snapshot can still supersede the damage.
        path.write_bytes(committed+damaged)
        self.append_snapshot({"version":1, "library":{}})
        self.assertIn("Search procedure generation: 0.", self.chat("Cognition status"))

    def test_truncated_checkpoint_and_no_evidence_simulation(self):
        p = "pack {a} crates with {b} extras"
        self.teach(p,[(2,3),(3,4),(4,2),(5,3),(6,4),(7,2)],lambda a,b:(a+b)*b)
        self.assertEqual(self.chat(p.format(a=11,b=7)),"126\n")
        with (self.profile / "cognition.txt").open("a") as f:
            f.write('\n{"version":1')
        self.assertEqual(self.chat(p.format(a=13,b=8)),"168\n")
        self.assertIn("need a verified program", self.chat("Imagine: unknown 3 things with 4 parts"))

    def test_contradictory_observations_are_not_silently_discarded(self):
        p = "pack {a} crates with {b} extras"
        self.teach(p,[(2,3),(3,4),(4,2),(5,3),(6,4),(7,2)],lambda a,b:(a+b)*b)
        self.assertEqual(self.chat(p.format(a=11,b=7)),"126\n")
        self.chat("Example: "+p.format(a=2,b=3)+" => 99")
        self.assertIn("No verified program fits",self.chat(p.format(a=11,b=7)))
        self.assertIn("Verified demonstration programs: 0",self.chat("Cognition status"))

    def test_discovery_does_not_take_another_lessons_answer(self):
        p = "mix {a} bags with {b} bins"
        self.teach(p,[(i,i) for i in range(1,7)],lambda a,b:(a+b)*b)
        self.chat(p.format(a=9,b=4))
        pending = self.state()["pending"]
        r = self.chat("The sum of nells for 2 and 3 is 10.","24.")
        self.assertIn("Learned nells",r)
        self.assertEqual(self.state()["pending"],pending)

    def instrument(self,fn,name="packing"):
        folder=self.root/"examples/native/measurements"
        folder.mkdir(parents=True,exist_ok=True)
        points=[(2,3),(3,4),(4,2),(5,3),(6,4),(7,2),(8,5),(9,3),(10,6),(12,4)]
        text="pack @a crates with @b extras\n"+"\n".join(f"{a} {b} {fn(a,b)}" for a,b in points)+"\n"
        path=folder/(name+".pair")
        path.write_text(text)
        return path

    def chain_table(self,verb,points,fn):
        folder = self.root/"examples/native/measurements"
        folder.mkdir(parents=True,exist_ok=True)
        path = folder/(verb+".pair")
        path.write_text(verb+" @a beams with @b struts\n"+
                        "".join(f"{a} {b} {fn(a,b)}\n" for a,b in points))
        return path

    def learn_chain(self,second_table=False):
        def weight(a,b): return 3*a*a+2*a*b+b+7
        points = [(a,b) for a in range(7) for b in range(7)]
        source = self.chain_table("weigh",points,weight)
        # Sorted order begins with seven collinear settings. Eight arbitrary
        # reads from that prefix cannot determine the quadratic.
        reply = self.chat("weigh 8 beams with 9 struts")
        self.assertTrue(reply.endswith("352\n"),reply)
        self.assertEqual(reply.count("Measured pair/weigh"),8)
        self.assertNotIn("at 8 9:",reply)
        few = [(1,2),(2,3),(3,1),(4,3),(1,5)]
        for i,verb in enumerate(["wrap","ship","price","bill"],1):
            def fn(a,b): return weight(a,b)**2+(i-1)*weight(a,b)+7*i+1
            if second_table and i==1:
                self.chain_table(verb,few,fn)
            else:
                self.teach(verb+" {a} beams with {b} struts",few,fn)
            answer = self.chat(verb+" 5 beams with 4 struts")
            self.assertTrue(answer.endswith(f"{fn(5,4)}\n"),answer)
            entry = self.state()["library"][verb+" @a beams with @b struts"]
            self.assertEqual(entry["depth"],i)
            self.assertLessEqual(entry["effort"],8192)
        return source

    def test_four_levels_recheck_a_shared_ancestor_and_explain_the_result(self):
        table = self.learn_chain()
        prompt = "bill 3 beams with 6 struts"
        evidence = self.profile/"demonstrations.txt"
        before = evidence.read_bytes()
        reply = self.chat(prompt,"Why?")
        self.assertTrue(reply.startswith("6033\n"))
        for verb in ["weigh","wrap","ship","price","bill"]:
            self.assertEqual(reply.count(verb+" 3 beams with 6 struts ="),1)
        self.assertEqual(evidence.read_bytes(),before)

        # Reordering invalidates the fingerprint without changing the law.
        lines = table.read_text().splitlines()
        table.write_text("\n".join([lines[0],*reversed(lines[1:])])+"\n")
        self.assertIn("need a verified",self.chat("Imagine: "+prompt))
        self.assertEqual(evidence.read_bytes(),before)
        reply = self.chat(prompt)
        self.assertEqual(reply.count("Measured pair/weigh"),8)
        self.assertTrue(reply.endswith("6033\n"),reply)
        self.assertEqual(self.chat(prompt),"6033\n")

        # A new contradiction makes the entire chain unusable. Stop at
        # that first counterexample and never manufacture replacement data.
        self.chain_table("weigh",[(a,b) for a in range(7) for b in range(7)],
                         lambda a,b:3*a*a+2*a*b+b+8)
        reply = self.chat(prompt)
        self.assertEqual(reply.count("Measured"),1)
        self.assertIn("contradicts",reply)
        self.assertIn("No verified program",reply)
        self.assertNotIn("Measured",self.chat(prompt))
        self.assertIn("Named operations: 0",self.chat("Cognition status"))

    def test_one_read_budget_covers_all_ancestors_and_resumes_after_restart(self):
        table = self.learn_chain(second_table=True)
        for path in [table,table.with_name("wrap.pair")]:
            path.write_text(path.read_text()+"\n")
        prompt = "bill 5 beams with 4 struts"
        first = self.chat(prompt)
        self.assertEqual(first.count("Measured"),8)
        self.assertIn("5 remaining settings",first)
        self.assertNotIn("16283",first)
        # Saving an unrelated program must preserve the suspended chain
        # without making it executable on incomplete measurements.
        self.teach("pack {a} crates with {b} extras",[(2,3),(3,4),(4,2),(5,3),(6,4),(7,2)],lambda a,b:(a+b)*b)
        self.assertEqual(self.chat("pack 11 crates with 7 extras"),"126\n")
        self.assertIn("need a verified",self.chat("Imagine: "+prompt))
        second = self.chat(prompt)
        self.assertEqual(second.count("Measured"),5)
        self.assertNotIn("Measured pair/weigh",second)
        self.assertTrue(second.endswith("16283\n"),second)
        self.assertEqual(self.chat(prompt),"16283\n")

    def test_ambiguous_replacement_does_not_repair_a_chain(self):
        table = self.learn_chain()
        table.write_text(table.read_text()+"\n")
        table.with_name("other.pair").write_bytes(table.read_bytes())
        journal = self.profile/"demonstrations.txt"
        before = journal.read_bytes()
        answer = self.chat("bill 5 beams with 4 struts")
        self.assertNotIn("Measured",answer)
        self.assertIn("No verified program",answer)
        self.assertEqual(before,journal.read_bytes())

    def test_depth_is_recomputed_and_indirect_cycles_never_execute(self):
        self.learn_chain()
        state = self.state()
        for entry in state["library"].values():
            entry["depth"] = 0
        path = self.profile/"cognition.txt"
        with path.open("a") as f: f.write("\n"+json.dumps(state)+"|end\n")
        few = [(1,2),(2,3),(3,1),(4,3),(1,5)]
        def levy(a,b):
            w = 3*a*a+2*a*b+b+7
            return w*w+4*w+36
        self.teach("levy {a} beams with {b} struts",few,levy)
        self.assertIn("No verified program",self.chat("levy 5 beams with 4 struts"))
        self.assertEqual(self.chat("bill 5 beams with 4 struts"),"16283\n")
        # The compiled answers still fit, but the stored calls now form a loop.
        state["library"]["ship @a beams with @b struts"]["call"][1][1] = "bill @a beams with @b struts"
        with path.open("a") as f: f.write("\n"+json.dumps(state)+"|end\n")
        self.assertIn("Named operations: 2",self.chat("Cognition status"))
        self.assertIn("need a verified",self.chat("Imagine: bill 5 beams with 4 struts"))
        self.assertEqual(self.chat("wrap 5 beams with 4 struts"),"15884\n")

    def test_affine_alias_is_not_a_false_disagreement(self):
        def weight(a,b): return 3*a*a+2*a*b+b+7
        self.teach("weigh {a} beams with {b} struts",
                   [(0,0),(1,0),(0,1),(1,1),(2,0),(0,2),(4,3),(3,5)],weight)
        self.assertEqual(self.chat("weigh 5 beams with 4 struts"),"126\n")
        few = [(1,2),(2,3),(3,1),(4,3),(1,5)]
        self.teach("ship {a} beams with {b} struts",few,lambda a,b:5*weight(a,b)+11)
        self.assertEqual(self.chat("ship 5 beams with 4 struts"),"641\n")
        self.teach("bill {a} beams with {b} struts",few,lambda a,b:10*weight(a,b)+49)
        self.assertEqual(self.chat("bill 5 beams with 4 struts"),"1309\n")
        call = self.state()["library"]["bill @a beams with @b struts"]["call"]
        self.assertEqual(call,["use",["weigh @a beams with @b struts"],10,49])

    def test_goal_discovers_a_program_once_then_reuses_it_in_a_new_domain(self):
        self.instrument(lambda a,b:(a+b)*b)
        goal = "Find the fewest crates from 1 to 512 for at least 120 parcels"
        self.chat("Use pack to estimate parcels")
        self.assertIn("needs verification", self.chat("Learned quantities"))
        journal = self.profile/"demonstrations.txt"
        self.assertFalse(journal.exists())
        result = self.chat(goal, "What do you need?", "seven", "Why?")
        self.assertEqual(result.count("How many extras should I use?"), 2)
        self.assertIn("11 crates, yielding 126 parcels", result)
        self.assertIn("1 through 11 in order", result)
        self.assertIn("pack 11 crates with 7 extras gives 126 parcels", result)
        self.assertIn("examples in demonstrations.txt", result)
        reads = journal.read_text().count("instrument|")
        self.assertTrue(5 <= reads <= 8)
        self.assertEqual(reads, result.count("Measured pair/packing"))
        self.assertNotIn("pack 11 crates", journal.read_text())
        before = journal.read_bytes()
        self.assertIn("(verified)", self.chat("Learned quantities"))
        self.assertEqual(self.chat("pack 11 crates with 7 extras"), "126\n")
        transfer = self.chat("How many parcels from 7 extras and 11 crates?",
                             "Assume 2 labels per 1 parcels",
                             goal.replace("120 parcels","240 labels"), "Why?",
                             "Remember that result")
        self.assertIn("Estimated 126 parcels", transfer)
        self.assertIn("11 crates, yielding 252 labels", transfer)
        self.assertIn("126 parcels x (2 labels / 1 parcels)", transfer)
        self.assertIn("252 labels", self.chat("Recall labels"))
        self.assertNotIn("Measured", transfer)
        self.assertEqual(before, journal.read_bytes())

    def test_two_missing_programs_share_one_reading_budget(self):
        self.instrument(lambda a,b:(a+b)*b)
        scan = self.instrument(lambda a,b:a*b,"scan")
        scan.write_text(scan.read_text().replace("pack @a crates with @b extras",
                                                 "scan @a parcels with @b bands"))
        plan = ("Assume 3 bands","Assume 7 extras",
                "Find the fewest crates from 1 to 20 for at least 375 tickets")
        result = self.chat("Use pack to estimate parcels","Use scan to estimate tickets",*plan)
        self.assertIn("cannot establish a minimum",result)
        self.assertIn("Measured pair/packing",result)
        self.assertIn("Measured pair/scan",result)
        journal = self.profile/"demonstrations.txt"
        self.assertEqual(journal.read_text().count("instrument|"),8)
        self.assertEqual(result.count("Measured"),8)
        result = self.chat(*plan)
        self.assertNotIn("Measured pair/packing",result)
        self.assertIn("11 crates, yielding 378 tickets",result)
        self.assertNotIn("scan 126 parcels",journal.read_text())

    def test_lost_rate_keeps_reachable_units_without_probing_unrelated_programs(self):
        self.instrument(lambda a,b:(a+b)*b)
        self.chat("Use pack to estimate parcels",
                  "I counted 12 seats in 3 vans","I counted 20 seats in 5 vans",
                  "I counted 36 seats in 9 vans")
        result = self.chat("About how many seats?", "Assume 2 teams",
                           "Assume 3 vans per 1 teams","Why?",
                           "I counted 30 seats in 6 vans")
        self.assertIn("Estimated 24 seats",result)
        self.assertIn("I can derive teams, vans.",result)
        self.assertFalse((self.profile/"demonstrations.txt").exists())

    def test_new_examples_resume_only_the_matching_goal(self):
        points = [(2,3),(3,4),(4,2),(5,3),(6,4)]
        lessons = [f"Example: pack {a} crates with {b} extras => {(a+b)*b}" for a,b in points]
        r = self.chat(lessons[0],"Use pack to estimate parcels","Assume 7 extras",
                      "Find the fewest crates from 1 to 20 for at least 120 parcels",
                      "What do you need?","Example: scan 4 items with 3 bands => 12",
                      *lessons[1:],"Why?")
        self.assertIn("I need observed examples for pack",r)
        self.assertEqual(r.count("cannot establish a minimum"),4)
        self.assertIn("11 crates, yielding 126 parcels",r)
        self.assertIn("Checked 5 examples",r)

    def test_inventory_caps_search_and_keeps_stocks_and_assumptions_separate(self):
        self.instrument(lambda a,b:(a+b)*b)
        goal = "Using our inventory, find the fewest crates from 1 to 20 for at least 120 parcels"
        r = self.chat("Use pack to estimate parcels", "Assume 4 extras",
                      "I have 9 extras", "I have 13 crates",
                      "We have 10 crates", "We have 7 extras", "We expect 3 crates",
                      goal, "They just arrived", goal, "Why?",
                      "Using our inventory, how many parcels?",
                      "Using my inventory, how many parcels?",
                      "How many parcels from 11 crates?")
        self.assertIn("No modeled setting up to 10 crates", r)
        self.assertEqual(r.count("11 crates, yielding 126 parcels"), 1)
        self.assertIn("10 on hand plus 3 received gives 13 crates", r)
        self.assertIn("You reported 7 extras on hand.", r)
        self.assertIn("Estimated 140 parcels from inventory", r)
        self.assertIn("Estimated 198 parcels from inventory", r)
        self.assertIn("Estimated 60 parcels from the assumptions", r)
        self.assertIn("count of extras on hand", self.chat("We have 10 crates",goal))

    def test_quantities_follow_two_discoveries_and_withdraw_a_stale_source(self):
        table = self.instrument(lambda a,b:(a+b)*b)
        self.chat("Use pack to estimate parcels", "pack 11 crates with 7 extras")
        points = [(2,3),(3,4),(4,2),(5,3),(6,4),(7,2)]
        self.teach("scan {a} parcels with {b} bands",points,lambda a,b:a*b)
        goal = "Find the fewest crates from 1 to 20 for at least 375 tickets"
        turns = ("Assume 3 bands","Assume 7 extras",goal)
        result = self.chat("Use scan to estimate tickets", *turns, "Why?")
        self.assertIn("11 crates, yielding 378 tickets",result)
        self.assertIn("scan 126 parcels with 3 bands gives 378 tickets",result)
        table.unlink()
        blocked = self.chat(*turns)
        self.assertIn("cannot establish a minimum", blocked)
        self.assertNotIn("378 tickets",blocked)
        self.instrument(lambda a,b:(a+b)*a)
        refreshed = self.chat(*turns, "Why?")
        self.assertIn("Measured pair/packing", refreshed)
        self.assertIn("9 crates, yielding 432 tickets",refreshed)

    def test_unsafe_earlier_settings_and_late_conflicts_block_a_minimum(self):
        self.instrument(lambda a,b:(a+b)*b)
        self.chat("Use pack to estimate parcels", "pack 11 crates with 7 extras")
        goal = "Find the fewest crates from 1 to 20 for at least 1 parcels"
        r = self.chat("Assume 1 extras per 2 crates",goal)
        self.assertIn("whole counts", r)
        self.assertNotIn("smallest modeled",r)
        r = self.chat("Assume 7 extras", "Assume 8 pins",
                      "Assume 1 extras per 1 pins","Assume 2 labels per 1 parcels",
                      goal.replace("parcels","labels"))
        self.assertIn("conflicting values for labels", r)
        self.assertNotIn("smallest modeled", r)
        r = self.chat("Example: pack 10 crates with 6 extras => 0",
                      "Assume 7 extras",goal)
        self.assertIn("conflicting observations", r)
        self.assertNotIn("smallest modeled",r)

    def test_quantity_assignment_is_explicit_unambiguous_and_reversible(self):
        self.instrument(lambda a,b:(a+b)*b)
        self.chat("Example: pack 4 boxes with 2 inserts => 12")
        self.assertIn("Specify the full pattern", self.chat("Use pack to estimate parcels"))
        self.assertFalse((self.profile/"cognition.txt").exists())
        r = self.chat("Use pack @a crates with @b extras to estimate parcels",
                      "How many parcels?", "eleven", "seven")
        self.assertIn("Estimated 126 parcels",r)
        self.assertIn("Removed the estimate",self.chat("Forget estimate parcels"))
        self.assertIn("No quantity programs",self.chat("Learned quantities"))
        self.assertEqual(self.chat("pack 11 crates with 7 extras"),"126\n")

    def test_plan_reuses_competing_models_and_preserves_unrelated_questions(self):
        prompt = self.ambiguous_mix()
        self.assertIn("candidate programs disagree",self.chat(prompt))
        pending = self.state()["pending"]
        self.instrument(lambda a,b:(a+b)*b)
        goal = "Find the fewest crates from 1 to 20 for at least 120 parcels"
        r = self.chat("Use pack to estimate parcels",goal,"7")
        self.assertIn("First answer the outstanding observation",r)
        self.assertEqual(self.state()["pending"],pending)
        self.assertNotIn("instrument|",(self.profile/"demonstrations.txt").read_text())
        self.chat("Cancel")
        r = self.chat("Use mix to estimate batches","Assume 4 struts",
                      "Find the fewest beams from 1 to 12 for at least 50 batches",
                      "Example: mix 1 beams with 2 struts => 6","Last experiment")
        self.assertIn("candidate programs disagree",r)
        self.assertIn("9 beams, yielding 52 batches",r)
        self.assertIn("Observed: 6.",r)
        self.assertIsNone(self.state()["pending"])

    def action_world(self):
        folder = self.root/"examples/native"
        source = Path(__file__).resolve().parents[1]/"examples/native"
        for name in ("measurements/wattmeter.pair","benches/cargo-lift.bench",
                     "benches/outcomes.txt","benches/vent-fan.bench"):
            path = folder/name
            path.parent.mkdir(parents=True,exist_ok=True)
            path.write_bytes((source/name).read_bytes())
        self.lift = folder/"benches/cargo-lift.bench"
        self.meter = folder/"measurements/wattmeter.pair"
        self.probes = self.profile/"probes_cargo-lift.txt"
        self.query = ("Please raise the platform | minimize joules | 2 steps | "
                      "boost = 4 amps for 3 ticks | prime = 2 amps for 2 ticks | lift = 3 amps for 2 ticks")
        self.chat("Use meter to estimate joules")

    def test_action_cost_transfers_after_restart_and_reprices_without_writes(self):
        self.action_world()
        first = self.chat("meter 7 amps for 3 ticks?", "Why?")
        self.assertIn("147\n",first)
        self.assertIn("Measured pair/wattmeter",first)
        self.assertIn("last two reserved",first)
        self.assertIn("plan boost\n",self.chat("Please raise the platform"))
        journal = self.profile/"demonstrations.txt"
        before = journal.read_bytes()
        self.assertNotIn(b"meter 4 amps for 3 ticks",before)
        r = self.chat(self.query,"Why?")
        self.assertIn("plan prime lift\n",r)
        self.assertIn("8 + 18 = 26 joules.",r)
        self.assertIn("48 joules.",r)
        self.assertIn("outcome at reset then prime lift was 1",r)
        self.assertIn("demonstrations.txt",r)
        self.assertIn("cargo-lift.bench",r)
        self.assertEqual(before,journal.read_bytes())
        self.assertIn("1 prime lift",self.probes.read_text())
        self.assertNotIn("Measured pair",r)
        files = [journal,self.probes,self.profile/"cognition.txt"]
        saved = [p.read_bytes() for p in files]
        cheap = self.query.replace("4 amps","2 amps")
        r = self.chat("Imagine: "+cheap,"Why?")
        self.assertIn("plan boost\n",r)
        self.assertIn("12 joules.",r)
        self.assertIn("0 new readings",r)
        self.assertIn("plan prime lift",self.chat(self.query))
        self.assertEqual(saved,[p.read_bytes() for p in files])
        self.assertFalse((self.profile/"chat_neuron.log").exists())

    def test_action_cost_can_learn_on_demand_and_refuse_stale_evidence(self):
        self.action_world()
        self.assertIn("need a verified cost rule",self.chat("Imagine: "+self.query))
        self.assertFalse((self.profile/"demonstrations.txt").exists())
        self.assertFalse(self.probes.exists())
        r = self.chat(self.query)
        self.assertIn("Measured pair/wattmeter",r)
        self.assertIn("plan prime lift",r)
        self.assertNotIn("1 boost",self.probes.read_text().splitlines())
        observations = self.probes.read_bytes()
        cheap = self.query.replace("4 amps","2 amps")
        self.assertIn("need a recorded outcome",self.chat("Imagine: "+cheap))
        self.assertEqual(observations,self.probes.read_bytes())
        self.lift.write_text(self.lift.read_text().replace("lift top","lift ground"))
        self.assertIn("need a recorded outcome",self.chat("Imagine: "+self.query))
        self.assertIn("plan boost",self.chat(self.query))
        saved = self.probes.read_bytes()
        self.meter.write_text(self.meter.read_text()+"\n")
        self.assertIn("need a verified cost rule",self.chat(self.query))
        self.assertEqual(saved,self.probes.read_bytes())

    def test_action_cost_compares_every_prefix_against_independent_enumeration(self):
        self.action_world()
        # From reset the first boost wins, as does any lift immediately
        # following prime. Compute all possible answers independently.
        self.chat("meter 7 amps for 3 ticks")
        labels = ["boost","prime","lift"]
        traces = [p for n in range(4) for p in product(labels,repeat=n)]
        winners = [p for p in traces if "boost" in p or "prime lift" in " ".join(p)]
        for a,b,c in product([0,2,3,9],[0,1,3],[0,1,3]):
            settings = dict(zip(labels,[(a,1),(b,2),(c,2)]))
            costs = {name:x*x*y for name,(x,y) in settings.items()}
            def total(path):
                return sum(costs[name] for name in path)
            best = min(winners,key=total)
            # Reverse the fields so a tie must follow the bench order.
            fields = [f"{name} = {x} amps for {y} ticks" for name,(x,y) in reversed(settings.items())]
            q = "Plan goal 1 for cargo lift | minimize joules | 3 steps | "+" | ".join(fields)
            with self.subTest(settings=settings):
                r = self.chat(q)
                self.assertEqual(r.splitlines()[0],"plan "+" ".join(best))
                self.assertIn(f"steps: {total(best)} joules.",r)
        self.assertIn("No action needed",self.chat(q.replace("goal 1","goal 0")))

    def test_action_cost_blocks_incomplete_settings_and_unpriced_alternatives(self):
        self.action_world()
        for bad in [self.query.replace("prime =","boost ="),self.query.replace("lift =","go ="),
                    self.query.replace("3 amps for 2 ticks","2 ticks for 3 amps"),self.query.rsplit("|",1)[0],
                    self.query.replace("4 amps","1000001 amps")]:
            self.assertIn("one setting for each",self.chat(bad))
        self.assertIn("512 traces",self.chat(self.query.replace("2 steps","6 steps")))
        self.assertIn("1 to 6 steps",self.chat(self.query.replace("2 steps","0 steps")))
        self.assertFalse((self.profile/"demonstrations.txt").exists())
        self.chat("meter 7 amps for 3 ticks")
        self.assertIn("unambiguous cost",self.chat(self.query.replace("4 amps","900 amps")))
        self.assertFalse(self.probes.exists())
        tied = self.query.replace("4 amps for 3","2 amps for 5").replace("3 amps for 2","2 amps for 3")
        self.assertIn("plan boost\n",self.chat(tied))
        self.chat("Forget estimate joules")
        self.assertIn("Assign a cost rule",self.chat(self.query))

    def test_action_cost_rechecks_composed_sources_and_sourced_conflicts(self):
        self.action_world()
        self.chat(*seq.lesson(),"Use invoice to estimate credits")
        q = ("Plan goal 1 for cargo lift | minimize credits | 2 steps | boost = 5 beams with 4 struts"
             " | prime = 1 beams with 2 struts | lift = 2 beams with 3 struts")
        r = self.chat(q,"Why?")
        self.assertIn("plan prime lift",r)
        self.assertIn(f"{seq.invoice(1,2)+seq.invoice(2,3)} credits.",r)
        self.assertIn("weigh",r)
        before = self.probes.read_bytes()
        self.chat("Example: weigh 0 beams with 0 struts => 987")
        self.assertIn("need a verified cost rule",self.chat(q))
        self.assertEqual(before,self.probes.read_bytes())
        (self.profile/"research.kb").write_text(
            "For cargo lift, starting from reset, what is the outcome before any events? ||| 1 ||| manual ||| page 2\n")
        r = self.chat(self.query)
        self.assertIn("Sources disagree",r)
        self.assertNotIn("Minimum estimated",r)

    def test_action_cost_requires_matching_sensor_calibration(self):
        self.action_world()
        self.chat("meter 7 amps for 3 ticks")
        q = ("Please make the ribbon flutter | minimize joules | 2 steps"
             " | power = 2 amps for 3 ticks | open = 3 amps for 2 ticks")
        sensor = self.profile/"sensor_vent-fan.txt"
        self.assertIn("need a saved sensor calibration",self.chat("Imagine: "+q))
        self.assertFalse(sensor.exists())
        r = self.chat(q,"Why?")
        self.assertIn("Matched channel 2",r)
        self.assertIn("plan power open",r)
        self.assertIn("30 joules.",r)
        self.assertIn("plan power open",self.chat("Imagine: "+q))
        self.assertIn("Reused channel 2",self.chat("Please make the ribbon flutter"))
        # The bench bytes still match, but channel one reports "blocked"
        # as a success. A read-only simulation cannot repair the record.
        original = sensor.read_bytes()
        sensor.write_bytes(b"0" + original[1:])
        self.assertIn("need a saved sensor calibration",self.chat("Imagine: "+q))
        self.assertEqual(sensor.read_bytes(),b"0" + original[1:])
        repaired = self.chat(q,"Why?")
        self.assertIn("Matched channel 2",repaired)
        self.assertIn("plan power open",repaired)
        self.assertEqual(sensor.read_bytes(),original)
        sensor.unlink()
        self.assertIn("need a saved sensor calibration",self.chat("Imagine: "+q))
        self.assertFalse(sensor.exists())

    def test_bench_rejects_a_changed_reading_with_the_right_source_stamp(self):
        self.action_world()
        self.assertIn("plan prime lift",self.chat(self.query))
        original = self.probes.read_bytes()
        damaged = original.replace(b"\n0 prime\n",b"\n1 prime\n")
        self.assertNotEqual(damaged,original)
        self.probes.write_bytes(damaged)
        for prefix in ("Imagine: ", ""):
            reply = self.chat(prefix+self.query)
            self.assertIn("Sources disagree",reply)
            self.assertNotIn("Minimum estimated",reply)
            self.assertEqual(self.probes.read_bytes(),damaged)
        self.probes.write_bytes(original)
        self.assertIn("plan prime lift",self.chat("Imagine: "+self.query))

    def test_future_paths_match_exhaustive_sequences_in_both_directions(self):
        # Use known laws and enumerate complete sequences independently of
        # Pi's prefix search. The first optimum in product order wins ties.
        for index,(u,k,v) in enumerate(product((1,2,3),(6,11),(1,2))):
            self.fresh_profile(str(index))
            def law(state,amount):
                return u*state+17+k*amount-v*amount*amount
            pattern = "grow {a} buds with {b} drops"
            if index % 2:
                pattern = "give {b} drops to {a} buds"
            self.teach(pattern,seq.SOURCES,law)
            question = "Compare futures: "+pattern.format(a=7,b="0 to 3")
            for (steps,budget),goal in product([(3,4),(4,6)],["maximize","minimize"]):
                with self.subTest(rule=(u,k,v),steps=steps,goal=goal):
                    runs = []
                    for actions in product(range(4),repeat=steps):
                        if sum(actions) > budget:
                            continue
                        states = [7]
                        for action in actions:
                            states.append(law(states[-1],action))
                        runs.append((list(actions),states))
                    choose = max if goal == "maximize" else min
                    expected = choose(runs,key=lambda run:run[1][-1])
                    r = self.chat(f"{question} | {steps} steps | budget {budget} | {goal}","Why?")
                    self.assertIn(f"Worst modeled final result: {expected[1][-1]}.",r)
                    paths = re.findall(r"Inputs (\[.*?\]) give states (\[.*?\])",r)
                    self.assertEqual([(json.loads(a),json.loads(s)) for a,s in paths],[expected])
                    for first in range(4):
                        value = choose(s[-1] for a,s in runs if a[0] == first)
                        self.assertIn(f"Spend {first} first. Next {law(7,first)}. Final {value}.",r)

    def future_rivals(self):
        # Both source laws agree on the diagonal. Their first observations
        # can either separate them or leave both possible.
        def f(a,b): return a-6*b+b*b+16
        def g(a,b): return a*b-5*b+16
        for name,rule in [("alpha",f),("beta",g)]:
            self.teach(name+" {a} cells with {b} feed",seq.SOURCES,rule)
            self.assertEqual(self.chat(name+" 4 cells with 1 feed"),"15\n")
        self.teach("mix {a} cells with {b} feed",[(i,i) for i in range(5)],f)
        return (f,g),"Compare futures: mix 1 cells with 0 to 3 feed | 2 steps | budget 3 | maximize"

    def test_future_decisions_use_only_readings_available_at_the_time(self):
        rules,query = self.future_rivals()
        fixed = max(min(f(f(1,a),b) for f in rules)
                    for a,b in product(range(4),repeat=2) if a+b <= 3)
        self.assertEqual(fixed,27)
        r = self.chat(query,"Why?")
        self.assertIn("Spend 0 first. Next 16 or 17. Final 33 to 49.",r)
        self.assertIn("Inputs [0, 3] give states [1, 16, 49].",r)
        self.assertIn("Inputs [0, 0] give states [1, 17, 33].",r)
        # If both predict 12 we cannot choose different second actions
        # based on a hidden law. Optimizing each in isolation would give 28.
        self.assertEqual(min(max(f(12,b) for b in range(3)) for f in rules),28)
        self.assertEqual(max(min(f(12,b) for f in rules) for b in range(3)),23)
        self.assertIn("Spend 1 first. Next 12. Final 23.",r)
        self.assertIn("Spend 2 first. Next 8 or 9. Final 19 to 25.",r)
        self.assertIn("Spend 3 first. Next 4 or 8. Final 16 to 24.",r)
        # Enumerate complete two-rule policies, disallowing distinct
        # follow-ups when the first observation is indistinguishable.
        f,g = rules
        policies = []
        for a,b,c in product(range(4),repeat=3):
            x,y = f(1,a),g(1,a)
            if a+max(b,c) <= 3 and (x != y or b == c):
                policies.append((f(x,b),g(y,c)))
        best_floor = max(map(min,policies))
        best_ceiling = min(map(max,policies))
        self.assertEqual((best_floor,best_ceiling),(33,20))
        self.assertIn(f"Worst modeled final result: {best_floor}.",r)
        r = self.chat(query.replace("maximize","minimize"))
        self.assertIn("Best first step: mix 1 cells with 2 feed.",r)
        self.assertIn(f"Worst modeled final result: {best_ceiling}.",r)

    def test_future_replans_from_the_actual_reading_and_stops_if_refuted(self):
        for observed,amount,result in [(16,3,49),(17,0,33),(99,None,None)]:
            self.fresh_profile(str(observed))
            _,query = self.future_rivals()
            r = self.chat(query,"Example: mix 1 cells with 0 feed => "+str(observed),"Why?")
            if amount is None:
                self.assertIn("ruled out every simulated branch",r)
                self.assertIn("No verified program",r)
                self.assertEqual(r.count("Best first step"),1)
            else:
                self.assertIn("matched a simulated branch",r)
                self.assertIn(f"Best first step: mix {observed} cells with {amount} feed.",r)
                self.assertIn(f"Worst modeled final result: {result}.",r)
                self.assertIn("1 program fitting 6 observations",r)
            journal = (self.profile/"demonstrations.txt").read_text()
            self.assertEqual(journal.count("answer|mix "),6)

    def test_future_leaves_learning_instruments_and_pending_questions_alone(self):
        _,query = self.future_rivals()
        self.assertIn("candidate programs disagree",self.chat("mix 1 cells with 0 feed"))
        ask = self.state()["pending"][0]
        self.assertEqual(ask,"mix 0 cells with 2 feed")
        table = self.root/"examples/native/measurements/mix.pair"
        table.parent.mkdir(parents=True)
        table.write_text("mix @a cells with @b feed\n0 2 8\n1 0 17\n")
        def snapshot():
            return {f.name:f.read_bytes() for f in self.profile.iterdir() if f.is_file()}
        before = snapshot()
        r = self.chat(query,"Why?","What do you need?")
        self.assertIn("Worst modeled final result: 33.",r)
        self.assertIn(ask,r)
        self.assertEqual(before,snapshot())
        table.unlink()
        # A single explicit observation can answer both requests.
        query = query.replace("1 cells with 0 to 3","0 cells with 2 to 2").replace("budget 3","budget 4")
        r = self.chat(query,f"Example: {ask} => 8","Last experiment")
        self.assertIn("17\nThat matched a simulated branch.",r)
        self.assertIn("Best first step: mix 8 cells with 2 feed.",r)
        self.assertIn("Observed: 8.",r)
        self.assertIsNone(self.state()["pending"])
        self.assertEqual((self.profile/"demonstrations.txt").read_text().count(ask),1)

    def test_future_rechecks_the_sources_of_composed_rules(self):
        self.chat(*seq.lesson())
        query = "Compare futures: invoice 5 beams with 1 to 4 struts | 1 step | budget 4 | maximize"
        self.assertIn("Worst modeled final result: 16907.",self.chat(query))
        self.chat("Example: weigh 0 beams with 0 struts => 987")
        self.assertIn("No verified program",self.chat(query))

    def test_future_reserves_later_costs_and_rejects_stale_measurements(self):
        table = self.instrument(lambda a,b:(a+b)*b)
        self.assertIn("126",self.chat("pack 11 crates with 7 extras"))
        query = "Compare futures: pack 2 crates with 2 to 4 extras | 2 steps | budget 5 | maximize"
        r = self.chat(query,"Why?")
        self.assertIn("Inputs [3, 2] give states [2, 15, 34].",r)
        self.assertNotIn("Spend 4 first",r)
        journal = self.profile/"demonstrations.txt"
        before = journal.read_bytes()
        table.write_text(table.read_text()+"\n")
        self.assertIn("I need 5 to 128 observations",self.chat(query))
        self.assertEqual(before,journal.read_bytes())

    def test_future_bounds_apply_to_every_feasible_branch(self):
        query = "Compare futures: grow 2 buds with 0 to 3 drops | 6 steps | budget 18 | maximize"
        self.assertIn("observations",self.chat(query))
        self.teach("grow {a} buds with {b} drops",seq.SOURCES,lambda a,b:a+7*b*b+3*b+4)
        r = self.chat(query,"Why?")
        self.assertIn("5460 model steps",r)
        self.assertIn("Worst modeled final result: 458.",r)
        self.assertIn("exceeds 8192",self.chat(query.replace("0 to 3","0 to 7")))
        self.assertIn("minimum input",self.chat(query.replace("0 to 3","4 to 5")))
        # A minimizing search must still refuse the out-of-range maximum.
        bad = query.replace("2 buds","999940 buds").replace("maximize","minimize")
        self.assertIn("No recommendation",self.chat(bad))
        for part,replacement in [("0 to 3","0 to 8"),("0 to 3","3 to 1"),("0 to 3","3"),
                                 ("2 buds","1 to 2 buds"),("6 steps","0 steps"),("6 steps","7 steps"),
                                 ("budget 18","budget -1"),("maximize","other"),("0 to 3","-1 to 3")]:
            self.assertIn("Use Compare futures",self.chat(query.replace(part,replacement)))
        self.chat("Example: grow 0 buds with 0 drops => 0")
        self.assertIn("No verified program",self.chat(query))
        self.fresh_profile("too-many")
        self.ambiguous_mix()
        self.assertIn("model search reached its limit",self.chat(
            "Compare futures: mix 1 beams with 1 to 3 struts | 2 steps | budget 4 | maximize"))

    def teach_invoice_with_competing_rates(self):
        # Generate the rival solver through real lessons. Its comparison
        # against each polynomial depends on the exact journal inputs.
        for commands in seq.competing_rate_lessons():
            self.chat(*commands)
        self.assertIsNotNone(self.state()["solver"]["rates"])

    def test_curiosity_and_live_answers_refresh_only_verified_sources(self):
        self.teach_invoice_with_competing_rates()
        invoice = "invoice 5 beams with 4 struts"
        trace = "Trace prediction: " + invoice
        inventory = ("Use invoice to estimate credits", "I have 5 beams", "I have 4 struts",
                     "Using my inventory, how many credits?")
        for example, request in [
            ("weigh 3 beams with 0 struts => 34", (invoice,)),
            ("rate 3 grams with 0 struts => 20", inventory),
        ]:
            self.chat("Example: " + example)
            before = self.state()
            current = json.loads(self.chat(trace))
            self.assertEqual(current["answer"], 16907)
            self.assertIn("Simulated prediction: 16907.", self.chat("Imagine: " + invoice))
            self.assertEqual(self.state(), before)
            self.assertIn("16907", self.chat(*request))
            self.assertEqual(json.loads(self.chat(trace)), current)
        self.chat("Example: weigh 3 beams with 0 struts => 999")
        self.assertNotIn("16907", self.chat(invoice))
        self.assertIn("cannot verify", self.chat(trace))

    def test_curiosity_checks_recent_predictions_before_sleep(self):
        # A real night worker starts after the reading. Use the same temporary
        # checkout across restarts, with no instruments from the distribution.
        root = Path(__file__).resolve().parents[1]
        for folder in ("src", "examples/native"):
            shutil.copytree(root/folder, self.root/folder,
                            ignore=shutil.ignore_patterns("measurements", "golden"))
        for folder in ("out", "tools"):
            (self.root/folder).mkdir()
        shutil.copy2(root/"tools/profile_checkpoint.py", self.root/"tools")
        compiler = "pic.exe" if sys.platform == "win32" else "pic"
        shutil.copy2(root/"seed"/compiler, self.root/"out")
        (self.profile/"pi.genome").write_text(
            "days 1\nattempts 0\ncap 40\nshards 1\ndreams 0\nnightwords 0\n")

        def night(*turns):
            output = self.chat(*turns, timeout=120)
            self.assertRegex(output, r"Job \d+ \(mind\) done\.")
            return output

        def readings():
            return [line.split("|")[1] for line in journal.read_text().splitlines()
                    if line.startswith("instrument|")]

        self.teach_invoice_with_competing_rates()
        journal = self.profile/"demonstrations.txt"
        with ProfileStore(self.root).session():
            # Keep an older prediction on a different source. Each call
            # reopens the checkpoint in a fresh native chat process.
            self.chat("weigh 5 beams with 4 struts", "invoice 5 beams with 4 struts")
            folder = self.chain_table("weigh", [(5,4)], seq.weight).parent
            rates = folder/"rate.pair"
            rates.write_text("rate @a grams with @b struts\n5 4 88\n126 4 16907\n55 3 3375\n")
            self.chain_table("aaa", [(0,0)], lambda a,b: 7)
            before = journal.read_bytes()
            self.assertNotIn("Measured", night("Curiosity off", "Sleep"))
            self.assertEqual(journal.read_bytes(), before)

            first = night("Curiosity on", "Sleep")
            self.assertIn("Measured pair/rate at 126 4: 16907.", first)
            self.assertIn("I predicted 16907 for 'rate 126 grams with 4 struts' as one step in 'invoice 5 beams with 4 struts'.", first)
            self.assertEqual(readings(), ["rate 126 grams with 4 struts"])
            checked = json.loads(self.chat("Recheck prediction"))
            self.assertEqual((checked["status"], checked["outcome"]), ("refreshed", "unobserved"))
            episodes = self.profile/"pi_episodes.txt"
            self.assertIn("chat:invoice @a beams with @b struts", episodes.read_text())
            original = rates.read_bytes()
            rates.write_bytes(original+b"\n")
            self.assertEqual(json.loads(self.chat("Recheck prediction"))["status"], "withdrawn")
            rates.write_bytes(original)

            # The invoice now has different support. Do not prioritize its
            # old trace even though the final setting has become available.
            self.chain_table("invoice", [(5,4),(3,3)], lambda a,b: 999)
            second = night("Live a day")
            self.assertIn("Measured pair/weigh at 5 4: 126.", second)
            self.assertEqual(json.loads(self.chat("Recheck prediction 2"))["outcome"], "confirmed")
            self.assertEqual(readings(), ["rate 126 grams with 4 struts", "weigh 5 beams with 4 struts"])
            self.assertIn("chat:invoice @a beams with @b struts", episodes.read_text())

            # With both the final and intermediate settings available, a
            # fresh prediction tests the final one, even when it is wrong.
            self.assertEqual(self.chat("invoice 3 beams with 3 struts"), "3375\n")
            third = night("Sleep")
            self.assertIn("Measured pair/invoice at 3 3: 999.", third)
            self.assertIn("ruled out every prediction [3375]", third)
            self.assertEqual(readings(), ["rate 126 grams with 4 struts", "weigh 5 beams with 4 struts",
                                         "invoice 3 beams with 3 struts"])
            self.assertNotIn("chat:invoice @a beams with @b struts", episodes.read_text())
            checked = json.loads(self.chat("Recheck prediction"))
            self.assertEqual((checked["outcome"], checked["readings"]), ("refuted", [999]))

    def test_curiosity_generalizes_before_any_request_for_a_prediction(self):
        # The only teaching turns in each fresh profile are the same three
        # examples. Simulation cannot acquire evidence or fit a new rule.
        points = [(a,b) for a in range(7) for b in range(7)]
        held = [(8,9),(11,7),(13,8)]
        for u in (2,3,5):
            for v in (1,2,3,4):
                def law(a,b): return u*a*a+v*a*b+2*b+7
                for enabled in (False,True):
                    with self.subTest(u=u,v=v,enabled=enabled):
                        self.fresh_profile(f"loom-{u}-{v}-{enabled}")
                        self.chain_table("loom",points,law)
                        if not enabled: self.chat("Curiosity off")
                        result = self.teach("loom {a} beams with {b} struts",seq.SOURCES[:3],law)
                        journal = self.profile/"demonstrations.txt"
                        before = journal.read_bytes()
                        self.assertEqual(before.count(b"instrument|"),5 if enabled else 0)
                        self.assertEqual(result.count("Measured"),5 if enabled else 0)
                        queries = [f"Imagine: loom {a} beams with {b} struts" for a,b in held]
                        answers = self.chat(*queries).splitlines()
                        self.assertEqual(len(answers),len(held))
                        for (a,b),answer in zip(held,answers):
                            if enabled: self.assertIn(f"Simulated prediction: {law(a,b)}.",answer)
                            else: self.assertIn("need a verified",answer)
                        self.assertEqual(journal.read_bytes(),before)

    def test_curiosity_finishes_a_lesson_without_a_question_and_transfers_it(self):
        table = self.chain_table("weigh",[(a,b) for a in range(7) for b in range(7)],seq.weight)
        lessons = seq.examples(seq.WEIGH,seq.SOURCES[:3],seq.weight)
        self.assertNotIn("Measured",self.chat(*lessons[:2]))
        result = self.chat(lessons[2])
        self.assertEqual(result.count("Measured pair/weigh"),5)
        self.assertIn("verified a rule from 8 observations",result)
        name = seq.WEIGH.format(a="@a",b="@b")
        entry = self.state()["library"][name]
        self.assertEqual(entry["method"],"learned polynomial")
        self.assertEqual(len({tuple(xs) for xs,y in entry["examples"]}),8)
        self.assertIsNone(self.state()["pending"])
        journal = self.profile/"demonstrations.txt"
        before = journal.read_bytes()
        self.assertEqual(before.count(b"instrument|"),5)
        self.assertNotIn(b"weigh 9 beams",before)
        self.assertIn("Simulated prediction: 326.",self.chat("Imagine: weigh 9 beams with 4 struts"))
        self.assertEqual(self.chat("weigh 9 beams with 4 struts"),"326\n")
        self.assertEqual(journal.read_bytes(),before)
        self.assertFalse((self.profile/"chat_neuron.log").exists())
        self.teach(seq.RATE,seq.SOURCES,seq.rate)
        self.chat("rate 8 grams with 7 struts")
        self.teach(seq.INVOICE,seq.FEW,seq.invoice)
        self.assertEqual(self.chat("invoice 5 beams with 4 struts"),"16907\n")
        table.write_text(table.read_text()+"\n")
        self.assertIn("need a verified",self.chat("Imagine: invoice 5 beams with 4 struts"))

    def test_curiosity_selects_the_same_test_before_seeing_either_answer(self):
        # Identical settings and prior observations, different hidden labels.
        # A diagonal reading cannot distinguish the two explanations.
        for result,expected in [(6,52),(3,117)]:
            with self.subTest(reading=result):
                self.fresh_profile(f"split-{result}")
                self.chat("Curiosity off")
                self.ambiguous_mix()
                self.chain_table("mix",[(0,0),(1,2),(8,8)],
                                 lambda a,b:result if a!=b else 2*a*a)
                self.chat("Curiosity on")
                r = self.chat("Example: mix 7 beams with 7 struts => 98")
                self.assertEqual(r.count("Measured"),1)
                self.assertIn(f"Measured pair/mix at 1 2: {result}.",r)
                log = self.chat("What did you learn?")
                self.assertIn("Separating competing rules.",log)
                predictions = json.loads(log.split("Predicted ")[1].split(". Source")[0])
                self.assertEqual(set(predictions),{2,3,4,6,8})
                self.assertEqual(self.chat("mix 9 beams with 4 struts"),f"{expected}\n")
                self.assertIsNone(self.state()["pending"])

    def test_curiosity_counts_inferred_arithmetic_before_reading(self):
        # On squares the second input and exact division agree. The new
        # setting can confirm either, refute both or make division unsafe.
        for a,b,y,expected in [(8,2,4,[2,4]),(8,2,3,[2,4]),(49,7,7,[7]),(8,0,0,None)]:
            with self.subTest(a=a,b=b,y=y):
                self.fresh_profile(f"pack-{a}-{b}-{y}")
                self.teach("pack {a} beams with {b} struts",[(i*i,i) for i in range(1,6)],lambda a,b:b)
                if (a,b) == (8,2):
                    self.assertIn("disagree",self.chat("Compare models: pack 8 beams with 2 struts"))
                self.chain_table("pack",[(a,b)],lambda a,b:y)
                reply = self.chat("Example: pack 36 beams with 6 struts => 6")
                records = (self.profile/"demonstrations.txt").read_text()
                if expected is None:
                    self.assertIn("could not verify the predictions",reply)
                    self.assertNotIn("instrument|",records)
                    continue
                self.assertEqual(records.count("instrument|"),1)
                self.assertIn(f"Measured pair/pack at {a} {b}: {y}.",reply)
                log = self.chat("What did you learn?")
                predictions = json.loads(log.split("Predicted ")[1].split(". Source")[0])
                self.assertCountEqual(predictions,expected)
                self.assertEqual("ruled out every prediction" in reply,y not in expected)

    def test_curiosity_skips_an_instrument_that_cannot_separate_the_models(self):
        self.ambiguous_mix()
        self.chain_table("mix",[(0,0),(8,8)],lambda a,b:(a+b)*b)
        result = self.chat("Example: mix 7 beams with 7 struts => 98","Cognition status")
        self.assertNotIn("Measured",result)
        self.assertIn("Verified demonstration programs: 0",result)
        self.assertIn("Pending observation: 0",result)
        self.assertIn("candidate programs disagree",self.chat("mix 9 beams with 4 struts"))

    def disputed_square(self,offset):
        # Both weigh - 7 and score - offset fit charge on the diagonal.
        # Elsewhere charge may be 3 or 4, so its square minus 4 is 5 or 12.
        diagonal = [(i,i) for i in range(1,6)]
        self.teach(seq.WEIGH,seq.SOURCES,seq.weight)
        self.assertEqual(self.chat("weigh 5 beams with 4 struts"),"126\n")
        self.teach("charge {a} beams with {b} struts",diagonal,lambda a,b:seq.weight(a,b)-7)
        self.assertEqual(self.chat("charge 1 beams with 0 struts"),"3\n")
        self.teach("score {a} beams with {b} struts",seq.SOURCES,
                   lambda a,b:seq.weight(a,b)+a-b-7+offset)
        self.assertEqual(self.chat("score 5 beams with 4 struts"),f"{120+offset}\n")
        preview = self.chat("Compare models: charge 1 beams with 0 struts")
        for y in (3,4): self.assertIn(f"Prediction {y},",preview)
        return "square {a} beams with {b} struts",diagonal,lambda a,b:(seq.weight(a,b)-7)**2-4

    def test_curiosity_checks_the_named_source_before_opening_a_setting(self):
        pattern,points,law = self.disputed_square(7)
        self.teach(pattern,points[:4],law)
        self.chain_table("square",[(1,0)],law)
        reply = self.teach(pattern,points[4:],law)
        self.assertIn("could not verify the predictions",reply)
        self.assertNotIn("Predicted [5]",self.chat("What did you learn?"))
        journal = self.profile/"demonstrations.txt"
        self.assertNotIn("instrument|",journal.read_text())
        self.assertNotIn("square @a beams with @b struts",self.state()["library"])
        self.chat("Example: charge 0 beams with 1 struts => 1")
        self.assertIn("Measured pair/square at 1 0: 5.",self.teach(pattern,[(6,6)],law))
        self.assertIn("Predicted [5]",self.chat("What did you learn?"))
        self.assertEqual(journal.read_text().count("instrument|"),1)
        self.assertIn("Simulated prediction: 5.",self.chat("Imagine: square 1 beams with 0 struts"))

    def test_trial_defers_a_disputed_source_but_can_separate_top_level_rules(self):
        # With zero offset, charge*charge, score*charge and score*score
        # all fit. Only test them after checking charge at the actual inputs.
        pattern,points,law = self.disputed_square(0)
        self.teach(pattern,points,law)
        goal = "square 1 beams with 0 struts"
        journal = self.profile/"demonstrations.txt"
        before = journal.read_bytes()
        self.assertIn("cannot verify",self.chat("Compare models: "+goal))
        self.assertIn("I need",self.chat(goal))
        self.assertIsNone(self.state()["pending"])
        self.chain_table("square",[(1,0)],law)
        self.assertIn("I need",self.chat(goal))
        self.assertIn("No completed",self.chat("Last experiment"))
        self.assertEqual(before,journal.read_bytes())
        self.chat("Example: charge 0 beams with 1 struts => 1")
        self.assertEqual(self.chat(goal),"Measured pair/square at 1 0: 5.\n5\n")
        self.assertIn("Remaining predictions for "+goal+": 5.",self.chat("Last experiment"))
        self.assertEqual(journal.read_text().count("instrument|"),1)

    def test_curiosity_preserves_prior_comparison_and_pending_question(self):
        prompt = self.ambiguous_mix()
        self.assertIn("candidate programs disagree",self.chat(prompt))
        pending = self.state()["pending"]
        self.chain_table("weigh",seq.SOURCES,seq.weight)
        self.assertNotIn("Measured",self.chat(*seq.examples(seq.WEIGH,seq.SOURCES[:3],seq.weight)))
        self.assertEqual(pending,self.state()["pending"])
        self.assertEqual(self.chat("Discovery answer: 6"),"52\n")
        report = self.chat("Last experiment")
        self.assertIn("Observed: 6.",report)
        self.assertIn("Curiosity:",self.chat(*seq.examples(seq.WEIGH,[(1,1)],seq.weight)))
        self.assertEqual(self.chat("Last experiment"),report)
        self.assertIsNone(self.state()["pending"])

    def test_curiosity_defers_after_eight_reads_and_resumes_without_duplicates(self):
        def cubic(a,b): return 2*a**3+4*b**3+a*b+37
        self.chain_table("weigh",[(a,b) for a in range(7) for b in range(7)],cubic)
        lessons = seq.examples(seq.WEIGH,seq.SOURCES[:3],cubic)
        r = self.chat(*lessons)
        self.assertEqual(r.count("Measured pair/weigh"),8)
        self.assertIn("eight-reading limit",r)
        self.assertIn("need a verified",self.chat("Imagine: weigh 9 beams with 4 struts"))
        self.assertNotIn("Measured",self.chat(lessons[-1]))
        r = self.chat(*seq.examples(seq.WEIGH,[(8,9)],cubic))
        self.assertEqual(r.count("Measured pair/weigh"),1)
        self.assertIn("verified a rule",r)
        self.assertEqual(self.chat("weigh 9 beams with 4 struts"),f"{cubic(9,4)}\n")
        lines = (self.profile/"demonstrations.txt").read_text().splitlines()
        readings = [line.split("|")[1] for line in lines if line.startswith("instrument|")]
        self.assertEqual(len(set(readings)),9)

    def test_curiosity_never_guesses_between_sources_or_over_conflicting_evidence(self):
        self.chain_table("weigh",seq.SOURCES,seq.weight)
        copy = self.root/"examples/native/measurements/duplicate.pair"
        copy.write_bytes(copy.with_name("weigh.pair").read_bytes())
        self.assertNotIn("Measured",self.chat(*seq.examples(seq.WEIGH,seq.SOURCES[:3],seq.weight)))
        copy.unlink()
        self.assertNotIn("Measured",self.chat("Example: weigh 1 beams with 0 struts => 999"))
        self.assertNotIn("instrument|",(self.profile/"demonstrations.txt").read_text())
        self.assertIn("conflicting observations",self.chat("weigh 9 beams with 4 struts"))

    def test_curiosity_switch_survives_restart_and_leaves_explicit_requests_available(self):
        self.instrument(lambda a,b:(a+b)*b)
        self.assertIn("Curiosity on",self.chat("Curiosity status"))
        self.assertIn("Curiosity off",self.chat("Curiosity off"))
        self.assertIn("Curiosity off",self.chat("Curiosity status"))
        r = self.chat("Example: pack 2 crates with 3 extras => 15",
                      "Example: pack 3 crates with 4 extras => 28",
                      "Example: pack 4 crates with 2 extras => 12")
        self.assertNotIn("Measured",r)
        self.assertNotIn("instrument|",(self.profile/"demonstrations.txt").read_text())
        self.assertIn("Measured pair/packing",self.chat("pack 11 crates with 7 extras"))
        self.assertIn("Curiosity off",self.chat("Curiosity status"))
        self.chat("Curiosity on")
        self.assertIn("Curiosity on",self.chat("Curiosity status"))

    def test_autonomous_instrument_learning_and_reuse(self):
        self.instrument(lambda a,b:(a+b)*b)
        self.assertIn("pair/packing",self.chat("List instruments"))
        result=self.chat("pack 11 crates with 7 extras?")
        self.assertIn("Measured pair/packing",result)
        self.assertTrue(result.endswith("126\n"),result)
        self.assertLessEqual(result.count("Measured"),8)
        self.assertEqual(self.chat("pack 13 crates with 8 extras?"),"168\n")
        history=(self.profile/"demonstrations.txt").read_text()
        self.assertNotIn("pack 11 crates with 7 extras",history)
        self.assertNotIn("pack 13 crates with 8 extras",history)
        self.assertIn("instrument|",history)
        self.assertIn("pair/packing",self.chat("What did you learn?"))

    def test_on_demand_measurements_are_available_to_worked_formulas_immediately(self):
        goal = "pack 9 beams with 3 struts"
        for name, points, answer in [
            ("several", [(2,2),(10,3),(7,5),(6,5),(8,9),(1,7),(11,13)], "12"),
            ("one", [(3,5)], "12"),
            ("dispute", [(2,2)], "Two or more calculations fit"),
        ]:
            with self.subTest(name=name):
                self.fresh_profile(name)
                self.chain_table("pack", points, lambda a,b:a+b)
                self.chat("Example: lift 2 bags with 3 boxes => 2 * 3",
                          "Example: join 2 crates with 3 boxes => 2 + 3")
                reply = self.chat(goal)
                readings = [line for line in reply.splitlines() if line.startswith("Measured pair/")]
                self.assertTrue(readings)
                self.assertEqual(len(readings), len(set(readings)))
                self.assertIn(answer, reply.splitlines()[-1])
                self.assertEqual(self.chat(goal).strip(), reply.splitlines()[-1])
                if name == "several":
                    # A worked formula authorizes speech only. A request for a
                    # program cannot spend the budget repeating old readings.
                    journal = self.profile/"demonstrations.txt"
                    before = journal.read_bytes()
                    result = self.chat("Use pack to estimate parcels",
                                       "How many parcels from 9 beams and 3 struts?")
                    self.assertNotIn("Estimated ", result)
                    self.assertEqual(journal.read_bytes(), before)
                    self.assertNotIn("Simulated prediction:", self.chat("Imagine: "+goal))

    def test_exact_division_after_automatic_measurements_needs_no_second_question(self):
        points = [(a*b,b) for a,b in [(1,7),(10,3),(11,6),(2,2),(6,5),(7,5),(8,9),(4,13)]]
        self.chain_table("pack", points, lambda a,b:a//b)
        prompt = "pack 9 beams with 3 struts"
        first = self.chat(prompt)
        self.assertIn("Measured pair/pack", first)
        self.assertTrue(first.endswith("3\n"), first)
        self.assertEqual(self.chat(prompt), "3\n")
        self.assertNotIn("Simulated prediction:", self.chat("Imagine: "+prompt))

    def test_changed_instrument_invalidates_old_evidence(self):
        self.instrument(lambda a,b:(a+b)*b)
        self.assertTrue(self.chat("pack 11 crates with 7 extras").endswith("126\n"))
        self.instrument(lambda a,b:(a+b)*a)
        result=self.chat("pack 11 crates with 7 extras")
        self.assertIn("Measured pair/packing",result)
        self.assertTrue(result.endswith("198\n"),result)

    def test_pair_replay_checks_the_pattern_setting_and_value_under_a_live_stamp(self):
        self.chain_table("weigh",seq.SOURCES,seq.weight)
        self.chat(*(f"Read instrument pair/weigh | {a} {b}" for a,b in seq.SOURCES))
        journal = self.profile/"demonstrations.txt"
        original = journal.read_bytes()
        query = "Compare models: weigh 5 beams with 4 struts"
        self.assertIn("Prediction 126",self.chat(query))
        stamp = original.decode().split("|")[2]
        for name,shift,bias in (("other",0,0),("weigh",1,0),("weigh",0,2)):
            with self.subTest(name=name,shift=shift,bias=bias):
                rows = [f"instrument|{name} {a+shift} beams with {b} struts|{stamp}|{seq.weight(a,b)+bias}|end"
                        for a,b in seq.SOURCES]
                damaged = ("\n".join(rows)+"\n").encode()
                journal.write_bytes(damaged)
                reply = self.chat(query.replace("weigh",name))
                self.assertIn("I need between 5 and 128 observations",reply)
                self.assertEqual(journal.read_bytes(),damaged)
        # A shorter lesson cannot borrow another question's stamp to
        # teach the direct arithmetic path either.
        journal.write_bytes((f"instrument|pack 2 crates with 3 extras|{stamp}|5|end\n"
                             f"instrument|pack 3 crates with 4 extras|{stamp}|7|end\n").encode())
        self.assertNotEqual(self.chat("pack 11 crates with 7 extras"),"18\n")
        self.assertIn("I need a two-input example or instrument",self.chat("Use pack to estimate parcels"))
        journal.write_bytes(original)
        self.assertIn("Prediction 126",self.chat(query))

    def test_ambiguous_instrument_binding_does_not_measure(self):
        self.instrument(lambda a,b:(a+b)*b,"packing")
        self.instrument(lambda a,b:(a+b)*a,"competing")
        self.assertNotIn("Measured",self.chat("pack 11 crates with 7 extras"))
        self.assertFalse((self.profile/"demonstrations.txt").exists())

    def test_probe_budget_and_shared_manual_read(self):
        self.instrument(lambda a,b:a**3+b**3)
        result=self.chat("pack 11 crates with 7 extras")
        self.assertLessEqual(result.count("Measured"),8)
        self.assertIn("No verified program fits",result)
        self.assertIn("source:",self.chat("Read instrument pair/packing | 2 3"))
        self.assertIn("instrument|pack 2 crates with 3 extras",(self.profile/"demonstrations.txt").read_text())

    def test_night_words_are_checked_and_cycles_are_rejected(self):
        # A self reference must not recurse; a wrong body is not evidence.
        words=[[["w",0,[["p",0]]],"L","I"],[["q",999],"L","I"]]
        (self.profile/"pi_vocab.txt").write_text("\n".join(map(json.dumps,words)))
        p="pack {a} crates with {b} extras"
        self.teach(p,[(2,3),(3,4),(4,2),(5,3),(6,4),(7,2)],lambda a,b:(a+b)*b)
        self.assertEqual(self.chat(p.format(a=11,b=7)),"126\n")

    def test_flat_calculations_respect_instrument_counterexamples(self):
        self.instrument(lambda a,b:(a+b)*b)
        self.teach("pack {a} crates with {b} extras",[(2,3),(3,4)],lambda a,b:a+b)
        result=self.chat("pack 11 crates with 7 extras", "Read instrument pair/packing | 2 3", "pack 11 crates with 7 extras")
        self.assertTrue(result.startswith("18\n"),result)
        self.assertIn("No verified program fits",result)
        self.assertEqual(result.count("18\n"),1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
