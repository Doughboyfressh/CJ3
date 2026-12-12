"""Generated inverse routines, tested through ordinary native chat.

The Python side supplies final task families only after the procedures are
frozen. It neither supplies inverse routines nor changes promotion scores.
"""
from fractions import Fraction
from itertools import combinations, product
from pathlib import Path
import json
import random
import shutil
import subprocess
import sys
import tempfile
import sequence_lessons as seq
import unittest

CHAT = Path(sys.argv.pop(1) if len(sys.argv)>1 else "out/chat").resolve()
CHECK = Path(sys.argv.pop(1) if len(sys.argv)>1 else "out/procedurecheck").resolve()
POINTS = [(2,3),(3,4),(4,2),(5,3),(6,4),(7,2)]
RATE_POINTS = [(1,5),(6,1),(2,7),(5,2),(3,8),(7,3),(1,6),(8,1)]
QUOTE = "quote {a} boxes with {b} extras"


def quote(a,b):
    return min(17*a+4*b,5*a+13*b)


def rate_lesson(n):
    groups=[[(1,6),(1,4),(2,5)],[(3,4),(1,1),(4,3)],[(7,3),(5,2),(3,1)],[(5,1),(7,1),(11,2)]]
    points=[x for group in zip(*groups[:n]) for x in group]
    if n==3:
        points.extend([(7,2),(10,3)])
    def price(a,b):
        rates=[23*a+3*b,13*a+8*b,9*a+16*b,7*a+24*b]
        return min(rates[:3]) if n==3 else max(36*(a+b)-r for r in rates)
    name="freight" if n==3 else "capacity"
    return name+" {a} cases with {b} labels",price,points+[(1,8),(8,1)]


class LearningProcedures(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name)
        self.profile=self.root/".pi-profile"
        self.profile.mkdir()
        (self.profile/"active").write_text("1\n")

    def chat(self,*lines):
        r=subprocess.run([CHAT],input="\n".join(lines)+"\n",cwd=self.root,
                         capture_output=True,text=True,timeout=45,check=True)
        return r.stdout.removesuffix("Goodbye. I know 0 facts.\n")

    def teach(self,pattern,fn,points=POINTS):
        return self.chat(*(f"Example: {pattern.format(a=a,b=b)} => {fn(a,b)}" for a,b in points))

    def state(self):
        return json.loads((self.profile/"cognition.txt").read_text().strip().splitlines()[-1][:-4])

    def test_sequences_transfer_to_fresh_arguments_in_both_slots(self):
        # Same two previously learned skills and five target observations
        # in each profile. The three evaluation inputs never enter a lesson.
        for u in (2,3,5):
            for v in (1,2,3,4):
                for slot in (0,1):
                    with self.subTest(u=u,v=v,slot=slot):
                        for file in ("cognition.txt","demonstrations.txt"):
                            (self.profile/file).unlink(missing_ok=True)
                        def target(a,b):
                            w = seq.weight(a,b,u)
                            return seq.rate(w,b,v) if slot==0 else seq.rate(a,w,v)
                        self.chat(*seq.sources(u,v),*seq.examples(seq.INVOICE,seq.FEW,target))
                        questions = [seq.INVOICE.format(a=a,b=b) for a,b in seq.FRESH]
                        answers = [str(target(a,b)) for a,b in seq.FRESH]
                        journal = self.profile/"demonstrations.txt"
                        before = journal.read_bytes()
                        self.assertEqual(self.chat(questions[0]),answers[0]+"\n")
                        saved = self.state()["library"][seq.INVOICE.format(a="@a",b="@b")]
                        self.assertEqual(saved["call"],["then",[
                            seq.WEIGH.format(a="@a",b="@b"),
                            seq.RATE.format(a="@a",b="@b")],0,[slot,1-slot]])
                        self.assertLessEqual(saved["effort"],8192)
                        self.assertEqual(self.chat(*questions[1:]).splitlines(),answers[1:])
                        self.assertEqual(journal.read_bytes(),before)

    def test_sequence_partial_search_cannot_choose_a_winner(self):
        self.chat(*seq.sources(),*seq.examples(seq.INVOICE,seq.FEW,seq.invoice))
        def search(cap):
            r = subprocess.run([CHECK,"sequence",seq.INVOICE.format(a="@a",b="@b"),str(cap)],
                               cwd=self.root,capture_output=True,text=True,check=True,timeout=45)
            return json.loads(r.stdout)
        # Two distinct source orders, two inner permutations, two destination
        # slots, and two choices of which original argument to carry.
        complete = search(16)
        self.assertEqual(len(complete[0]),1)
        self.assertEqual(complete[1],16)
        self.assertEqual(search(15),[[],15,"budget exhausted"])

    def generations(self,n=2):
        tasks=[("pack {a} crates with {b} extras",lambda a,b:(a+b)*b),
               ("ship {a} pallets with {b} bundles",lambda a,b:(a+b)*b+a)]
        for p,fn in tasks[:n]:
            self.teach(p,fn)
            self.assertEqual(self.chat(p.format(a=11,b=7)),str(fn(11,7))+"\n")
        self.assertEqual(self.state()["solver"]["generation"],n)

    def paired_generation(self):
        self.generations()
        lessons=[("price {a} parts with {b} fees",lambda a,b:19*a+b),
                 ("fill {a} bins with {b} layers",lambda a,b:(a+23)*b)]
        evidence=self.profile/"demonstrations.txt"
        for i,(pattern,fn) in enumerate(lessons):
            self.teach(pattern,fn)
            before=evidence.read_bytes()
            self.assertEqual(self.chat(pattern.format(a=11,b=7)),str(fn(11,7))+"\n")
            self.assertEqual(before,evidence.read_bytes())
            self.assertEqual(self.state()["solver"]["generation"],2+i)
        return self.state()["solver"]

    def layered_generation(self,n=5):
        self.paired_generation()
        tasks=[("tally",lambda a,b:17*a-11*b),
               ("charge",lambda a,b:7*a-13*b+29),
               ("grade",lambda a,b:8*a*a-5*a*b+11*b+17)]
        journal=self.profile/"demonstrations.txt"
        for generation,(verb,fn) in enumerate(tasks[:n-2],3):
            pattern=verb+" {a} beams with {b} struts"
            points=POINTS+([(3,7)] if generation==5 else [])
            self.teach(pattern,fn,points)
            before=journal.read_bytes()
            goal=pattern.format(a=5,b=4)
            if generation>3:
                # The read-only preview cannot promote a new solver.
                snapshot=self.state()
                self.assertIn("No verified program",self.chat("Compare models: "+goal))
                self.assertEqual(self.state(),snapshot)
            self.assertEqual(self.chat(goal),str(fn(5,4))+"\n")
            self.assertEqual(before,journal.read_bytes())
            self.assertEqual(self.state()["solver"]["generation"],generation)
        return self.state()["solver"]

    def rates_generation(self,n=3):
        self.layered_generation(n)
        return self.promote_rates(n)

    def promote_rates(self,n):
        self.teach(QUOTE,quote,RATE_POINTS)
        journal=self.profile/"demonstrations.txt"
        before=journal.read_bytes()
        state=self.state()
        goal=QUOTE.format(a=9,b=4)
        self.assertIn("No verified program",self.chat("Compare models: "+goal))
        self.assertIn("No verified program",self.chat(
            "Compare futures: quote 2 boxes with 1 to 3 extras | 2 steps | budget 4 | minimize"))
        self.assertEqual(self.state(),state)
        self.assertEqual(self.chat(goal),"97\n")
        self.assertEqual(before,journal.read_bytes())
        s=self.state()["solver"]
        self.assertEqual(s["generation"],n+1)
        return s

    def test_competing_rates_synthesis_selection_and_search_rollback(self):
        s=self.rates_generation(5)
        h=s["history"][-1]
        self.assertEqual(h["added"],"rates")
        self.assertIsNone(h["rates"])
        self.assertEqual(s["rates"],h["body"])
        before,after=h["before"],h["after"]
        self.assertEqual(after["teacher"],"tally @a beams with @b struts")
        self.assertNotIn(QUOTE.format(a="@a",b="@b"),h["library"])
        self.assertEqual(before["trial"],after["trial"])
        self.assertEqual(before["solved"],[1]*13+[0,0])
        self.assertEqual(after["solved"],[1]*15)
        self.assertEqual(before["costs"][:13],after["costs"][:13])
        self.assertGreater(15*before["effort"],13*after["effort"])
        self.assertLessEqual(max(after["costs"]),8192)
        self.assertIn("Competing rates use the two-row procedure twice",self.chat("Search procedures"))
        self.assertIn("Selection tasks 13 -> 15/15",self.chat("What did you learn?"))
        r=self.chat("quote 9 boxes with 4 extras","Why?")
        self.assertIn("the smaller of",r)
        self.assertIn("values 169 and 97",r)
        self.assertIn("generated competing rates",r)
        self.assertEqual(self.chat("quote 3 boxes with 4 extras"),"67\n")
        entry=self.state()["library"][QUOTE.format(a="@a",b="@b")]
        self.assertEqual(len(entry["fit"]),4)
        for row in entry["fit"]:
            self.assertIn(row,entry["examples"][:-2])
        self.assertLessEqual(entry["effort"],8192)
        result=subprocess.run([CHECK,"rates",QUOTE.format(a="@a",b="@b")],
                              cwd=self.root,capture_output=True,text=True,check=True,timeout=45)
        checks=json.loads(result.stdout)
        self.assertTrue(checks["reproduced"])
        self.assertEqual(after["synthesis"],checks["attempts"])
        self.assertEqual(checks["short"],[None,checks["attempts"]-1])
        self.assertEqual(checks["fits"],1)
        self.assertEqual(checks["spent"],45)
        self.assertEqual(checks["limited"],[[],8192,"budget exhausted"])
        journal=self.profile/"demonstrations.txt"
        evidence=journal.read_bytes()
        query="Compare futures: quote 2 boxes with 1 to 3 extras | 2 steps | budget 4 | minimize"
        self.assertIn("Inputs [1, 1] give states [2, 23, 128].",self.chat(query,"Why?"))
        self.assertIn("generation 5",self.chat("Rollback search"))
        self.assertIsNone(self.state()["solver"].get("rates"))
        self.assertEqual(self.state()["solver"]["layers"],s["layers"])
        self.assertEqual(self.state()["library"],h["library"])
        self.assertIn("No verified program",self.chat("quote 9 boxes with 4 extras"))
        self.assertEqual(self.chat("grade 11 beams with 7 struts"),"677\n")
        self.assertEqual(journal.read_bytes(),evidence)

    def test_competing_rates_frozen_transfer_across_all_feature_pairs(self):
        # Generate new tasks only after promotion. Each task gets its own
        # copy of the same unmodified profile. The final questions use
        # coordinates outside both the lesson grid and the probe grid.
        frozen=self.rates_generation()
        source=self.profile
        pattern="bill {a} parcels with {b} labels"
        final=[(11,17),(2,19),(19,2),(13,13),(12,14),(14,1),(1,23)]
        def features(a,b):
            return 1,a,b,a*a,a*b,b*b
        for i,j in combinations(range(6),2):
            # Choose a crossover with enough distinct directions on both sides.
            gap=9
            if i==0 or (i,j) in [(1,3),(1,4),(2,4),(2,5)]:
                gap=45
            if i==0 and j in (3,5):
                gap=189
            def sides(a,b):
                values=features(a,b)
                u,v=values[i],values[j]
                return (4+i+gap)*u+(2-j)*v,(4+i)*u+(11-j)*v
            groups=[{},{}]
            for a,b in product(range(1,11),repeat=2):
                values=features(a,b)
                direction=Fraction(values[i],values[j])
                x,y=sides(a,b)
                if x!=y:
                    groups[x<y].setdefault(direction,(a,b))
            points=[pt for pair in zip(*(list(g.values())[:4] for g in groups)) for pt in pair]
            self.assertEqual(len(points),8)
            for op in (min,max):
                with self.subTest(features=(i,j),op=op.__name__):
                    self.root=Path(self.temp.name)/f"{i}-{j}-{op.__name__}"
                    self.profile=self.root/".pi-profile"
                    shutil.copytree(source,self.profile)
                    def law(a,b): return op(*sides(a,b))
                    self.teach(pattern,law,points if op is min else points[::-1])
                    reply=self.chat(pattern.format(a=9,b=7))
                    if "candidate programs disagree" in reply:
                        ask=self.state()["pending"][0]
                        a,b=[int(word) for word in ask.split() if word.isdigit()]
                        self.assertNotIn((a,b),final)
                        reply=self.chat("Discovery answer: "+str(law(a,b)))
                    self.assertEqual(reply,str(law(9,7))+"\n")
                    state=self.state()
                    self.assertEqual(state["solver"],frozen)
                    entry=state["library"][pattern.format(a="@a",b="@b")]
                    self.assertEqual(entry["method"],"generated competing rates")
                    self.assertLessEqual(entry["effort"],8192)
                    actual=self.chat(*(pattern.format(a=a,b=b) for a,b in final))
                    self.assertEqual(actual.splitlines(),[str(law(a,b)) for a,b in final])

    def mixed_lesson(self,pattern="mixed {a} parcels with {b} labels"):
        points=[(2,1),(1,2),(3,1),(1,3),(3,2),(1,4),(4,1),(1,5)]
        self.teach(pattern,lambda a,b:min(17*a*b-3*b*b,8*a*b+6*b*b),points)
        return pattern

    def test_competing_rates_resolve_a_polynomial_rival_only_from_evidence(self):
        self.rates_generation()
        pattern=self.mixed_lesson()
        journal=self.profile/"demonstrations.txt"
        before=journal.read_bytes()
        goal=pattern.format(a=11,b=2)
        preview=self.chat("Compare models: "+goal)
        self.assertIn("Prediction 272, test reading 9",preview)
        self.assertIn("Prediction 200, test reading 0",preview)
        self.assertIn("mixed 0 parcels with 0 labels?",self.chat(goal))
        self.assertEqual(before,journal.read_bytes())
        self.assertNotIn(pattern.format(a="@a",b="@b"),self.state()["library"])
        self.assertEqual(self.chat("Discovery answer: 0"),"200\n")
        self.assertEqual(self.chat("mixed 2 parcels with 11 labels"),"11\n")
        self.assertIn("Observed: 0.",self.chat("Last experiment"))
        self.chat("Example: "+goal+" => 999")
        self.assertIn("need a verified",self.chat("Imagine: "+goal))

    def test_new_rates_reopen_a_cached_polynomial_before_use(self):
        self.layered_generation(3)
        pattern=self.mixed_lesson()
        goal=pattern.format(a=11,b=2)
        name=pattern.format(a="@a",b="@b")
        self.assertEqual(self.chat(goal),"272\n")
        self.assertEqual(self.state()["library"][name]["method"],"learned polynomial")
        child="wrapped 11 bins with 2 pins"
        self.teach("wrapped {a} bins with {b} pins",lambda a,b:3*(9-9*a+17*a*b-3*b*b)+5)
        self.assertIn("operation composition",self.chat(child,"Why?"))
        # An independent polynomial should stay usable during the dispute.
        self.teach("weigh {a} beams with {b} struts",lambda a,b:3*a*a+2*a*b+b+7,
                   [(0,0),(1,0),(0,1),(1,1),(2,0),(0,2),(4,3),(3,5)])
        other="weigh 5 beams with 4 struts"
        self.assertEqual(self.chat(other),"126\n")
        self.promote_rates(3)
        self.chat("Example: "+other+" => 126")
        state=self.state()
        self.assertIn("Simulated prediction: 126",self.chat("Imagine: "+other))
        self.assertEqual(self.state(),state)
        self.assertEqual(self.chat(other),"126\n")
        checked=self.state()["library"]["weigh @a beams with @b struts"]
        self.assertIn([[5,4],126],checked["examples"])
        # Another lesson supports the polynomial, but says nothing about
        # this question. It must not silently resolve the original dispute.
        self.mixed_lesson("copy {a} parcels with {b} extras")
        self.chat("Example: copy 0 parcels with 0 extras => 9")
        self.assertEqual(self.chat("copy 11 parcels with 2 extras"),"272\n")
        journal=self.profile/"demonstrations.txt"
        before=journal.read_bytes()
        trial=self.profile/"cognition.txt"
        snapshot=trial.read_bytes()
        preview=self.chat("Compare models: "+goal)
        self.assertIn("Prediction 272, test reading 9",preview)
        self.assertIn("Prediction 200, test reading 0",preview)
        future="Compare futures: mixed 11 parcels with 2 to 2 labels | 1 step | budget 2 | maximize"
        self.assertIn("Final 200 to 272.",self.chat(future))
        for prompt in (goal,child):
            self.assertIn("need a verified",self.chat("Imagine: "+prompt))
        self.assertIn("Simulated prediction: 126",self.chat("Imagine: "+other))
        self.assertEqual(trial.read_bytes(),snapshot)
        question="mixed 0 parcels with 0 labels?"
        self.assertIn(question,self.chat(goal))
        self.assertEqual(journal.read_bytes(),before)
        self.assertEqual(self.chat("Discovery answer: 9"),"272\n")
        self.assertIn([[0,0],9],self.state()["library"][name]["examples"])
        self.assertIn("Simulated prediction: 821",self.chat("Imagine: "+child))
        journal.write_bytes(before)
        self.assertIn("need a verified",self.chat("Imagine: "+goal))
        self.assertIn("need a verified",self.chat("Imagine: "+child))
        self.assertIn(question,self.chat(goal))
        # Return to exactly the same evidence and answer via a quantity goal.
        trial.write_bytes(snapshot)
        objective="Find the fewest parcels from 4 to 20 for at least 250 tickets"
        result=self.chat("Use mixed to estimate tickets","Assume 2 labels",objective,"Discovery answer: 0")
        self.assertIn(question,result)
        self.assertNotIn("11 parcels, yielding 272",result)
        self.assertIn("15 parcels, yielding 264",result)
        self.assertEqual(self.chat(goal),"200\n")
        self.assertIn("need a verified",self.chat("Imagine: "+child))
        # Rolling back the procedure cannot erase the deciding observation.
        evidence=journal.read_bytes()
        self.assertIn("generation 3",self.chat("Rollback search"))
        self.assertEqual(journal.read_bytes(),evidence)
        self.assertIn("need a verified",self.chat("Imagine: "+goal))

    def test_competing_rates_survive_a_later_layer_and_its_rollback(self):
        s=self.rates_generation()
        self.teach("charge {a} beams with {b} struts",lambda a,b:7*a-13*b+29)
        self.assertEqual(self.chat("charge 11 beams with 7 struts"),"15\n")
        h=self.state()["solver"]["history"][-1]
        self.assertEqual(h["added"],"layer")
        self.assertEqual(h["after"]["solved"],[1]*13)
        self.assertEqual(h["rates"],s["rates"])
        self.assertIn("generation 4",self.chat("Rollback search"))
        self.assertEqual(self.state()["solver"]["rates"],s["rates"])
        self.assertEqual(self.chat("quote 9 boxes with 4 extras"),"97\n")

    def test_competing_rates_need_independent_support_and_exact_answers(self):
        self.rates_generation()
        # Repeating a direction at twice the scale supplies no new
        # constraint. Neither reserved row may complete the second branch.
        weak=RATE_POINTS[:5]+[(10,4)]+RATE_POINTS[-2:]
        for name,points,law in [
            ("weak",weak,quote),("short",RATE_POINTS[:5]+RATE_POINTS[-2:],quote),
            ("bad",RATE_POINTS,lambda a,b:quote(a,b)+int((a,b)==(8,1))),
            ("fraction",[(2*a,b) for a,b in RATE_POINTS],lambda a,b:quote(a//2,b))]:
            self.teach(name+" {a} parcels with {b} labels",law,points)
            self.assertIn("No verified program",self.chat(name+" 11 parcels with 2 labels"))
        # Ties and a zero row may appear before the first decisive cases.
        self.teach("tie {a} parcels with {b} labels",quote,[(3,4),(6,8),(0,0)]+RATE_POINTS)
        self.assertEqual(self.chat("tie 11 parcels with 2 labels"),"81\n")

    def test_competing_rates_reject_a_missing_teacher_and_damaged_decisions(self):
        self.paired_generation()
        self.teach(QUOTE,quote,RATE_POINTS)
        goal=QUOTE.format(a=9,b=4)
        self.assertIn("No verified program",self.chat(goal))
        self.teach("tally {a} beams with {b} struts",lambda a,b:17*a-11*b)
        self.assertEqual(self.chat("tally 5 beams with 4 struts"),"41\n")
        self.chat("Example: tally 2 beams with 3 struts => 999")
        self.assertIn("No verified program",self.chat(goal))
        self.assertEqual(self.state()["solver"]["generation"],3)
        self.teach("count {a} cells with {b} bits",lambda a,b:12*a-7*b)
        self.assertEqual(self.chat("count 5 cells with 4 bits"),"32\n")
        self.assertEqual(self.chat(goal),"97\n")
        state=self.state()
        self.teach("size {a} pallets with {b} extras",lambda a,b:max(3*a+19*b,11*a+2*b),RATE_POINTS)
        for body in ["invalid",["if",["v",0]],["if",["<",["v",0],["v",1]],["k",1],["k",0]]]:
            state["solver"]["rates"]=body
            with (self.profile/"cognition.txt").open("a",newline="\n") as f:
                f.write("\n"+json.dumps(state)+"|end\n")
            self.assertIn("rates procedure failed verification",self.chat("Search procedures"))
            self.assertIn("No verified program",self.chat("size 9 pallets with 4 extras"))

    def recursive_rates(self,prior_generation=3):
        self.rates_generation(prior_generation)
        journal=self.profile/"demonstrations.txt"
        for n in (3,4):
            pattern,fn,points=rate_lesson(n)
            self.teach(pattern,fn,points)
            goal=pattern.format(a=13,b=2)
            state=self.state()
            before=journal.read_bytes()
            self.assertIn("No verified program",self.chat("Compare models: "+goal))
            self.assertEqual(state,self.state())
            self.assertEqual(self.chat(goal),str(fn(13,2))+"\n")
            self.assertEqual(before,journal.read_bytes())
            self.assertEqual(self.state()["solver"]["generation"],prior_generation+n-1)
        return self.state()["solver"]

    def test_action_cost_uses_recursive_rates_on_unseen_transition_graphs(self):
        self.recursive_rates()
        rules = {name:rate_lesson(n)[1] for name,n in [("freight",3),("capacity",4)]}
        for name in rules:
            self.chat(f"Use {name} to estimate {name} credits")
        journal = self.profile/"demonstrations.txt"
        before = journal.read_bytes()
        benches = self.root/"examples/native/benches"
        benches.mkdir(parents=True)
        rng = random.Random(83421)
        controls = ("north","south")
        traces = [p for n in range(5) for p in product(range(2),repeat=n)]
        cheaper = longer = 0
        for index in range(48):
            # Independently evaluate every trace on a fresh graph. Keep
            # reachable goals so each trial has a known minimum.
            while True:
                edges = [[rng.randrange(5) for _ in controls] for _ in range(5)]
                labels = [0,0,rng.randrange(2),0,1]
                winners = []
                for path in traces:
                    state = 0
                    for move in path:
                        state = edges[state][move]
                    if labels[state]:
                        winners.append(path)
                if winners:
                    break
            rows = [f"s{i} {labels[i]} north s{x} south s{y}" for i,(x,y) in enumerate(edges)]
            (benches/f"road{index}.bench").write_text("reset s0\n"+"\n".join(rows)+"\n")
            inputs = [(rng.randint(1,12),rng.randint(1,12)) for _ in controls]
            settings = "".join(f" | {event} = {x} cases with {y} labels"
                               for event,(x,y) in zip(controls,inputs))
            for name,rule in rules.items():
                charges = [rule(*xs) for xs in inputs]
                def total(path):
                    return sum(charges[i] for i in path)
                best = min(winners,key=total)
                cheaper += total(best) < total(winners[0])
                longer += len(best) > len(winners[0])
                query = f"Plan goal 1 for road{index} | minimize {name} credits | 4 steps"+settings
                with self.subTest(world=index,price=name):
                    result = self.chat(query)
                    self.assertEqual(result.splitlines()[0],"plan "+" ".join(controls[i] for i in best))
                    self.assertIn(f"steps: {total(best)} {name} credits.",result)
                    self.assertIn(result,self.chat("Imagine: "+query))
        self.assertGreater(cheaper,0)
        self.assertGreater(longer,0)
        self.assertEqual(before,journal.read_bytes())

    def test_recursive_rates_reproduce_from_each_parent_and_restore_both(self):
        s=self.recursive_rates(prior_generation=5)
        self.assertEqual(s["generation"],8)
        self.assertEqual(len(s["orders"]),2)
        self.assertNotEqual(*s["orders"])
        self.assertIn("4-rate solver calls the 3-rate solver",self.chat("Search procedures"))
        self.assertIn("Learned from freight",self.chat("What did you learn?"))
        journal=self.profile/"demonstrations.txt"
        evidence=journal.read_bytes()
        query="Compare futures: capacity 2 cases with 1 to 3 labels | 2 steps | budget 4 | maximize"
        self.assertIn("Inputs [3, 1] give states [2, 130, 3782].",self.chat(query,"Why?"))
        for n in (4,3):
            pattern,fn,_=rate_lesson(n)
            name=pattern.format(a="@a",b="@b")
            parent=(rate_lesson(3)[0] if n==4 else QUOTE).format(a="@a",b="@b")
            state=self.state()
            h=state["solver"]["history"][-1]
            self.assertEqual(h["added"],"rate link")
            self.assertEqual(h["body"],s["orders"][n-3])
            self.assertEqual(h["orders"] or [],s["orders"][:n-3])
            self.assertNotIn(name,h["library"])
            self.assertIn(parent,h["library"])
            before,after=h["before"],h["after"]
            self.assertEqual(after["teacher"],parent)
            self.assertEqual(after["synthesis"],24*6)
            self.assertEqual(before["trial"],after["trial"])
            old=2*n+9
            self.assertEqual(before["solved"],[1]*old+[0,0])
            self.assertEqual(after["solved"],[1]*(old+2))
            self.assertEqual(before["costs"][:old],after["costs"][:old])
            self.assertGreater((old+2)*before["effort"],old*after["effort"])
            self.assertLessEqual(max(after["costs"]),8192)
            entry=state["library"][name]
            self.assertLessEqual(entry["effort"],8192)
            self.assertEqual(len(entry["fit"]),2*n)
            for row in entry["fit"]:
                self.assertIn(row,entry["examples"][:-2])
            result=subprocess.run([CHECK,"rate-link",name],cwd=self.root,capture_output=True,
                                  text=True,check=True,timeout=45)
            checks=json.loads(result.stdout)
            self.assertTrue(checks["reproduced"])
            self.assertEqual(checks["teacher"],parent)
            self.assertEqual(checks["cost"],after["forwarded"])
            self.assertEqual(checks["short"],[None,143])
            self.assertEqual(checks["fits"],1)
            self.assertEqual(checks["spent"],15*(n+1))
            self.assertEqual(checks["limited"],[[],8192,"budget exhausted"])
            self.assertFalse(checks["wrong"])
            prompt=pattern.format(a=13,b=2)
            r=self.chat(prompt,"Why?")
            self.assertTrue(r.startswith(str(fn(13,2))+"\n"))
            self.assertIn(f"generated {n}-rate procedure",r)
            self.assertIn("generation "+str(n+3),self.chat("Rollback search"))
            self.assertEqual(self.state()["library"],h["library"])
            self.assertEqual(self.state()["solver"].get("orders") or [],s["orders"][:n-3])
            self.assertIn("No verified program",self.chat(prompt))
            self.assertEqual(journal.read_bytes(),evidence)
        self.assertEqual(self.chat("quote 9 boxes with 4 extras"),"97\n")
        self.assertEqual(self.chat("grade 11 beams with 7 struts"),"677\n")

    def test_recursive_rates_outperform_frozen_parents_on_new_tasks(self):
        # Restore the same profile one generation at a time. Each trial
        # starts in a private copy, with no answer from any other trial.
        self.recursive_rates()
        profiles={}
        for n in (4,3,2):
            snapshot=self.root/str(n)
            shutil.copytree(self.profile,snapshot)
            profiles[n]=snapshot
            if n>2:
                self.chat("Rollback search")
        pattern="rate {a} cases with {b} labels"
        holds=[(24,1),(23,23),(0,0),(1,25),(21,3),(7,27),(27,7)]
        bases=[lambda a,b:(a,b),lambda a,b:(a,b*b),lambda a,b:(b,a*a),
               lambda a,b:(a*a,b*b),lambda a,b:(a*b,b*b),lambda a,b:(a,1)]
        for index,features in enumerate(bases):
            # Generate integer coefficients with successive crossings at
            # independent fractions. Supply only the winning values to chat.
            breaks=[(2,3),(3,2),(7,2)] if index<5 else [(4,1),(9,1),(13,1)]
            for n,sign in product((3,4),(1,-1)):
                terms=[(31+3*index+sign*9,-7-index-sign*4)]
                for j,(num,den) in enumerate(breaks[:n-1]):
                    p,q=terms[-1]
                    step=sign*(j+index+2)
                    terms.append((p-step*den,q+step*num))
                def offers(a,b):
                    u,v=features(a,b)
                    return [p*u+q*v for p,q in terms]
                def predict(a,b):
                    return (min if sign==1 else max)(offers(a,b))
                groups=[{} for _ in range(n)]
                for a,b in product(range(1,19),repeat=2):
                    values=offers(a,b)
                    y=predict(a,b)
                    if values.count(y)==1:
                        groups[values.index(y)].setdefault(Fraction(*features(a,b)),(a,b))
                points=[x for g in groups for x in list(g.values())[:3]]
                self.assertEqual(len(points),3*n)
                random.Random(100*n+10*index+sign).shuffle(points)
                points.extend([(3,19),(19,4)])
                for version in (n-1,n):
                    with self.subTest(basis=index,n=n,sign=sign,version=version):
                        self.root=Path(self.temp.name)/f"trial-{index}-{n}-{sign}-{version}"
                        self.profile=self.root/".pi-profile"
                        shutil.copytree(profiles[version],self.profile)
                        self.teach(pattern,predict,points)
                        before=self.state()["solver"]
                        if version<n:
                            r=self.chat(pattern.format(a=24,b=1))
                            self.assertIn("No verified program",r)
                        else:
                            prompts=[pattern.format(a=a,b=b) for a,b in holds]
                            expected=[str(predict(*x)) for x in holds]
                            self.assertEqual(self.chat(prompts[0]),expected[0]+"\n")
                            self.assertEqual(self.chat(*prompts[1:]).splitlines(),expected[1:])
                            entry=self.state()["library"][pattern.format(a="@a",b="@b")]
                            self.assertEqual(entry["method"],f"generated {n}-rate procedure")
                            self.assertLessEqual(entry["effort"],8192)
                        self.assertEqual(before,self.state()["solver"])

    def test_recursive_rates_require_a_live_parent_and_never_skip_a_generation(self):
        s=self.rates_generation()
        pattern,fn,points=rate_lesson(4)
        self.teach(pattern,fn,points)
        self.assertIn("No verified program",self.chat(pattern.format(a=13,b=2)))
        self.chat("Example: quote 1 boxes with 5 extras => 999")
        pattern,fn,points=rate_lesson(3)
        self.teach(pattern,fn,points)
        self.assertIn("No verified program",self.chat(pattern.format(a=13,b=2)))
        self.assertEqual(self.state()["solver"],s)

    def test_recursive_rates_need_strict_support_and_exact_integers(self):
        self.recursive_rates()
        _,fn,points=rate_lesson(3)
        _,four,extra=rate_lesson(4)
        # The repeated direction and the tie cannot take the place of
        # a third outright victory. The final two answers stay reserved.
        weak=points[:6]+[(2,12),(1,2),(7,3)]+points[-2:]
        for name,law,pts in [("weak",fn,weak),("short",four,extra[1:]),
            ("fraction",lambda a,b:fn(a//2,b),[(2*a,b) for a,b in points]),
            ("wrong",lambda a,b:fn(a,b)+int((a,b)==(8,1)),points)]:
            self.teach(name+" {a} cases with {b} labels",law,pts)
            self.assertIn("No verified program",self.chat(name+" 13 cases with 2 labels"))
        self.teach("tie {a} cases with {b} labels",fn,[(0,0),(1,2),(2,1),(6,12)]+points)
        self.assertEqual(self.chat("tie 13 cases with 2 labels"),"149\n")

    def test_recursive_rates_disable_a_broken_child_without_losing_its_parent(self):
        s=self.recursive_rates()
        # New task names prevent a cached solution from answering the test.
        for n,verb in [(3,"small"),(4,"large")]:
            _,fn,points=rate_lesson(n)
            self.teach(verb+" {a} cases with {b} labels",fn,points)
        state=self.state()
        for broken in [None,[[0,1,1,3],[-1,1]],[[1,0,2,3],[-1,1]],[[0,1,2,3],[0,1]]]:
            state["solver"]["orders"]=[s["orders"][0],broken]
            with (self.profile/"cognition.txt").open("a",newline="\n") as f:
                f.write("\n"+json.dumps(state)+"|end\n")
            self.assertIn("failed verification",self.chat("Search procedures"))
            self.assertIn("No verified program",self.chat("large 13 cases with 2 labels"))
            self.assertEqual(self.chat("small 13 cases with 2 labels"),"149\n")

    def test_recursive_promotions_reproduce_from_prior_lessons(self):
        s=self.layered_generation()
        self.assertEqual(len(s["layers"]),2)
        for depth,verb in enumerate(["tally","charge"],1):
            h=s["history"][depth+2]
            before,after=h["before"],h["after"]
            self.assertEqual(h["added"],"layer")
            self.assertEqual(h["body"],s["layers"][depth-1])
            self.assertEqual(h["layers"] or [],s["layers"][:depth-1])
            self.assertEqual(after["teacher"],verb+" @a beams with @b struts")
            self.assertIn(after["teacher"],h["library"])
            self.assertEqual(after["synthesis"],24*(depth+2))
            self.assertEqual(before["trial"],after["trial"])
            self.assertEqual(sum(before["solved"]),7+2*depth)
            self.assertEqual(sum(after["solved"]),9+2*depth)
            self.assertGreater(sum(after["solved"])*before["effort"],
                               sum(before["solved"])*after["effort"])
            for old,new,ok in zip(before["costs"],after["costs"],before["solved"]):
                self.assertLessEqual(new,8192)
                if ok:
                    self.assertLessEqual(new,old)
        self.assertIn("4-row solver calls the 3-row solver",self.chat("Search procedures"))
        self.assertIn("Learned from charge",self.chat("What did you learn?"))
        for limit in [95,71]:
            check=subprocess.run([CHECK,"layers"],cwd=self.root,capture_output=True,
                                 text=True,check=True,timeout=45)
            result=json.loads(check.stdout)
            self.assertTrue(result["reproduced"])
            self.assertEqual(result["truncated"],[None,limit])
            self.assertEqual(result["complete"],1)
            self.assertEqual(result["limited"],[[],8192,"budget exhausted"])
            self.assertEqual(result["large"],27)
            for key in ["over","singular","fraction"]:
                self.assertIsNone(result[key])
            self.chat("Rollback search")

    def test_planner_uses_the_live_four_row_program_across_rollback(self):
        self.layered_generation()
        self.chat("Use grade to estimate points")
        before = (self.profile/"demonstrations.txt").read_bytes()
        goal = "Find the fewest beams from 1 to 20 for at least 160 points"
        result = self.chat("Assume 4 struts",goal,"Why?")
        self.assertIn("5 beams, yielding 161 points",result)
        self.assertIn("recovered the coefficients",result)
        self.assertIn("generation 4",self.chat("Rollback search"))
        result = self.chat("Learned quantities","Assume 4 struts",goal)
        self.assertIn("needs verification",result)
        self.assertIn("cannot establish a minimum",result)
        self.assertNotIn("161 points",result)
        self.assertEqual(before,(self.profile/"demonstrations.txt").read_bytes())

    def test_frozen_layers_transfer_and_restore_each_parent(self):
        s=self.layered_generation()
        tasks=[("fee",3,lambda a,b:31*a-7*b*b+9),
               ("carry",4,lambda a,b:3*b**3+17*a-23*a*b+5),
               ("transfer",4,lambda a,b:13*a**3-9*b*b+23*b+57)]
        for name,width,fn in tasks:
            pattern=name+" {a} beams with {b} struts"
            self.teach(pattern,fn,POINTS+([(3,7)] if width==4 else []))
            self.assertEqual(self.chat(pattern.format(a=11,b=7)),str(fn(11,7))+"\n")
            prompt=pattern.format(a=9,b=6)
            response=self.chat(prompt,"Why?")
            self.assertTrue(response.startswith(str(fn(9,6))+"\n"),response)
            self.assertIn(f"generated {width}-row procedure",response)
            entry=self.state()["library"][pattern.format(a="@a",b="@b")]
            self.assertLessEqual(entry["effort"],8192)
            self.assertEqual(len(entry["fit"]),width)
            for row in entry["fit"]:
                self.assertIn(row,entry["examples"][:-2])
            self.assertEqual(self.state()["solver"]["layers"],s["layers"])
            self.assertIn(f"Simulated prediction: {fn(10,6)}.",
                          self.chat("Imagine: "+prompt+" | set @a = 10"))
        journal=self.profile/"demonstrations.txt"
        evidence=journal.read_bytes()
        self.assertIn("generation 4",self.chat("Rollback search"))
        self.assertEqual(self.state()["solver"]["layers"],s["layers"][:1])
        self.assertEqual(self.state()["library"],s["history"][-1]["library"])
        self.assertEqual(self.chat("charge 11 beams with 7 struts"),"15\n")
        self.assertIn("No verified program",self.chat("grade 11 beams with 7 struts"))
        self.assertIn("generation 3",self.chat("Rollback search"))
        self.assertFalse(self.state()["solver"].get("layers"))
        self.assertIn("No verified program",self.chat("charge 11 beams with 7 struts"))
        self.assertEqual(self.chat("tally 11 beams with 7 struts"),"110\n")
        self.assertEqual(journal.read_bytes(),evidence)

    def test_upgrade_requires_a_live_parent_fit_and_a_solvable_gap(self):
        self.paired_generation()
        self.teach("charge {a} beams with {b} struts",lambda a,b:7*a-13*b+29)
        goal="charge 11 beams with 7 struts"
        self.assertIn("No verified program",self.chat(goal))
        self.teach("tally {a} beams with {b} struts",lambda a,b:17*a-11*b)
        self.assertEqual(self.chat("tally 5 beams with 4 struts"),"41\n")
        # An unknown fourth coefficient cannot skip past the third.
        self.teach("grade {a} beams with {b} struts",lambda a,b:8*a*a-5*a*b+11*b+17,
                   POINTS+[(3,7)])
        self.assertIn("No verified program",self.chat("grade 11 beams with 7 struts"))
        self.assertEqual(self.state()["solver"]["generation"],3)
        self.chat("Example: tally 2 beams with 3 struts => 999")
        self.assertIn("No verified program",self.chat(goal))
        self.assertEqual(self.state()["solver"]["generation"],3)
        self.teach("alternate {a} beams with {b} struts",lambda a,b:11*a*b+7*a*a)
        self.assertEqual(self.chat("alternate 5 beams with 4 struts"),"395\n")
        self.assertEqual(self.chat(goal),"15\n")
        s=self.state()["solver"]
        self.assertEqual(s["generation"],4)
        self.assertIn("alternate",s["history"][-1]["after"]["teacher"])
        self.assertEqual(s["layers"][0][1],1)

    def test_recursive_fit_never_borrows_rank_or_rounds(self):
        self.layered_generation()
        fn=lambda a,b:11*a+7*b+41
        self.teach("short {a} beams with {b} struts",fn,
                   [(0,0),(1,1),(2,2),(3,3),(2,5),(4,3)])
        self.teach("half {a} beams with {b} struts",lambda a,b:a//2+17*b+91,
                   [(2,3),(6,1),(4,2),(10,3),(6,4),(8,2)])
        self.teach("huge {a} beams with {b} struts",lambda a,b:1000001*a+5*b+7)
        for name in ["short","half","huge"]:
            self.assertIn("No verified program",self.chat(name+" 5 beams with 4 struts"))
        self.teach("late {a} beams with {b} struts",fn,
                   [(0,0),(1,1),(2,2),(3,1),(4,5),(2,4)])
        self.assertEqual(self.chat("late 11 beams with 7 struts"),"211\n")
        self.chat("Example: late 11 beams with 7 struts => 999")
        self.assertIn("need a verified",self.chat("Imagine: late 11 beams with 7 struts"))

    def test_malformed_or_disconnected_layers_fail_closed(self):
        self.layered_generation(4)
        state=self.state()
        self.teach("fee {a} beams with {b} struts",lambda a,b:31*a-7*b*b+9)
        for links in [[[[0,0,1,2],1]],[[[0,1,2,3],3]],[[[0,3,2,1],0]],
                      [[[0,1,2,3],1]]*3,"invalid"]:
            state["solver"]["layers"]=links
            with (self.profile/"cognition.txt").open("a",newline="\n") as f:
                f.write("\n"+json.dumps(state)+"|end\n")
            self.assertIn("connections failed verification",self.chat("Search procedures"))
            self.assertIn("No verified program",self.chat("fee 5 beams with 4 struts"))
            self.assertEqual(self.chat("tally 11 beams with 7 struts"),"110\n")

    def test_two_row_synthesis_promotion_cost_and_budget_cutoffs(self):
        s=self.paired_generation()
        h=s["history"][-1]
        self.assertEqual(h["body"],s["paired"])
        self.assertIsNone(h["paired"])
        self.assertEqual(h["added"],"two-row")
        before,after=h["before"],h["after"]
        self.assertEqual(before["trial"],after["trial"])
        self.assertEqual(before["budget"],after["budget"])
        self.assertEqual(before["budget"],8192)
        self.assertEqual(sum(before["solved"]),6)
        self.assertEqual(sum(after["solved"]),9)
        self.assertGreaterEqual(after["traces"],8)
        self.assertLessEqual(after["synthesis"],8192)
        self.assertGreater(9*before["effort"],6*after["effort"])
        for old,new,ok in zip(before["costs"],after["costs"],before["solved"]):
            self.assertLessEqual(new,8192)
            if ok:
                self.assertLessEqual(new,old)
        self.assertIn("Two-row procedure",self.chat("Search procedures"))
        self.assertIn("promoted two-row generation 3",self.chat("What did you learn?"))
        r=subprocess.run([CHECK,"paired"],cwd=self.root,text=True,capture_output=True,
                         timeout=45,check=True)
        result=json.loads(r.stdout)
        self.assertTrue(result["reproduced"])
        self.assertEqual(result["count"],after["synthesis"])
        self.assertEqual(result["short"],[None,result["count"]-1])
        self.assertGreater(result["complete"],0)
        self.assertEqual(result["incomplete"],[[],8192,"budget exhausted"])
        self.assertFalse(result["slow"])
        self.assertIsNone(result["fraction"])
        self.assertIsNone(result["singular"])

    def test_frozen_two_row_program_generalizes_and_rolls_back(self):
        s=self.paired_generation()
        tasks=[("tally",lambda a,b:17*a-11*b),
               ("grade",lambda a,b:7*a*b+13*b*b),
               ("balance",lambda a,b:5*a**3-9*b*b)]
        for verb,fn in tasks:
            pattern=verb+" {a} beams with {b} struts"
            self.teach(pattern,fn)
            reply=self.chat(pattern.format(a=11,b=7),"Why?")
            self.assertTrue(reply.startswith(str(fn(11,7))+"\n"),reply)
            self.assertIn("generated two-row procedure",reply)
            entry=self.state()["library"][pattern.format(a="@a",b="@b")]
            self.assertLessEqual(entry["effort"],8192)
            self.assertEqual(entry["solver_generation"],3)
            self.assertEqual(len(entry["fit"]),2)
            for row in entry["fit"]:
                self.assertIn(row,entry["examples"][:-2])
                self.assertIn(pattern.format(a=row[0][0],b=row[0][1])+" = "+str(row[1]),reply)
            self.assertEqual(self.state()["solver"]["paired"],s["paired"])
            self.assertEqual(self.chat(pattern.format(a=17,b=8)),str(fn(17,8))+"\n")
            self.assertIn("Simulated prediction: "+str(fn(8,5))+".",
                          self.chat("Imagine: "+pattern.format(a=8,b=5)))
        journal=self.profile/"demonstrations.txt"
        before=journal.read_bytes()
        self.assertIn("generation 2",self.chat("Rollback search"))
        self.assertIsNone(self.state()["solver"].get("paired"))
        self.assertEqual(self.state()["library"],s["history"][-1]["library"])
        self.assertEqual(self.state()["solver"]["rules"],s["rules"])
        self.assertEqual(self.chat("price 11 parts with 7 fees"),"216\n")
        # The same observations and all prior solvers remain available.
        for verb,_ in tasks:
            self.assertIn("No verified program fits",self.chat(verb+" 11 beams with 7 struts"))
        self.assertEqual(self.state()["solver"]["generation"],2)
        self.assertEqual(before,journal.read_bytes())

    def test_two_row_candidates_use_an_actual_experiment(self):
        self.paired_generation()
        self.teach("fees {a} beams with {b} struts",lambda a,b:17*a+13*b*b,
                   [(i,i) for i in [1,3,4,5,6,7]])
        journal=self.profile/"demonstrations.txt"
        before=journal.read_bytes()
        goal="fees 5 beams with 4 struts"
        preview=self.chat("Compare models: "+goal)
        self.assertIn("Prediction 293, test reading 69",preview)
        self.assertEqual(preview.count("Prediction "),6)
        self.assertIn("fees 1 beams with 2 struts?",self.chat(goal))
        self.assertEqual(len(self.state()["pending"][2]["pairs"]),6)
        self.assertEqual(before,journal.read_bytes())
        self.assertEqual(self.chat("Discovery answer: 69"),"293\n")
        self.assertIn("Remaining predictions for "+goal+": 293.",self.chat("Last experiment"))
        self.assertEqual(self.chat("fees 11 beams with 7 struts"),"824\n")
        self.assertNotIn(goal,journal.read_text())

    def test_collinear_prefix_holdout_fraction_and_counterexample(self):
        self.paired_generation()
        fn=lambda a,b:17*a-11*b
        # Two reserved rows would supply missing rank. They must stay reserved.
        self.teach("melt {a} beams with {b} struts",fn,[(1,1),(2,2),(3,3),(3,2),(4,3)])
        self.assertIn("No verified program",self.chat("melt 5 beams with 4 struts"))
        self.teach("halve {a} beams with {b} struts",lambda a,b:a//2+7*b,
                   [(2,3),(6,1),(4,2),(10,3),(6,4),(8,2)])
        self.assertIn("No verified program",self.chat("halve 5 beams with 4 struts"))
        self.teach("idle {a} beams with {b} struts",fn,[(0,0),(1,2),(2,4),(2,3),(4,3),(1,5)])
        goal="idle 11 beams with 7 struts"
        self.assertEqual(self.chat(goal),"110\n")
        self.chat("Example: "+goal+" => 999")
        self.assertIn("need a verified",self.chat("Imagine: "+goal))
        self.assertIn("No verified program",self.chat(goal))

    def test_two_row_search_reuses_a_verified_conditional(self):
        self.paired_generation()
        points=[(1,4),(4,1),(2,5),(5,2),(3,3),(6,6),(3,7),(7,3)]
        route=lambda a,b:a if a<b else a*b
        self.teach("route {a} loads with {b} ports",route,points)
        self.assertEqual(self.chat("route 9 loads with 4 ports"),"36\n")
        self.teach("move {a} loads with {b} ports",lambda a,b:7*route(a,b)-5*b*b)
        r=self.chat("move 11 loads with 7 ports","Why?")
        self.assertTrue(r.startswith("294\n"),r)
        self.assertIn("generated two-row procedure",r)
        self.assertEqual(self.chat("move 4 loads with 9 ports"),"-377\n")

    def test_damaged_two_row_program_is_never_executed(self):
        s=self.paired_generation()
        state=self.state()
        self.teach("tally {a} beams with {b} struts",lambda a,b:17*a-11*b)
        body=s["paired"]
        # Same grammar but invalid arithmetic, then out-of-bounds and
        # truncated trees. None can replace the verified execution path.
        for broken in [["//",body[2],body[1]],["v",7],["//"]]:
            state["solver"]["paired"]=broken
            with (self.profile/"cognition.txt").open("a",newline="\n") as f:
                f.write("\n"+json.dumps(state)+"|end\n")
            self.assertIn("failed verification",self.chat("Search procedures"))
            self.assertIn("No verified program",self.chat("tally 11 beams with 7 struts"))
            self.assertEqual(self.chat("pack 11 crates with 7 extras"),"126\n")

    def test_two_generations_preserve_capabilities_and_report(self):
        self.generations()
        s=self.state()["solver"]
        self.assertEqual(len(s["rules"]),2)
        self.assertEqual(len(s["history"]),2)
        self.assertLess(s["history"][0]["after"]["trial"],s["history"][1]["after"]["trial"])
        for h in s["history"]:
            before,after=h["before"],h["after"]
            self.assertEqual(before["budget"],after["budget"])
            self.assertEqual(before["budget"],8192)
            self.assertLessEqual(before["effort"],6*8192)
            self.assertLessEqual(after["effort"],6*8192)
            self.assertGreater(sum(after["solved"]),sum(before["solved"]))
            self.assertTrue(all(not b or a for b,a in zip(before["solved"],after["solved"])))
        self.assertIn("head(x) // last(x)",self.chat("Search procedures"))
        self.assertIn("head(x) - last(x)",self.chat("Search procedures"))
        self.assertIn("promoted inverse-search generation 2",self.chat("What did you learn?"))
        self.assertEqual(self.chat("pack 17 crates with 9 extras"),"234\n")
        self.assertEqual(self.chat("ship 17 pallets with 9 bundles"),"251\n")

    def test_frozen_procedures_on_new_families_after_restart(self):
        self.generations()
        frozen=self.state()["solver"]["rules"]
        # These nested families do not occur in the promotion curriculum.
        tasks=[("price {a} parts with {b} fees",lambda a,b:19*a+b),
               ("fill {a} bins with {b} layers",lambda a,b:(a+23)*b),
               ("load {a} wagons with {b} bags",lambda a,b:31*b+a)]
        for p,fn in tasks:
            self.teach(p,fn)
            self.assertEqual(self.chat(p.format(a=11,b=7)),str(fn(11,7))+"\n")
            entry=self.state()["library"][p.format(a="@a",b="@b")]
            self.assertEqual(entry["method"],"generated inverse routines")
            self.assertLessEqual(entry["effort"],8192)
            self.assertEqual(self.state()["solver"]["rules"],frozen)
            self.assertEqual(self.chat(p.format(a=29,b=17)),str(fn(29,17))+"\n")

    def test_rollback_restores_discovery_and_replay_checkpoint(self):
        self.generations()
        checkpoint=self.state()["solver"]["history"][-1]
        p="price {a} parts with {b} fees"
        self.teach(p,lambda a,b:19*a+b)
        self.assertEqual(self.chat(p.format(a=11,b=7)),"216\n")
        evidence=(self.profile/"demonstrations.txt").read_text()
        self.assertIn("generation 1",self.chat("Rollback search"))
        state=self.state()
        self.assertEqual(state["library"],checkpoint["library"])
        self.assertEqual(state["policy"],checkpoint["policy"])
        self.assertEqual(state["policies"],checkpoint["policies"])
        self.assertEqual(state["generation"],checkpoint["replay_generation"])
        self.assertEqual((self.profile/"demonstrations.txt").read_text(),evidence)
        self.assertIn("No verified program fits",self.chat(p.format(a=11,b=7)))
        self.assertIn("generation 0",self.chat("Rollback search"))
        self.assertIn("No earlier",self.chat("Rollback search"))

    def test_no_observations_are_created_by_procedure_experiments(self):
        p="pack {a} crates with {b} extras"
        self.teach(p,lambda a,b:(a+b)*b)
        before=(self.profile/"demonstrations.txt").read_text()
        self.chat(p.format(a=11,b=7))
        self.assertEqual((self.profile/"demonstrations.txt").read_text(),before)
        self.assertEqual(len(self.state()["library"]),1)

    def test_singular_first_example_and_counterexample(self):
        self.generations()
        p="price {a} parts with {b} fees"
        self.teach(p,lambda a,b:19*a+b,[(0,3),*POINTS])
        self.assertEqual(self.chat(p.format(a=11,b=7)),"216\n")
        self.chat("Example: price 2 parts with 3 fees => 999")
        self.assertIn("No verified program fits",self.chat(p.format(a=11,b=7)))

    def test_hard_budgets_and_independent_candidate_refusal(self):
        r=subprocess.run([CHECK],cwd=self.root,text=True,capture_output=True,timeout=45,check=True)
        result=json.loads(r.stdout)
        self.assertFalse(result["bad_inverse_accepted"])
        self.assertEqual(result["feature_runs"],[[8192,0],[8187,0],[8192,1]])
        self.assertEqual(result["probes"],["1 1",None,"0 1"])
        self.assertEqual(result["focused"],"0 1")
        self.assertEqual(len(result["rules"]),1)
        for run in result["runs"]:
            self.assertLessEqual(run["effort"],run["cap"])
        self.assertTrue(all(not run["found"] for run in result["runs"][:-1]))
        self.assertGreater(result["runs"][-1]["found"],0)

    def test_inverse_search_composes_a_retained_conditional(self):
        self.generations(1)
        points=[(1,4),(4,1),(2,5),(5,2),(3,3),(6,6),(3,7),(7,3)]
        rule=lambda a,b:a if a<b else a*b
        self.teach("route {a} loads across {b} ports",rule,points)
        self.assertEqual(self.chat("route 9 loads across 4 ports"),"36\n")
        self.teach("charge {a} loads across {b} ports",lambda a,b:21*rule(a,b),points)
        self.assertEqual(self.chat("charge 9 loads across 4 ports"),"756\n")
        self.assertEqual(self.chat("charge 4 loads across 9 ports"),"84\n")
        entry=self.state()["library"]["charge @a loads across @b ports"]
        self.assertEqual(entry["method"],"generated inverse routines")


if __name__=="__main__":
    unittest.main(verbosity=2)
