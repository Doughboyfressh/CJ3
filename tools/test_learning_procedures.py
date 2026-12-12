"""Generated inverse routines, tested through ordinary native chat.

The Python side supplies final task families only after the procedures are
frozen. It neither supplies inverse routines nor changes promotion scores.
"""
from pathlib import Path
import json
import subprocess
import sys
import tempfile
import unittest

CHAT = Path(sys.argv.pop(1) if len(sys.argv)>1 else "out/chat").resolve()
CHECK = Path(sys.argv.pop(1) if len(sys.argv)>1 else "out/procedurecheck").resolve()
POINTS = [(2,3),(3,4),(4,2),(5,3),(6,4),(7,2)]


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

    def generations(self,n=2):
        tasks=[("pack {a} crates with {b} extras",lambda a,b:(a+b)*b),
               ("ship {a} pallets with {b} bundles",lambda a,b:(a+b)*b+a)]
        for p,fn in tasks[:n]:
            self.teach(p,fn)
            self.assertEqual(self.chat(p.format(a=11,b=7)),str(fn(11,7))+"\n")
        self.assertEqual(self.state()["solver"]["generation"],n)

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
