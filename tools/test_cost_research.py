"""Native meter research with isolated profiles and public chat commands."""
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

CHAT = Path(sys.argv.pop(1)).resolve()
CHECK = Path(sys.argv.pop(1)).resolve()
BENCHES = Path(__file__).resolve().parents[1]/"examples/native/benches"


class CostResearch(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.profile = self.root/".pi-profile"
        self.profile.mkdir()
        (self.profile/"active").write_text("1\n")
        self.tables = self.root/"examples/native/benches"
        shutil.copytree(BENCHES,self.tables)
        self.record = self.profile/"cost_cargo-lift.state"
        self.meter = self.tables/"cargo-lift.meter"
        self.probes = self.profile/"probes_cargo-lift.txt"
        self.goal = "Please raise the platform | minimize joules | 2 steps"
        self.query = "Predict cost for cargo lift | prime lift"

    def chat(self,*lines):
        result = subprocess.run([CHAT],input="\n".join(lines)+"\n",text=True,
                                cwd=self.root,capture_output=True,timeout=60,check=True)
        return result.stdout.removesuffix("Goodbye. I know 0 facts.\n")

    def search(self,device="cargo-lift",mode="fast",cap=8192):
        result = subprocess.run([CHECK,"costs",device,mode,str(cap)],text=True,
                                cwd=self.root,capture_output=True,timeout=60,check=True)
        return json.loads(result.stdout)

    def test_learns_a_hidden_state_and_uses_it_for_an_unseen_plan(self):
        settings = {line.split(" ",1)[1] for line in self.meter.read_text().splitlines()[1:]}
        self.assertNotIn("prime lift",settings)
        r = self.chat(self.goal,"Why?")
        self.assertIn("Predicted [53], measured 146.",r)
        self.assertIn("max(acc, e)",r)
        self.assertIn("plan prime lift\n",r)
        self.assertIn("4 + 13 = 17 joules.",r)
        self.assertIn("outcome at reset then prime lift was 1",r)
        self.assertIn("1 prime lift",self.probes.read_text().splitlines())
        saved = [p.read_bytes() for p in (self.record,self.probes)]
        r = self.chat("Imagine: "+self.goal,self.query,
                      "Predict cost for cargo lift | lift prime",
                      "Predict cost for cargo lift | prime lift boost","Why?")
        self.assertIn("plan prime lift\n",r)
        self.assertIn("Estimated cost 17 joules.",r)
        self.assertIn("Estimated cost 22 joules.",r)
        self.assertIn("4 + 13 + 40 = 57 joules.",r)
        self.assertNotIn("Measured",r)
        self.assertEqual(saved,[p.read_bytes() for p in (self.record,self.probes)])
        self.assertFalse((self.profile/"demonstrations.txt").exists())

    def test_complete_reference_search_same_trials_and_no_hidden_answers(self):
        for device in ("cargo-lift","pump"):
            fast = self.search(device)
            self.assertEqual(fast,self.search(device,"reference"))
            self.assertLessEqual(fast["record"]["tried"],8192)
            self.assertLessEqual(len(fast["samples"]),12)
        self.assertFalse(self.record.exists())
        run = self.search()
        record = run["record"]
        self.assertEqual(record["checks"],[s[0] for s in run["samples"][-2:]])
        self.assertEqual(len(set(record["observed"])),len(run["samples"]))
        for _,predictions,y in run["samples"][-2:]:
            self.assertEqual(predictions,[y])
        self.assertLess(record["kept"],record["tried"])
        self.assertIsNone(self.search(mode="stateless")["record"]["tree"])
        self.assertIsNone(self.search(cap=record["tried"]-1)["record"]["tree"])
        self.assertEqual(self.search(cap=record["tried"]),run)
        self.assertIsNone(self.search(cap=1)["record"]["tree"])

    def test_stalled_device_reopens_with_a_newly_learned_primitive(self):
        r = self.chat("Study costs for pump")
        self.assertIn("Separate 3 programs",r)
        self.assertIn("No supported cost program",r)
        self.assertIn("Verified the cost program",self.chat("Study costs for cargo lift"))
        result = self.chat("Research costs")
        self.assertIn("Cost research on pump",result)
        self.assertIn("Trying verified programs from cargo-lift",result)
        self.assertIn("two fresh challenges",result)
        self.assertIn("Estimated cost 229 tokens.",self.chat("Predict cost for pump | halt coast run halt run"))
        # The entire imported expression was reverified locally on the new
        # device. Its execution does not require the old device at runtime.
        self.meter.unlink()
        self.assertIn("Estimated cost 229 tokens.",self.chat("Imagine: Predict cost for pump | halt coast run halt run"))
        self.assertIn("Cost research on pump",self.chat("What did you learn?"))

    def test_unread_counterexample_changes_neither_search_nor_predictions_until_challenged(self):
        expected = self.search()
        self.assertNotIn("lift boost boost",expected["record"]["observed"])
        self.meter.write_text(self.meter.read_text().replace("111 lift boost boost","999 lift boost boost"))
        changed = self.search()
        self.assertEqual(changed["samples"],expected["samples"])
        self.assertEqual(changed["formula"],expected["formula"])
        self.assertIn("Estimated cost 111",self.chat("Predict cost for cargo lift | lift boost boost"))
        r = self.chat("Study costs for cargo lift")
        self.assertIn("Predicted 111, measured 999.",r)
        self.assertIn("withdrew",r)
        self.assertIn("need a verified",self.chat("Imagine: "+self.goal))
        self.assertFalse(self.probes.exists())

    def test_simulation_is_read_only_and_rejects_stale_sources_and_corrupt_state(self):
        r = self.chat("Imagine: "+self.goal,"Imagine: "+self.query)
        self.assertNotIn("Measured",r)
        self.assertFalse(self.record.exists())
        self.assertFalse(self.probes.exists())
        self.chat(self.query)
        previous = self.record.read_bytes()
        for path in (self.meter,self.tables/"cargo-lift.bench"):
            old = path.read_bytes()
            path.write_bytes(old+b"\n")
            self.assertIn("need a verified",self.chat("Imagine: "+self.goal))
            self.assertEqual(self.record.read_bytes(),previous)
            path.write_bytes(old)
        self.assertIn("need a recorded outcome",self.chat("Imagine: "+self.goal))
        self.assertFalse(self.probes.exists())
        self.record.write_bytes(previous[:-3])
        self.assertIn("could not verify",self.chat(self.goal))
        self.assertFalse(self.probes.exists())

    def test_refuses_bad_requests_before_experimenting(self):
        invalid = [self.goal.replace("joules","credits"),self.goal.replace("2 steps","6 steps"),
                   self.query+" unknown",self.query+" lift lift lift lift lift"]
        for query in invalid:
            self.assertNotIn("Measured",self.chat(query))
        self.assertFalse(self.record.exists())
        original = self.meter.read_text()
        for text in (original+"2 lift\n",original.replace("4 prime\n",""),
                     original+"1 unknown\n",original+"-1 lift lift lift lift\n"):
            self.meter.write_text(text)
            self.assertIn("need a matching",self.chat(self.query))
        self.assertFalse(self.record.exists())
        self.assertFalse(self.probes.exists())


if __name__ == "__main__":
    unittest.main(verbosity=2)
