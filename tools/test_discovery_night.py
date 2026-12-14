"""Ordinary chat -> actual night consolidation -> Softwell word registry."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import sequence_lessons as seq
import unittest

CHAT = Path(sys.argv.pop(1) if len(sys.argv)>1 else "out/chat").resolve()
NIGHT = Path(sys.argv.pop(1) if len(sys.argv)>1 else "out/discoverynight").resolve()


class DiscoveryNight(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.profile = self.root / ".pi-profile"
        self.profile.mkdir()
        (self.profile / "active").write_bytes(b"1\n")
        (self.profile / "discovery-test").write_bytes(b"1\n")
        (self.root / "out").mkdir()
        self.patterns = ["pack {a} crates with {b} extras", "ship {a} pallets with {b} bundles", "stack {a} boxes with {b} tiers"]
        functions = [lambda a,b:(a+b)*b,lambda a,b:(a+b)*b+a,lambda a,b:(a+b)*b*a]
        points = [(2,3),(3,4),(4,2),(5,3),(6,4),(7,2)]
        for pattern,fn in zip(self.patterns,functions):
            lines = [f"Example: {pattern.format(a=a,b=b)} => {fn(a,b)}" for a,b in points]
            lines.append(pattern.format(a=11,b=7))
            r = subprocess.run([CHAT],input="\n".join(lines)+"\n",text=True,capture_output=True,cwd=self.root,timeout=30)
            self.assertEqual(r.returncode,0,r.stdout+r.stderr)

    def run_night(self,mode="fixture",replacement=None):
        args=[str(NIGHT),mode]
        if replacement is not None:
            path=self.root/"changed.txt"
            path.write_bytes(replacement.encode())
            args.append(str(path))
        r=subprocess.run(args,cwd=self.root,text=True,capture_output=True,timeout=180)
        self.assertEqual(r.returncode,0,r.stdout+r.stderr)
        return json.loads(r.stdout.splitlines()[-1])

    def test_actual_gate_and_registry(self):
        report=self.run_night()
        self.assertEqual(report["imported"],3)
        self.assertGreater(len(report["registry"]),0)
        self.assertEqual(len(report["registry"]),len(report["library"]))
        self.assertEqual(len(report["database"]),3)
        self.assertEqual(report["restored_after_rebuild"],3)
        for manifest in report["registry"]:
            cert=manifest[5]
            self.assertTrue(cert[0])
            self.assertTrue(cert[1])
            self.assertGreater(cert[6],0)
            self.assertGreaterEqual(cert[2],cert[3])
            self.assertLessEqual(cert[4],cert[5])
            self.assertEqual(manifest[8],1)

    def test_counterexample_withdraws_database_interpretation(self):
        data=(self.profile/"demonstrations.txt").read_text()
        data+="\nanswer|pack 2 crates with 3 extras||99|end\n"
        report=self.run_night(replacement=data)
        self.assertEqual(len(report["after_withdrawal"]),2)
        self.assertTrue(all(not r[0].startswith("chat:pack") for r in report["after_withdrawal"]))

    def test_night_rechecks_energy_learned_from_body_visits(self):
        name = "chat:walk from @a to @b"
        turns = ["Body episode 4 0 1"] + [f"Body visit {n}" for n in (6, 3, 7, 1, 8, 2)]
        subprocess.run([CHAT], cwd=self.root, input="\n".join(turns)+"\nBody record energy\n",
                       text=True, capture_output=True, check=True, timeout=45)
        data = (self.profile/"demonstrations.txt").read_text()
        self.assertEqual(data.count("|body-energy|"), 6)
        # The observations become a verified program on the first new query.
        self.assertNotIn(name, self.run_night("practice")["episodes"])
        result = subprocess.run([CHAT], cwd=self.root, input="walk from 9 to 2\n",
                                text=True, capture_output=True, check=True, timeout=45)
        self.assertEqual(result.stdout.splitlines()[0], "14")
        report = self.run_night("practice", replacement=data+"\nanswer|walk from 2 to 8||99|end\n")
        self.assertIn(name, report["episodes"])
        self.assertEqual(report["restored_after_rebuild"], 4)
        saved = {row[0] for row in report["database"]}
        self.assertIn(name, saved)
        self.assertEqual({row[0] for row in report["after_withdrawal"]}, saved - {name})

    def test_night_rechecks_the_deciding_observation(self):
        journal=self.profile/"demonstrations.txt"
        # A five-row fit still exists, but dropping a recorded row requires
        # a new decision by chat before the night can import that program.
        journal.write_bytes(journal.read_bytes().replace(b"answer|pack 2 crates with 3 extras||15|end",b""))
        report=self.run_night()
        self.assertEqual(report["imported"],2)
        self.assertFalse(any(r[0].startswith("chat:pack") for r in report["database"]))

    def test_night_rechecks_the_sources_of_composed_operations(self):
        points = [(0,0),(1,0),(0,1),(1,1),(2,0),(0,2),(4,3),(3,5)]
        def weight(a,b): return 3*a*a+2*a*b+b+7
        turns = [f"Example: weigh {a} beams with {b} struts => {weight(a,b)}" for a,b in points]
        turns.append("weigh 5 beams with 4 struts")
        few = [(1,2),(2,3),(3,1),(4,3),(1,5)]
        turns += [f"Example: price {a} beams with {b} struts => {weight(a,b)**2+8}" for a,b in few]
        turns.append("price 5 beams with 4 struts")
        turns += [f"Example: bill {a} beams with {b} struts => {weight(a,b)**2+weight(a,b)+15}" for a,b in few]
        turns.append("bill 5 beams with 4 struts")
        r = subprocess.run([CHAT],cwd=self.root,input="\n".join(turns)+"\n",capture_output=True,
                           text=True,check=True,timeout=45)
        self.assertIn("15884\n",r.stdout)
        self.assertIn("16017\n",r.stdout)
        data = (self.profile/"demonstrations.txt").read_text()
        report = self.run_night(replacement=data+"\nanswer|weigh 1 beams with 1 struts||99|end\n")
        self.assertEqual(report["imported"],6)
        self.assertEqual(report["restored_after_rebuild"],6)
        self.assertEqual(len(report["database"]),6)
        self.assertEqual(len(report["after_withdrawal"]),3)
        self.assertFalse(any(r[0].startswith(("chat:price","chat:weigh","chat:bill")) for r in report["after_withdrawal"]))

    def test_night_rechecks_the_transferred_coordinate(self):
        source = [(a,b) for b in (0,1) for a in range(5)]+[(4,4),(6,2)]
        target = [(a,0) for a in range(5)]+[(1,3),(3,4)]
        turns = []
        for pattern,points,levels in [
            ("rotate {a} trays with {b} steps",source,[17,4,13,8,21]),
            ("sort {a} crates with {b} shifts",target,[42,9,12,25,6]),
        ]:
            turns.extend(f"Example: {pattern.format(a=a,b=b)} => {levels[(a+2*b)%5]}"
                         for a,b in points)
            turns.append(pattern.format(a=11,b=7))
        result = subprocess.run([CHAT],cwd=self.root,input="\n".join(turns)+"\n",
                                text=True,capture_output=True,check=True,timeout=45)
        self.assertIn("42\n",result.stdout)
        data = (self.profile/"demonstrations.txt").read_text()
        report = self.run_night(replacement=data+"\nanswer|rotate 1 trays with 1 steps||0|end\n")
        self.assertEqual(report["imported"],5)
        self.assertEqual(report["restored_after_rebuild"],5)
        self.assertEqual(len(report["after_withdrawal"]),3)
        self.assertFalse(any(r[0].startswith(("chat:rotate","chat:sort"))
                             for r in report["after_withdrawal"]))

    def test_night_withdraws_a_sequence_when_the_first_skill_changes(self):
        result = subprocess.run([CHAT],cwd=self.root,input="\n".join(seq.lesson())+"\n",
                                text=True,capture_output=True,check=True,timeout=45)
        self.assertIn("16907\n",result.stdout)
        data = (self.profile/"demonstrations.txt").read_text()
        report = self.run_night(replacement=data+"\nanswer|weigh 1 beams with 1 struts||99|end\n")
        self.assertEqual(report["imported"],6)
        self.assertEqual(report["restored_after_rebuild"],6)
        self.assertIn("chat:invoice @a beams with @b struts",[r[0] for r in report["database"]])
        self.assertEqual(len(report["after_withdrawal"]),4)
        self.assertFalse(any(r[0].startswith(("chat:weigh","chat:invoice"))
                             for r in report["after_withdrawal"]))

    def test_alias_does_not_inflate_real_use_count(self):
        path=self.profile/"cognition.txt"
        state=json.loads(path.read_text().strip().splitlines()[-1][:-4])
        name=next(k for k in state["library"] if k.startswith("pack"))
        alias=name.replace("pack","wrap")
        state["library"][alias]=state["library"][name]
        with path.open("a", newline="\n") as f:
            f.write("\n"+json.dumps(state)+"|end\n")
        obs=self.profile/"demonstrations.txt"
        rows=[r.replace("pack","wrap") for r in obs.read_text().splitlines() if "|pack " in r]
        with obs.open("a", newline="\n") as f:
            f.write("\n"+"\n".join(rows)+"\n")
        self.assertEqual(self.run_night()["imported"],3)

    def test_real_practice_curriculum_gate(self):
        report=self.run_night("practice")
        self.assertEqual(report["imported"],3)
        self.assertGreater(len(report["probes"]),0)
        for manifest in report["registry"]:
            cert=manifest[5]
            self.assertTrue(cert[0] and cert[1])
            self.assertGreater(cert[6],0)
            self.assertGreaterEqual(cert[2],cert[3])
            self.assertLessEqual(cert[4],cert[5])
        print(f"Real practice gate: {len(report['registry'])} words admitted, {len(report['probes'])} probe records.")

    def test_night_word_returns_to_new_chat_with_ablation(self):
        self.run_night()
        vocabulary=(self.profile/"pi_vocab.txt").read_text()
        # Remove chat's discovery cache: only the genuinely admitted native
        # word may carry the earlier program into this new task.
        (self.profile/"cognition.txt").unlink()
        (self.profile/"demonstrations.txt").write_text("")
        pattern="send {a} parcels with {b} cushions"
        points=[(2,3),(3,4),(4,2),(5,3),(6,4),(7,2)]
        lines=[f"Example: {pattern.format(a=a,b=b)} => {(a+b)*b+a}" for a,b in points]
        subprocess.run([CHAT],input="\n".join(lines)+"\n",text=True,capture_output=True,cwd=self.root,check=True)
        query=pattern.format(a=11,b=7)+"\n"
        (self.profile/"pi_vocab.txt").write_text("")
        absent=subprocess.run([CHAT],input=query,text=True,capture_output=True,cwd=self.root,check=True)
        self.assertIn("No verified program fits",absent.stdout)
        (self.profile/"pi_vocab.txt").write_bytes(vocabulary.encode())
        present=subprocess.run([CHAT],input=query,text=True,capture_output=True,cwd=self.root,check=True)
        self.assertTrue(present.stdout.startswith("137\n"),present.stdout)
        restarted=subprocess.run([CHAT],input=pattern.format(a=17,b=9)+"\n",text=True,capture_output=True,cwd=self.root,check=True)
        self.assertTrue(restarted.stdout.startswith("251\n"),restarted.stdout)


if __name__ == "__main__":
    unittest.main(verbosity=2)
