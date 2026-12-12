"""One verified restore path, including a real Softwell image reload."""
from pathlib import Path
import json
import subprocess
import sys
import tempfile
import sequence_lessons as seq
import unittest

CHECK=Path(sys.argv.pop(1) if len(sys.argv)>1 else "out/memorycheck").resolve()
CHAT=Path(sys.argv.pop(1) if len(sys.argv)>1 else "out/chat").resolve()
MIND=Path(sys.argv.pop(1) if len(sys.argv)>1 else "out/memory-mind").resolve()
V=["v","x"]
SQUARE=["op","*",[V,V]]


class MindMemory(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name)
        (self.root/"out").mkdir()
        self.records=self.root/"episodes.txt"

    def run_check(self,*args):
        r=subprocess.run([CHECK,*map(str,args)],cwd=self.root,text=True,capture_output=True,timeout=90,check=True)
        return json.loads(r.stdout.splitlines()[-1])

    def store(self,records):
        self.records.write_text("\n".join(map(json.dumps,records))+"\n")

    def sample(self):
        return [["x^2",SQUARE,"numbers",7,3,4,2],
                ["sum",["op","sum",[V]],"lists",5,4,2,1],
                ["reverse",["op","rev",[V]],"lists",2,1,1,0]]

    def test_host_and_softwell_restore_identical_verified_state(self):
        self.store(self.sample())
        host=self.run_check("host",self.records)
        self.assertEqual(host["memory_restored"],3)
        self.assertEqual(host["after_task_tried"]["x^2"],7)
        image=self.root/"memory.swssd"
        self.assertGreater(self.run_check("seed",self.records,image)["saved"],0)
        softwell=self.run_check("softwell",image)
        self.assertEqual(host,softwell)
        self.assertEqual(host["tried"]["numbers"],7)
        self.assertEqual(host["won"]["lists"],5)
        self.assertEqual(host["episode_age"]["x^2"],4)
        meta=json.loads((self.root/"out/restore-trace.txt").read_text().splitlines()[0])
        self.assertEqual(len(meta["epi0"]),3)

    def test_wrong_answers_and_invalid_metadata_are_rejected(self):
        records=self.sample()
        records[0][1]=["q",99]
        records[1][4]=100
        records.append(["no current task",SQUARE,"numbers",1,1,0,0])
        self.store(records)
        report=self.run_check("host",self.records)
        self.assertEqual(list(report["episodes"]),["reverse"])
        self.assertEqual(report["memory_rejected"],3)
        self.assertGreater(report["next_day_work"],0)
        self.assertEqual(report["tried"]["numbers"],0)

    def test_word_dependencies_are_validated_before_execution(self):
        vocab=self.root/"vocab.txt"
        vocab.write_text("I I * p0 p0\n")
        rec=["x^2",["w",0,[V]],"numbers",7,3,4,2]
        self.store([rec])
        self.assertEqual(self.run_check("host",self.records,vocab)["memory_restored"],1)
        vocab.write_text("I I w0 p0\n")
        bad=subprocess.run([CHECK,"host",self.records,vocab],cwd=self.root,text=True,capture_output=True,timeout=45)
        self.assertGreater(bad.returncode,0)
        self.assertIn("invalid vocabulary",bad.stdout+bad.stderr)
        vocab.write_text("")
        self.assertEqual(self.run_check("host",self.records,vocab)["memory_restored"],0)

    def test_latest_record_wins_and_partial_tail_is_ignored(self):
        rec=self.sample()[0]
        stale=[*rec];stale[3]=2;stale[4]=1
        self.store([stale,rec])
        with self.records.open("a") as f:f.write('["unfinished')
        report=self.run_check("host",self.records)
        self.assertEqual(report["memory_restored"],1)
        self.assertEqual(report["tried"]["numbers"],7)
        self.assertEqual(report["task_won"]["x^2"],3)

    def test_valid_memory_outside_selected_curriculum_is_retained(self):
        # The driver selects only x^2 for its next numeric day. This other
        # current curriculum task must survive that narrower selection.
        tree=["op","+",[SQUARE,["q",1]]]
        self.store([["x^2 + 1",tree,"numbers",2,1,3,0]])
        report=self.run_check("host",self.records)
        self.assertEqual(report["memory_restored"],1)
        self.assertEqual(report["episodes"]["x^2 + 1"],tree)
        self.assertEqual(report["task_tried"]["x^2 + 1"],2)

    def test_fold_accumulator_scope_survives_restore(self):
        callback=["op","+",[["p",0],["v","e"]]]
        fold=["op","fold",[callback,["q",0],V]]
        self.store([["sum",fold,"lists",2,1,3,0]])
        self.assertEqual(self.run_check("host",self.records)["memory_restored"],1)
        vocab=self.root/"fold-vocab.txt"
        vocab.write_text("F2,L I fold p0 0 p1\n")
        self.store([["sum",["w",0,[callback,V]],"lists",2,1,3,0]])
        self.assertEqual(self.run_check("host",self.records,vocab)["memory_restored"],1)

    def test_chat_memory_requires_current_observations(self):
        profile=self.root/".pi-profile";profile.mkdir();(profile/"active").write_text("1\n")
        points=[(2,3),(3,4),(4,2),(5,3),(6,4),(7,2)]
        lines=[f"Example: pack {a} crates with {b} extras => {(a+b)*b}" for a,b in points]
        lines.append("pack 11 crates with 7 extras")
        subprocess.run([CHAT],cwd=self.root,input="\n".join(lines)+"\n",text=True,capture_output=True,check=True,timeout=45)
        state=json.loads((profile/"cognition.txt").read_text().strip().splitlines()[-1][:-4])
        name="pack @a crates with @b extras"
        rec=["chat:"+name,state["library"][name]["mind"],"lists",1,1,0,0]
        self.store([rec])
        self.assertEqual(self.run_check("host",self.records)["memory_restored"],1)
        with (profile/"demonstrations.txt").open("a") as f:f.write("\nanswer|pack 2 crates with 3 extras||999|end\n")
        self.assertEqual(self.run_check("host",self.records)["memory_restored"],0)

    def test_deciding_observation_is_required_on_both_backends(self):
        profile=self.root/".pi-profile"
        profile.mkdir()
        (profile/"active").write_text("1\n")
        turns=[f"Example: mix {i} bags with {i} bins => {2*i*i}" for i in range(1,7)]
        turns+=["mix 9 bags with 4 bins","Discovery answer: 6"]
        r=subprocess.run([CHAT],cwd=self.root,input="\n".join(turns)+"\n",text=True,
                         capture_output=True,check=True,timeout=45)
        self.assertIn("52\n",r.stdout)
        state=json.loads((profile/"cognition.txt").read_text().strip().splitlines()[-1][:-4])
        name="mix @a bags with @b bins"
        self.store([["chat:"+name,state["library"][name]["mind"],"lists",1,1,0,0]])
        image=self.root/"memory.swssd"
        self.assertGreater(self.run_check("seed",self.records,image)["saved"],0)
        for mode,path in [("host",self.records),("softwell",image)]:
            self.assertEqual(self.run_check(mode,path)["memory_restored"],1)
        journal=profile/"demonstrations.txt"
        journal.write_text(journal.read_text().replace("answer|mix 1 bags with 2 bins||6|end",""))
        # Six fitting rows and the experiment summary remain. Neither can
        # replace the single missing observation that picked this program.
        for mode,path in [("host",self.records),("softwell",image)]:
            self.assertEqual(self.run_check(mode,path)["memory_restored"],0)

    def test_transfer_requires_original_distinction_on_restore(self):
        profile=self.root/".pi-profile"
        profile.mkdir()
        (profile/"active").write_text("1\n")
        rows=[(1,4),(2,7),(5,3),(1,9),(2,10),(5,6),(3,1),(3,8)]
        turns=[f"Example: charge {a} crates with {b} extras => {3*a+7 if a+b < 10 else 2*a+11}" for a,b in rows]
        turns.append("charge 7 crates with 9 extras")
        few=[(1,4),(6,3),(1,11),(6,8),(3,2),(3,10)]
        turns += [f"Example: cool {a} units for {b} minutes => {5*a+13 if a+b < 10 else 7*a+2}" for a,b in few]
        turns.append("cool 7 units for 9 minutes")
        subprocess.run([CHAT],input="\n".join(turns)+"\n",cwd=self.root,text=True,capture_output=True,check=True,timeout=45)
        state=json.loads((profile/"cognition.txt").read_text().strip().splitlines()[-1][:-4])
        name="cool @a units for @b minutes"
        entry=state["library"][name]
        self.assertEqual(entry["method"],"transferred distinction")
        self.store([["chat:"+name,entry["mind"],"lists",1,1,0,0]])
        image=self.root/"memory.swssd"
        self.assertGreater(self.run_check("seed",self.records,image)["saved"],0)
        for mode,path in [("host",self.records),("softwell",image)]:
            self.assertEqual(self.run_check(mode,path)["memory_restored"],1)
        # Correct only the source. The dependent episode still fits all its own rows.
        with (profile/"demonstrations.txt").open("a") as f:
            f.write("\nanswer|charge 1 crates with 4 extras||777|end\n")
        for mode,path in [("host",self.records),("softwell",image)]:
            self.assertEqual(self.run_check(mode,path)["memory_restored"],0)

    def test_cycle_coordinate_is_required_for_both_memory_backends(self):
        profile = self.root/".pi-profile"
        profile.mkdir()
        (profile/"active").write_text("1\n")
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
        state = json.loads((profile/"cognition.txt").read_text().strip().splitlines()[-1][:-4])
        name = "sort @a crates with @b shifts"
        entry = state["library"][name]
        self.assertEqual(entry["method"],"transferred cycle")
        self.store([["chat:"+name,entry["mind"],"lists",1,1,0,0]])
        image = self.root/"memory.swssd"
        self.assertGreater(self.run_check("seed",self.records,image)["saved"],0)
        for mode,path in [("host",self.records),("softwell",image)]:
            self.assertEqual(self.run_check(mode,path)["memory_restored"],1)
        with (profile/"demonstrations.txt").open("a") as f:
            f.write("\nanswer|rotate 1 trays with 1 steps||0|end\n")
        for mode,path in [("host",self.records),("softwell",image)]:
            self.assertEqual(self.run_check(mode,path)["memory_restored"],0)

    def test_sequence_requires_the_second_skill_on_both_memory_backends(self):
        profile = self.root/".pi-profile"
        profile.mkdir()
        (profile/"active").write_text("1\n")
        result = subprocess.run([CHAT],cwd=self.root,input="\n".join(seq.lesson())+"\n",
                                text=True,capture_output=True,check=True,timeout=45)
        self.assertIn("16907\n",result.stdout)
        state = json.loads((profile/"cognition.txt").read_text().strip().splitlines()[-1][:-4])
        name = seq.INVOICE.format(a="@a",b="@b")
        entry = state["library"][name]
        self.assertEqual(entry["call"][0],"then")
        self.store([["chat:"+name,entry["mind"],"lists",1,1,0,0]])
        image = self.root/"memory.swssd"
        self.assertGreater(self.run_check("seed",self.records,image)["saved"],0)
        for mode,path in [("host",self.records),("softwell",image)]:
            self.assertEqual(self.run_check(mode,path)["memory_restored"],1)
        with (profile/"demonstrations.txt").open("a") as f:
            f.write("\nanswer|rate 1 grams with 1 struts||99|end\n")
        for mode,path in [("host",self.records),("softwell",image)]:
            self.assertEqual(self.run_check(mode,path)["memory_restored"],0)

    def test_missing_source_invalidates_a_saved_operation_even_if_its_results_fit(self):
        profile=self.root/".pi-profile"
        profile.mkdir()
        (profile/"active").write_text("1\n")
        points=[(0,0),(1,0),(0,1),(1,1),(2,0),(0,2),(4,3),(3,5)]
        def fn(a,b): return 3*a*a+2*a*b+b+7
        turns=[f"Example: weigh {a} beams with {b} struts => {fn(a,b)}" for a,b in points]
        turns.append("weigh 5 beams with 4 struts")
        few=[(1,2),(2,3),(3,1),(4,3),(1,5)]
        turns += [f"Example: ship {a} beams with {b} struts => {5*fn(a,b)+11}" for a,b in few]
        turns.append("ship 5 beams with 4 struts")
        turns += [f"Example: bill {a} beams with {b} struts => {(5*fn(a,b)+11)**2+8}" for a,b in few]
        turns.append("bill 5 beams with 4 struts")
        subprocess.run([CHAT],input="\n".join(turns)+"\n",cwd=self.root,text=True,capture_output=True,check=True,timeout=45)
        path=profile/"cognition.txt"
        state=json.loads(path.read_text().strip().splitlines()[-1][:-4])
        name="ship @a beams with @b struts"
        source="weigh @a beams with @b struts"
        entry=state["library"][name]
        self.assertEqual(entry["call"],["use",[source],5,11])
        bill="bill @a beams with @b struts"
        child=state["library"][bill]
        self.assertEqual(child["call"],["*",[name,name],1,8])
        self.store([["chat:"+name,entry["mind"],"lists",1,1,0,0],
                    ["chat:"+bill,child["mind"],"lists",1,1,0,0]])
        image=self.root/"memory.swssd"
        self.assertGreater(self.run_check("seed",self.records,image)["saved"],0)
        for mode,storage in [("host",self.records),("softwell",image)]:
            self.assertEqual(self.run_check(mode,storage)["memory_restored"],2)
        del state["library"][source]
        with path.open("a") as f: f.write("\n"+json.dumps(state)+"|end\n")
        for mode,storage in [("host",self.records),("softwell",image)]:
            self.assertEqual(self.run_check(mode,storage)["memory_restored"],0)

    def test_checkpoint_replace_and_failed_commit_preserve_target(self):
        target=self.root/"checkpoint.txt";target.write_text("old checkpoint\n")
        (self.root/"checkpoint.txt.next-interrupted").write_text("partial")
        self.assertTrue(self.run_check("write",target)["saved"])
        self.assertEqual(target.read_text(),"complete checkpoint\n")
        directory=self.root/"existing";directory.mkdir();(directory/"kept").write_text("original")
        self.assertFalse(self.run_check("write",directory)["saved"])
        self.assertEqual((directory/"kept").read_text(),"original")
        self.assertFalse(list(self.root.glob("existing.next-*")))

    def test_native_sleep_entry_reloads_the_active_profile(self):
        profile=self.root/".pi-profile";profile.mkdir();(profile/"active").write_text("1\n")
        (profile/"pi_episodes.txt").write_text(json.dumps(self.sample()[0])+"\n")
        vocab=profile/"pi_vocab.txt";vocab.write_text("")
        genome=profile/"pi.genome";genome.write_text("days 1\nattempts 1\ncap 40\nshards 1\ndreams 0\n")
        trace=self.root/"out/native-trace.txt"
        r=subprocess.run([MIND,vocab,"half","nodream",genome,"-",trace],cwd=self.root,text=True,capture_output=True,timeout=90,check=True)
        self.assertIn("Pi wakes remembering 1 verified episodes",r.stdout)
        meta=json.loads(trace.read_text().splitlines()[0])
        self.assertEqual(meta["epi0"][0][0],"x^2")
        saved=[json.loads(line) for line in (profile/"pi_episodes.txt").read_text().splitlines()]
        self.assertTrue(any(rec[0]=="x^2" for rec in saved))
        self.assertFalse(list(profile.glob("*.next-*")))


if __name__=="__main__":unittest.main(verbosity=2)
