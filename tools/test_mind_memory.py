"""One verified restore path, including a real Softwell image reload."""
from pathlib import Path
import json
import subprocess
import sys
import tempfile
import sequence_lessons as seq
import unittest
from profile_checkpoint import ProfileStore

CHECK=Path(sys.argv.pop(1) if len(sys.argv)>1 else "out/memorycheck").resolve()
CHAT=Path(sys.argv.pop(1) if len(sys.argv)>1 else "out/chat").resolve()
MIND=Path(sys.argv.pop(1) if len(sys.argv)>1 else "out/memory-mind").resolve()
MINDSVC=Path(sys.argv.pop(1)).resolve() if len(sys.argv)>1 else None
V=["v","x"]
SQUARE=["op","*",[V,V]]

# Stop at the actual logical worker boundaries, without racing a kill
# against the atomic file or image replacement.
RESUME_DRIVER = r'''
import "../../src/pi/mindcore.pi"

# Insert a proposal under the exact key the live attempt will request.
# A miss must repair it. A second lookup must agree with the live attempt.
skill check_offer(t,d,lib,active,pl,pre,g,offer,expected) -> Any {
  let cold = attempt_cached(null,t,d,lib,active,pl,pre,g)[0]
  let key = cache_key(g,d,t,lib,active,[],null)
  let cache = {"hits":0,"misses":0,"map":put({},key,offer)}
  let first = attempt_cached(cache,t,d,lib,active,pl,pre,g)
  let next = attempt_cached(first[1],t,d,lib,active,pl,pre,g)
  if first[0] != cold or next[0] != cold or first[1]["hits"] != expected or next[1]["hits"] != expected+1 {
    do fail("cache disagrees with practice " ++ json_text([offer,cold,first[0],first[1]["hits"]]))
  }
  return cold
}

skill main() -> Any {
  if arg(1) == "offers" {
    # A gain cannot conceal a lost solution, even with repeated labels.
    let lost = ["numbers","same","candidate",0,9,1,10]
    let gain = ["numbers","same","candidate",1,9,0,10]
    let kept = ["numbers","same","candidate",1,9,1,10]
    if probe_retains([lost,gain]) or not probe_retains([kept,gain]) {
      do fail("a new word must preserve individual successes")
    }
    let g = genome_of("days 1\nattempts 1\ncap 500\nmaxsize 2\nfallback 0\ndreams 0\nnightwords 0")
    let task = ["x^2",fn(n) => n*n]
    let st = live_state(g,null,put(all_tasks(false),"numbers",[task]))
    let pre = st["pre"]
    let pl = [st["pl"][0],st["pl"][1],[],null]
    let lib = word_decode_local("I I * p0 p0")
    let square = ["w",0,[V("n")]]
    let forged = [square,1,null,0]
    let cold = check_offer(task,"numbers",lib,[false],pl,pre,g,forged,0)
    do check_offer(task,"numbers",lib,[false],pl,pre,g,[null,1,square,0],0)
    do check_offer(task,"numbers",lib,[false],pl,pre,g,[square,1,null,2],0)
    let prior = memory_restore([["x^2",square,"numbers",1,1,0,0]],lib,all_tasks(false),pre,false)
    # An enabled alias cannot authorize another address. An enabled
    # caller may depend on a dormant word inside its own definition.
    let alias = check_offer(task,"numbers",lib ++ lib,[false,true],pl,pre,g,forged,0)
    let nested = word_decode_local("I I * p0 p0\nI I w0 p0")
    let caller = practice_attempt(task,"numbers",nested,[false,true],pl,pre,g)
    do check_offer(task,"numbers",nested,[false,true],pl,pre,g,caller,1)
    # Temporary recall applies to a verified win, never a failed proposal.
    let inc = find_task(list_tasks(),"add one to each")
    let words = word_decode_local("L L map + e 1 p0")
    let recall = put(g,"__recall",1)
    let win = practice_attempt(inc,"lists",words,[false],pl,pre,recall)
    do check_offer(inc,"lists",words,[false],pl,pre,recall,win,1)
    do check_offer(inc,"lists",words,[false],pl,pre,g,win,0)
    do check_offer(inc,"lists",words,[false],pl,pre,recall,[null,1,win[0],0],0)
    # Transport can use a sibling's slot, but cannot substitute its alias.
    let src = ["text","letters",win[0],task_sig(examples_of(inc[1],train_inputs("text")))]
    let transport = put(put(g,"analogy",1),"__solved",[src])
    let direct = [win[0],1,null,2]
    let wrong = [["w",1,[V("x")]],1,null,2]
    do check_offer(inc,"lists",words ++ words,[false,false],pl,pre,transport,direct,1)
    do check_offer(inc,"lists",words ++ words,[false,false],pl,pre,transport,wrong,0)
    # The second proposal of a night must be tried at its new address.
    let probe = effort_probe(word_decode_local("I I + p0 1"),lib[0],{"numbers":true},put(st,"tried",{}))
    return json_text([cold[0],prior["restored"],alias[0],caller[0],win[0],probe[1],probe[2]])
  }
  if arg(1) == "practice" {
    # The ordinary search only sees the identity. A real practice
    # solution also has to give the bonus at the extra input 12.
    let task = ["bonus",fn(n) => if n == 12 { 99 } else { n }]
    let tasks = put(all_tasks(false),"numbers",[task])
    let g = genome_of("days 1\nattempts 1\ncap 40\ndreams 0\nnightwords 0\n")
    let st = live_state(g,null,tasks)
    let pl = [st["pl"][0],st["pl"][1],[],null]
    let key = cache_key(g,"numbers",task,[],[],[],null)
    let offer = attempt_task_g(task,"numbers",[],[],pl,st["pre"],g)
    let cache = {"hits":0,"misses":0,"map":put({},key,offer)}
    let cold = attempt_cached(cache,task,"numbers",[],[],pl,st["pre"],g)
    let warm = attempt_cached(cold[1],task,"numbers",[],[],pl,st["pre"],g)
    let probe = effort_probe([],word_decode_local("I I + p0 1")[0],{"numbers":true},put(st,"tried",{}))
    let day = live_day(st,1)
    let answer = O("ite",[O("==",[V("n"),Q(12)]),Q(99),V("n")])
    let old = [["bonus",answer,"numbers",1,1,4,0]]
    let g = put(put(g,"attempts",0),"retrieval",1)
    let resumed = live_state(g,{"lib":[],"episodes":old},tasks)
    let night = live_night(live_day(resumed,1),1)
    return json_text([offer,cold[0],cold[1]["misses"],warm[0],warm[1]["hits"],
      day["episodes"],day["won"]["numbers"],resumed["memory_restored"],night["retrieval_failed"],
      night["episodes"]["bonus"] == answer,[probe[1],probe[2],probe[5]]])
  }
  let g = genome_of("days 3\nattempts 0\ncap 40\ndreams 0\nnightwords 0\n")
  let g = put(g,"__lessons",load_lessons(read_file("lessons")))
  let g = put(g,"__defer_trace",1)
  let tasks = all_tasks(false)
  let st = null
  if arg(1) == "save" {
    let g = put(put(g,"__profile_discoveries",1),"__epi_in","episodes.txt")
    let st = live_state(g,"vocab",tasks)
    let st = live_night(live_day(st,1),1)
    if arg(2) == "night" { let st = live_day(st,2) }
    let end = if arg(2) == "complete" { 1 } else { 3 }
    let phase = if arg(2) == "night" { "night" } else { "day" }
    if not checkpoint_write("saved",mind_checkpoint_value(st,2,phase,end)) { return null }
  } else {
    let st = live_state(g,null,tasks)
    let g = st["g"]
    if arg(1) == "host" {
      let g = put(put(g,"__profile_discoveries",1),"__checkpoint",chat_data("pi_mind.state"))
    }
    if arg(1) == "image" { let g = put(g,"__managed_image",1) }
    let value = checkpoint_parse(read_file("saved"))
    if arg(2) == "legacy" { let value = put(value,"taught_ids",null) }
    let st = mind_checkpoint_restore(put(st,"g",g),value)
    if arg(2) == "practice" { let st = live_day(st,2) }
  }
  let out = {}
  for key in ["episodes","episode_age","episode_retrieved","task_tried","tried","won","active",
      "consts","fcounts","sigcounts","memory_restored","memory_rejected","chat_imported","rot",
      "checkpoint_day","checkpoint_phase","checkpoint_end","applied","taught_rewrites","rewrites"] {
    let out = put(out,key,st[key])
  }
  let near = []
  for item in st["nearmiss"] { let near = append(near,item[1][0]) }
  return json_text(put(put(out,"nearmiss",near),"nm_done",st["nm_done"]))
}
'''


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

    @classmethod
    def resume_driver(cls):
        if not hasattr(cls, "_resume"):
            root = Path(__file__).resolve().parents[1]
            (root / "out").mkdir(exist_ok=True)
            tmp = tempfile.TemporaryDirectory(dir=root / "out")
            cls.addClassCleanup(tmp.cleanup)
            src = Path(tmp.name) / "resume.pi"
            src.write_bytes(RESUME_DRIVER.encode())
            compiler = root / "out" / ("t_g2" + CHECK.suffix)
            if not compiler.exists():
                compiler = root / "seed" / ("pic" + CHECK.suffix)
            binary = src.with_suffix(CHECK.suffix)
            subprocess.check_output([compiler, src, binary], cwd=root, timeout=120)
            cls._resume = binary
        return cls._resume

    def resume(self, worker, phase="day"):
        out = subprocess.check_output([self.resume_driver(), worker, phase], cwd=self.root,
                                      text=True, timeout=60)
        return json.loads(out.splitlines()[-1])

    def append_record(self,path,record):
        # The native Pi journal uses literal LF and checks the |end suffix.
        with path.open("a",encoding="utf-8",newline="\n") as f:
            f.write("\n"+record+"|end\n")

    def managed_service(self):
        # The golden suite already built a matching t_mindsvc. Support
        # existing three-argument standalone invocations in a clean tree.
        if MINDSVC is not None:
            return MINDSVC
        if MIND.stem == "t_mind":
            return MIND.with_name("t_mindsvc"+MIND.suffix)
        root = Path(__file__).resolve().parents[1]
        service = self.root/"out"/("mindsvc"+MIND.suffix)
        subprocess.run([root/"out"/("pic"+MIND.suffix),"examples/native/mindsvc.pi",service],
                       cwd=root,check=True,capture_output=True,timeout=90)
        return service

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

    def test_standalone_vocabulary_cannot_truncate_or_mistype_a_word(self):
        vocab = self.root / "vocabulary"
        # A first run can restore a self-contained program without a
        # vocabulary file. An invalid existing vocabulary is different.
        self.store([self.sample()[0]])
        self.assertEqual(self.run_check("host", self.records, vocab)["memory_restored"], 1)
        self.store([["x^2", ["w", 0, [V]], "numbers", 1, 1, 0, 0]])
        for source in ("I I * p0 p0 ignored", "I L * p0 p0"):
            with self.subTest(source=source):
                vocab.write_text(source)
                bad = subprocess.run([CHECK, "host", self.records, vocab], cwd=self.root,
                                     text=True, capture_output=True, timeout=45)
                self.assertNotEqual(bad.returncode, 0)
                self.assertIn("invalid vocabulary", bad.stdout + bad.stderr)

    def test_cache_preserves_word_offers_recall_and_transport(self):
        cold, restored, alias, caller, recalled, with_word, without = self.resume("offers")
        self.assertIsNone(cold)
        self.assertEqual(restored, 1)
        self.assertEqual(alias, ["w", 1, [["v", "n"]]])
        self.assertEqual(caller, alias)
        self.assertEqual(recalled, ["w", 0, [["v", "x"]]])
        self.assertEqual((with_word, without), (1, 0))

    def test_practice_cache_and_retrieval_reject_the_same_partial_solution(self):
        offer, cold, misses, warm, hits, episodes, wins, restored, failed, kept, gate = self.resume("practice")
        self.assertEqual(offer[0], ["v", "n"])
        self.assertEqual((misses, hits), (1, 1))
        self.assertEqual(warm, cold)
        self.assertIsNone(cold[0])
        self.assertEqual(cold[1], offer[1])
        self.assertEqual((episodes, wins), ({}, 0))
        self.assertEqual((restored, failed, kept), (1, 1, True))
        self.assertEqual(gate, [0, 0, 1])  # neither arm solved the single probe

    def test_latest_record_wins_and_partial_tail_is_ignored(self):
        rec=self.sample()[0]
        stale=[*rec];stale[3]=2;stale[4]=1
        self.store([stale,rec])
        with self.records.open("a") as f:f.write('["unfinished')
        report=self.run_check("host",self.records)
        self.assertEqual(report["memory_restored"],1)
        self.assertEqual(report["tried"]["numbers"],7)
        self.assertEqual(report["task_won"]["x^2"],3)

    def test_a_valid_json_prefix_is_not_an_episode(self):
        first, second, last = map(json.dumps, self.sample())
        self.records.write_text(first + "," + second + "\n" + last + "\n")
        report = self.run_check("host", self.records)
        self.assertEqual(list(report["episodes"]), ["reverse"])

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
        image=self.root/"demonstration.swssd"
        self.run_check("seed",self.records,image)
        for mode,path in [("host",self.records),("softwell",image)]:
            report=self.run_check(mode,path)
            self.assertEqual(report["memory_restored"],1)
            self.assertEqual(report["task_won"][rec[0]],1)
            self.assertEqual((report["tried"]["lists"],report["won"]["lists"]),(0,0))
        self.append_record(profile/"demonstrations.txt","answer|pack 2 crates with 3 extras||999")
        self.assertEqual(self.run_check("host",self.records)["memory_restored"],0)

    def test_a_partial_cache_cannot_choose_an_alias_over_the_current_journal(self):
        profile = self.root / ".pi-profile"
        profile.mkdir()
        (profile / "active").write_bytes(b"1\n")
        points = [(2,3),(3,4),(4,2),(5,3),(6,4),(7,2)]
        turns = []
        for verb in ("zinc", "argon"):
            pattern = verb + " {a} crates with {b} extras"
            turns.extend(seq.examples(pattern, points, lambda a,b: (a+b)*b))
            turns.append(pattern.format(a=11, b=7))
        turns.append("What did you learn recently?")
        reply = subprocess.check_output([CHAT], cwd=self.root, text=True, timeout=45,
                                        input="\n".join(turns)+"\n")
        snapshot = (profile/"cognition.txt").read_bytes().strip().splitlines()[-1]
        library = json.loads(snapshot[:-4])["library"]
        first, alias = [verb + " @a crates with @b extras" for verb in ("argon", "zinc")]
        tree = library[first]["mind"]
        self.assertEqual(tree, library[alias]["mind"])
        self.assertIn("1 rule from examples including " + first, reply)
        # Neither an older local journal nor the image index is complete.
        # Which entry survived must have no effect on the winning name.
        for name, count in ((alias, 0), (first, 1)):
            self.store([["chat:" + name, tree, "lists", 1, 1, 7, 3]])
            image = self.root / "memory.swssd"
            self.run_check("seed", self.records, image)
            for mode, path in (("host", self.records), ("softwell", image)):
                with self.subTest(name=name, mode=mode):
                    state = self.run_check(mode, path)
                    self.assertEqual(state["memory_restored"], count)
                    self.assertEqual(state["memory_rejected"], 1-count)

    def test_saved_transfer_respects_the_same_journal_limit_and_name_collisions(self):
        store, _, _ = self.managed_workers()
        profile = self.root / ".pi-profile"
        vocab = profile / "pi_vocab.txt"
        vocab.write_text("L I head p0")
        pattern = "batch @a with @b plus @c"
        self.store([["chat:" + pattern, ["w", 0, [V]], "lists", 1, 1, 7, 3]])
        lines = [f"answer|batch {a} with 2 plus 5||{a}|end" for a in range(1, 9)]
        library = {}
        # Fill each pair slot with a different verified program. The
        # transfer is the sole record in the partial local cache.
        for n, suffix in enumerate((a+b for a in "abcd" for b in "abcdefgh"), 20):
            name = "cost" + suffix
            rows = [[[a, a%3+2], a+n] for a in range(1, 7)]
            lines.extend(f"answer|{name} {a} bins with {b} pins||{y}|end" for (a,b),y in rows)
            library[name + " @a bins with @b pins"] = {
                "method": "forward enumeration", "examples": rows,
                "mind": ["op", "+", [["op", "head", [V]], ["q", n]]],
                "tree": ["+", ["v", 0], ["k", n]]}
        with store.session():
            (profile / "demonstrations.txt").write_bytes(("\n".join(lines) + "\n").encode())
            available = dict(list(library.items())[:31])
            for snapshot, expected in ((available, 1), (library, 0), ({pattern: {}}, 0), (available, 1)):
                self.append_record(profile / "cognition.txt", json.dumps({"version": 1, "library": snapshot}))
                state = self.run_check("host", self.records, vocab)
                self.assertEqual(state["memory_restored"], expected)
                self.assertEqual(state["memory_rejected"], 1-expected)

    def test_teacher_history_requires_complete_unambiguous_tasks(self):
        profile = self.root / ".pi-profile"
        profile.mkdir()
        (profile / "active").write_bytes(b"1\n")
        lesson = profile / "chat_lessons.txt"
        episodes = profile / "pi_episodes.txt"
        records = [["taught: parcel count", ["v", "n"], "numbers", 1, 1, 0, 0],
                   ["taught: total", ["op", "sum", [V]], "lists", 1, 1, 0, 0]]
        episodes.write_bytes(("\n".join(map(json.dumps, records)) + "\n").encode())

        def history(text):
            lesson.write_bytes(text.encode())
            reply = subprocess.check_output([CHAT, "ask", "What did you learn recently?"],
                                            cwd=self.root, text=True, timeout=45)
            self.assertEqual(lesson.read_bytes(), text.encode())
            return reply

        count = "task numbers parcel count := n\n"
        total = "task lists total := fold + p0 e 0 x"
        # Complete final lines need no newline. A fold owns its accumulator.
        self.assertIn("2 practice tasks", history(count + count + total))
        for conflict in ("task numbers parcel count := + n n\n", "task lists parcel count := len x\n"):
            with self.subTest(conflict=conflict):
                reply = history(count + conflict + count + total)
                self.assertIn("1 practice task including taught: total", reply)

        # A torn or malformed correction must not expose the stale first
        # definition or feed a partial prefix to the recursive parser.
        for line in ("task numbers parcel count :=", "task numbers parcel count := + n",
                     "rewrite parcel count := * n", "task numbers parcel count := n n",
                     "task numbers parcel count := w0 n", "task numbers parcel count := p0",
                     "task numbers parcel count := " + "digsum " * 300 + "n"):
            with self.subTest(line=line[:48]):
                self.assertNotIn("taught: parcel count", history(count + line))

    def test_restored_chat_program_must_expand_to_the_current_rule(self):
        profile = self.root / ".pi-profile"
        profile.mkdir()
        (profile / "active").write_bytes(b"1\n")
        lesson = "pack {a} crates with {b} extras"
        points = [(2,3), (3,4), (4,2), (5,3), (6,4), (7,2)]
        turns = seq.examples(lesson, points, lambda a,b: (a+b)*b) + [lesson.format(a=11, b=7)]
        replies = subprocess.check_output([CHAT], cwd=self.root, input="\n".join(turns)+"\n",
                                         text=True, timeout=45)
        self.assertIn("126\n", replies)
        name = lesson.format(a="@a", b="@b")
        saved = (profile / "cognition.txt").read_bytes().strip().splitlines()[-1]
        rule = json.loads(saved[:-4])["library"][name]["mind"]

        # No training example has eleven crates. This extra branch fits
        # every stored row but would answer 777 on the actual question.
        test = ["op", "==", [["op", "head", [V]], ["q", 11]]]
        other = ["op", "ite", [test, ["q", 777], rule]]
        self.store([["chat:"+name, other, "lists", 1, 1, 0, 0]])
        image = self.root / "memory.swssd"
        self.assertGreater(self.run_check("seed", self.records, image)["saved"], 0)
        for mode, path in (("host", self.records), ("softwell", image)):
            with self.subTest(mode=mode):
                restored = self.run_check(mode, path)
                self.assertEqual(restored["memory_rejected"], 1)
                self.assertNotIn("chat:"+name, restored["episodes"])

        # Night can compress the same rule into a local word. Preserve
        # that reference and its history when the expansion still matches.
        vocab = self.root / "vocab.txt"
        vocab.write_text("L I * + head p0 last p0 last p0\n")
        compressed = ["w", 0, [V]]
        self.store([["chat:"+name, compressed, "lists", 1, 1, 7, 3]])
        restored = self.run_check("host", self.records, vocab)
        self.assertEqual(restored["episodes"]["chat:"+name], compressed)
        self.assertEqual(restored["episode_age"]["chat:"+name], 7)

    def test_partial_resume_withdraws_sources_dependents_and_list_priors(self):
        store, teach, _ = self.managed_workers()
        teach(*seq.lesson())
        source, rate, child = ("chat:" + p.format(a="@a", b="@b")
                               for p in (seq.WEIGH, seq.RATE, seq.INVOICE))
        journal = self.root / ".pi-profile/demonstrations.txt"
        original = journal.read_bytes()
        (self.root / "vocab").write_bytes(b"I I * p0 p0\nI I * 3 w0 p0\n")
        self.store([self.sample()[1]])
        with store.session():
            for phase in ("day", "night"):
                journal.write_bytes(original)
                before = self.resume("save", phase)
                self.assertEqual(set(before["episodes"]), {source, rate, child, "sum"})
                self.assertEqual(before["active"]["lists"], [1, 1])
                self.append_record(journal, "answer|weigh 3 beams with 5 struts||999")
                for worker in ("host", "image", "independent"):
                    with self.subTest(phase=phase, worker=worker):
                        after = self.resume(worker)
                        managed = worker != "independent"
                        kept = {"sum", rate} if managed else {"sum"}
                        self.assertEqual(set(after["episodes"]), kept)
                        for field in ("episode_age", "episode_retrieved", "task_tried"):
                            self.assertEqual(after[field], {k: v for k,v in before[field].items() if k in kept})
                        for field in ("rot", "tried", "won"):
                            self.assertEqual(after[field], before[field])
                        self.assertEqual([after["checkpoint_day"], after["checkpoint_phase"],
                                          after["checkpoint_end"]], [2, phase, 3])
                        self.assertEqual(after["active"]["lists"], [int(managed), 0])
                        self.assertEqual(after["consts"]["lists"], [11] if managed else [])
                        self.assertNotIn("w:1", after["fcounts"]["lists"])
                        self.assertEqual(after["chat_imported"], int(managed))
                        self.assertEqual(after["memory_restored"], len(kept))
                        self.assertEqual(after["memory_rejected"], 4-len(kept))

    def test_teacher_alternate_survives_only_while_the_proposal_is_current(self):
        store, _, _ = self.managed_workers()
        self.store([self.sample()[1]])
        lesson = self.root / "lessons"
        alt = "seen another way: sum"
        with store.session():
            for phase in ("day", "complete"):
                lesson.write_bytes(b"rewrite sum := + 17 - sum x 17\n")
                before = self.resume("save", phase)
                self.assertIn(alt, before["episodes"])
                for worker in ("host", "image"):
                    self.assertEqual(self.resume(worker)["episodes"], before["episodes"])
                lesson.write_bytes(b"rewrite sum := sum rev x\n")
                for worker in ("host", "image"):
                    changed = self.resume(worker)
                    self.assertEqual(set(changed["episodes"]), {"sum"})
                    self.assertNotIn("sum", changed["applied"])
                    self.assertEqual(changed["taught_rewrites"], 0)
                    self.assertEqual(changed["consts"]["lists"], [])
                    self.assertEqual(changed["tried"], before["tried"])
                    changed = self.resume(worker, "practice")
                    if phase == "complete":
                        self.assertEqual(changed["episodes"][alt], ["op","sum",[["op","rev",[V]]]])
                    else:
                        self.assertNotIn(alt, changed["episodes"])

    def test_corrected_task_withdraws_its_rewrite_and_shape_prior(self):
        store, _, _ = self.managed_workers()
        lesson = self.root / "lessons"
        original = b"task lists tally := sum x\nrewrite taught: tally := sum rev x\n"
        corrected = original.replace(b"tally := sum x", b"tally := len x")
        self.store([self.sample()[1], ["taught: tally", ["op","sum",[V]], "lists", 2, 1, 4, 1]])
        with store.session():
            lesson.write_bytes(original)
            self.resume("save")
            lesson.write_bytes(corrected)
            for worker in ("host", "image"):
                rejected = subprocess.run([self.resume_driver(), worker], cwd=self.root, text=True,
                                          capture_output=True, timeout=60)
                self.assertNotEqual(rejected.returncode, 0)
                self.assertIn("unfinished checkpoint curriculum changed", rejected.stdout+rejected.stderr)
            lesson.write_bytes(original)
            before = self.resume("save", "complete")
            self.assertTrue(before["sigcounts"])
            self.assertIn("seen another way: taught: tally", before["episodes"])
            lesson.write_bytes(corrected)
            for worker in ("host", "image"):
                after = self.resume(worker)
                self.assertEqual(set(after["episodes"]), {"sum"})
                self.assertEqual(after["memory_rejected"], 2)
                self.assertEqual(after["sigcounts"], {})
                self.assertEqual(after["applied"], {})
                self.assertEqual((after["tried"]["lists"], after["won"]["lists"]), (5, 4))

    def test_failed_teacher_retry_belongs_to_the_definition_on_both_workers(self):
        from test_profile_checkpoint import native_value
        store, _, _ = self.managed_workers()
        profile = self.root / ".pi-profile"
        lesson = profile / "chat_lessons.txt"
        genome = profile / "pi.genome"
        service = self.managed_service()
        name = "taught: parcel count"
        # Enough genuine successes for the difficult last task to earn
        # one retry. The next domain in the rotation is lists.
        warm = "".join(f"task numbers parcel {i} := n\n" for i in range(25))
        original = warm + "task numbers parcel count := + * n * n n * 34 n\n"
        changed = warm + "task numbers parcel count := n\n"

        def practice(text, attempts):
            lesson.write_bytes(text.encode())
            genome.write_bytes(f"days 1\nattempts {attempts}\ncap 40\nshards 1\ndreams 0\nnightwords 0\n".encode())
            subprocess.check_output([MIND], cwd=self.root, timeout=90)
            subprocess.check_output([service], cwd=self.root, timeout=90)
            host = native_value((profile / "pi_mind.state").read_text())["state"]
            image = native_value((profile / "pi_softwell.words").read_text())
            return host, {row[0] for row in image["practice"]}

        with store.session():
            before, image = practice(original, 64)
            self.assertNotIn(name, image)
            self.assertIn(name, before["nstate"]["failures"])
            retries = [row[1] for row in before["nearmiss"]]
            self.assertIn(name, retries)
            self.assertGreater(len(retries), 1)
            anchor = store.commit()
            # Legacy checkpoints have only a whole-curriculum digest.
            # An exact match retains all retries. A changed curriculum
            # cannot establish the identity of an old teacher failure.
            (self.root / "saved").write_bytes((profile / "pi_mind.state").read_bytes())
            for text in (original, changed, warm):
                (self.root / "lessons").write_bytes(text.encode())
                old = self.resume("host", "legacy")
                self.assertEqual(old["nearmiss"], [n for n in retries if n != name or text == original])
                self.assertEqual(name in old["task_tried"], text == original)
                self.assertEqual(name in old["nm_done"], text == original)
                self.assertEqual(old["tried"], before["tried"])
                self.assertEqual(old["won"], before["won"])

            # An unrelated curriculum change preserves all pending retries.
            unchanged, image = practice(original + "task numbers other := n\n", len(retries))
            self.assertEqual(unchanged["task_tried"][name], 2)
            self.assertEqual(unchanged["surprise_retries"], len(retries))
            self.assertNotIn("sum", image)

            # Changing only the failed definition frees exactly one slot
            # for a real list exercise on both workers.
            store.restore(anchor)
            after, image = practice(changed, len(retries))
            self.assertEqual(after["surprise_retries"], len(retries) - 1)
            self.assertEqual(sum(after["tried"].values()), sum(before["tried"].values()) + len(retries))
            for field in (after["task_tried"], after["task_won"], after["nm_done"],
                          after["nstate"]["failures"], after["nstate"]["used"]):
                self.assertNotIn(name, field)
            for solved in (after["episodes"], image):
                self.assertNotIn(name, solved)
                self.assertIn("sum", solved)

    def test_managed_wake_refreshes_both_checkpoints_and_respects_rollback(self):
        from test_profile_checkpoint import native_value
        profile=self.root/".pi-profile"
        profile.mkdir()
        (profile/"active").write_text("1\n")
        genome=profile/"pi.genome"
        genome.write_text("days 1\nattempts 0\ncap 40\nshards 1\ndreams 0\nnightwords 0\n")
        vocab=profile/"pi_vocab.txt"
        vocab.write_text("I I * p0 p0\n")
        (profile/"pi_episodes.txt").write_text(json.dumps(self.sample()[1])+"\n")
        trace=self.root/"out/wake.trace"
        name="chat:pack @a crates with @b extras"
        store=ProfileStore(self.root)
        service=self.managed_service()

        def host(rejected=0):
            subprocess.run([MIND,vocab,"full","nodream",genome,"-",trace],
                           cwd=self.root,text=True,capture_output=True,check=True,timeout=90)
            state=native_value((profile/"pi_mind.state").read_text())["state"]
            self.assertEqual((state["tried"]["lists"],state["won"]["lists"]),(5,4))
            self.assertEqual(state["memory_rejected"],rejected)
            self.assertEqual(len(state["lib"]),1)
            # The first trace entry precedes both practice and nightly ingestion.
            return {r[0]:r[1] for r in json.loads(trace.read_text().splitlines()[0])["epi0"]}

        def image():
            diary=subprocess.check_output([service],cwd=self.root,text=True,timeout=90)
            records=(self.root/"out/mindsvc-final-episodes.txt").read_text().splitlines()
            return diary,{r[0]:r[1] for r in map(json.loads,records)}

        with store.session():
            self.assertNotIn(name,host())
            self.assertNotIn(name,image()[1])
        points=[(2,3),(3,4),(4,2),(5,3),(6,4),(7,2)]
        turns=[f"Example: pack {a} crates with {b} extras => {(a+b)*b}" for a,b in points]
        turns.append("pack 11 crates with 7 extras")
        subprocess.run([CHAT],cwd=self.root,input="\n".join(turns)+"\n",text=True,
                       capture_output=True,check=True,timeout=45)
        with store.session():
            before=host()
            self.assertIn(name,before)
            diary,vm=image()
            self.assertIn("1 verified chat memory before practice",diary)
            self.assertEqual(vm[name],before[name])
            self.assertNotIn("sum",vm)
            anchor=store.commit(anchor=True)
            # Explicit image experiments have no host demonstrations,
            # even when launched alongside this fully verified profile.
            source = profile / "pi_softwell.swssd"
            original = source.read_bytes()
            branch = self.root / "out/standalone.swssd"
            subprocess.check_output([service, "run", source, branch], cwd=self.root, timeout=120)
            rows = (self.root / "out/mindsvc-final-episodes.txt").read_text().splitlines()
            self.assertNotIn(name, {json.loads(row)[0] for row in rows})
            self.assertEqual(source.read_bytes(), original)
            self.append_record(profile/"demonstrations.txt","answer|pack 2 crates with 3 extras||999")
            diary,vm=image()
            self.assertIn("withdrew 1 checkpoint memories",diary)
            self.assertNotIn(name,vm)
            self.assertNotIn(name,host(rejected=1))
            self.assertNotIn(name,host())
            store.restore(anchor)
            self.assertEqual(host(),before)
            diary,vm=image()
            self.assertEqual(vm[name],before[name])
            self.assertEqual(diary.count("1 verified chat memory before practice"),1)

    def managed_workers(self):
        from test_profile_checkpoint import native_value
        profile = self.root / ".pi-profile"
        profile.mkdir()
        (profile / "active").write_bytes(b"1\n")
        genome = profile / "pi.genome"
        genome.write_bytes(b"days 1\nattempts 0\ncap 40\nshards 1\ndreams 0\nnightwords 0\n")
        store = ProfileStore(self.root)
        service = self.managed_service()
        trace = self.root / "out/wake.trace"
        image_rows = self.root / "out/mindsvc-final-episodes.txt"

        def teach(*turns):
            return subprocess.check_output([CHAT], cwd=self.root, input="\n".join(turns)+"\n",
                                           text=True, timeout=90).splitlines()

        def workers(expected, rejected=0):
            with store.session():
                trace.unlink(missing_ok=True)
                subprocess.check_output([MIND, profile / "pi_vocab.txt", "full", "nodream", genome, "-", trace],
                                        cwd=self.root, timeout=120)
                # The first trace precedes practice. Both final snapshots
                # also pass through the independent nightly journal import.
                start = json.loads(trace.read_text().splitlines()[0])["epi0"]
                host = native_value((profile / "pi_mind.state").read_text())["state"]
                image_rows.unlink(missing_ok=True)
                diary = subprocess.check_output([service], cwd=self.root, text=True, timeout=120)
                machine = list(map(json.loads, image_rows.read_text().splitlines()))
                self.assertEqual({row[0] for row in start}, expected)
                self.assertEqual(set(host["episodes"]), expected)
                self.assertEqual({row[0] for row in machine}, expected)
                self.assertEqual(host["memory_rejected"], rejected)
                if rejected:
                    self.assertIn(f"withdrew {rejected} checkpoint memories", diary)

        return store, teach, workers

    def test_pair_replay_withdraws_a_damaged_reading_and_its_child_on_both_workers(self):
        store, teach, workers = self.managed_workers()
        table = self.root / "examples/native/measurements/weigh.pair"
        table.parent.mkdir(parents=True)
        pattern = seq.WEIGH.format(a="@a", b="@b")
        source = (pattern + "\n" + "".join(
            f"{a} {b} {seq.weight(a,b)}\n" for a,b in seq.SOURCES)).encode()
        table.write_bytes(source)
        replies = teach(*(f"Read instrument pair/weigh | {a} {b}" for a,b in seq.SOURCES),
                        seq.WEIGH.format(a=5, b=4),
                        *seq.examples(seq.RATE, seq.SOURCES, seq.rate), seq.RATE.format(a=8, b=7),
                        *seq.examples(seq.INVOICE, seq.FEW, seq.invoice), seq.INVOICE.format(a=5, b=4))
        self.assertIn(str(seq.invoice(5,4)), replies)
        weigh, rate, invoice = ("chat:" + p.format(a="@a", b="@b")
                                for p in (seq.WEIGH, seq.RATE, seq.INVOICE))
        all_rules = {weigh, rate, invoice}
        workers(all_rules)
        journal = self.root / ".pi-profile/demonstrations.txt"
        original = journal.read_bytes()
        reading, = (row for row in original.splitlines()
                    if row.startswith(b"instrument|weigh 3 beams with 5 struts|"))
        damaged = reading.replace(b"|69|end", b"|99|end")
        self.assertNotEqual(damaged, reading)
        with store.session():
            anchor = store.commit(anchor=True)
            # A bogus duplicate with a current digest cannot contradict
            # the real reading. Only the observed value differs.
            journal.write_bytes(original + b"\n" + damaged + b"\n")
        workers(all_rules)
        # Without the genuine observation the source and its dependent
        # must both be withdrawn, leaving the independent rate intact.
        journal.write_bytes(original.replace(reading, damaged))
        workers({rate}, rejected=2)
        self.assertEqual(table.read_bytes(), source)
        self.assertEqual(journal.read_bytes(), original.replace(reading, damaged))
        with store.session():
            store.restore(anchor)
        self.assertEqual(journal.read_bytes(), original)
        workers(all_rules)

    def test_later_rival_withdraws_the_program_and_its_child_from_both_workers(self):
        _, teach, workers = self.managed_workers()
        charge = "charge {a} beams with {b} struts"
        square = "square {a} beams with {b} struts"
        score = "score {a} beams with {b} struts"
        join = "join {a} bins with {b} pins"
        diagonal = [(i, i) for i in range(1, 6)]
        teach(*seq.examples(seq.WEIGH, seq.SOURCES, seq.weight), seq.WEIGH.format(a=5, b=4),
              *seq.examples(charge, diagonal, lambda a,b: seq.weight(a,b)-7), charge.format(a=1, b=0),
              *seq.examples(square, diagonal, lambda a,b: (seq.weight(a,b)-7)**2-4), square.format(a=1, b=0),
              *seq.examples(join, [(1,0),(1,1),(0,1),(3,2),(4,5)], lambda a,b: a+b), join.format(a=2, b=2),
              "Use charge to estimate parcels", "Use square to estimate tickets", "Use join to estimate packs")
        weigh, target, child, rival, standalone = ("chat:" + p.format(a="@a", b="@b")
                                                  for p in (seq.WEIGH, charge, square, score, join))
        workers({weigh, target, child, standalone})

        def status(verified, count):
            quantities = teach("Learned quantities")
            self.assertIn("packs = join @a bins with @b pins (verified)", quantities)
            label = "verified" if verified else "needs verification"
            self.assertIn(f"parcels = charge @a beams with @b struts ({label})", quantities)
            self.assertIn(f"tickets = square @a beams with @b struts ({label})", quantities)
            summary, history, *operations = teach("Cognition status", "What have you learned recently?",
                                                  "Learned operations")
            self.assertIn(f"Verified demonstration programs: {count}.", summary)
            self.assertIn(f"Named operations: {count-1}.", summary)
            self.assertIn(f"{count} rules from examples", history)
            for pattern in (charge, square):
                prefix = pattern.format(a="@a", b="@b") + " = "
                self.assertEqual(any(line.startswith(prefix) for line in operations), verified)

        status(True, 4)

        # Weight and score both fit charge on the diagonal. Agreement on
        # one input permits a local answer, never a unique reusable skill.
        replies = teach(*seq.examples(score, seq.SOURCES, lambda a,b: seq.weight(a,b)+a-b),
                        score.format(a=5, b=4), charge.format(a=1, b=1),
                        "How many parcels from 1 beams and 1 struts?")
        self.assertEqual(replies[-3], "6")
        self.assertIn("Estimated 6 parcels", replies[-2])
        status(False, 3)
        workers({weigh, rival, standalone}, rejected=2)

        # Only the intermediate rule gets a distinguishing observation.
        teach("Example: charge 0 beams with 1 struts => 1")
        status(True, 5)
        workers({weigh, rival, target, child, standalone})

    def competing_recipe(self, initial, score, goal, count, rival_count, observation, chosen, sources):
        _, teach, workers = self.managed_workers()
        price = "chat:price @a bins with @b pins"
        route = "route 6 2 for " + goal
        names = {"chat:" + p.format(a="@a", b="@b") for p in sources}
        replies = teach("Body episode 1 0 1", *initial, goal, "Body plan " + route)
        self.assertEqual(replies[-3], str(count))
        self.assertIn(f"job 1 of {count}", replies[-2])
        workers(names | {price})

        rival = "score {a} beams with {b} struts"
        teach(*seq.examples(rival, seq.SOURCES, score), rival.format(a=5, b=4))
        names.add("chat:" + rival.format(a="@a", b="@b"))
        body = self.root / ".pi-profile/body.state"
        before = body.read_bytes()
        # All readers see the rival, including those reusing the earlier
        # price without an explicit request to search for a better rule.
        preview = "\n".join(teach("Compare models: " + goal))
        for value in (count, rival_count):
            self.assertIn(f"Prediction {value},", preview)
        imagined, trace, plan, action, direct, _ = teach(
            "Imagine: " + goal, "Trace prediction: " + goal,
            "Body plan " + route, "Body act " + route, goal)
        self.assertNotIn("Simulated prediction:", imagined)
        self.assertIn("cannot verify", trace)
        for answer in (plan, action):
            self.assertIn("No changes made.", answer)
        self.assertIn("candidate programs disagree", direct)
        self.assertEqual(body.read_bytes(), before)
        workers(names, rejected=1)

        # A different input settles the dispute. Either recipe can win.
        self.assertEqual(teach("Example: " + observation)[0], str(chosen))
        workers(names | {price})
        self.assertIn(f"1 of {chosen} deliveries", teach("Body act " + route)[0])

    def test_later_source_can_change_one_operand_of_a_saved_sum(self):
        # Rate + weight and rate + score agree on the diagonal.
        turns = [*seq.sources(), *seq.examples("price {a} bins with {b} pins",
                 [(i, i) for i in range(1, 6)], lambda a,b: seq.weight(a,b) + seq.rate(a,b) - 18)]
        self.competing_recipe(turns, lambda a,b: seq.weight(a,b) + a - b,
                              "price 1 bins with 0 pins", 4, 5, "price 0 bins with 1 pins => 4", 4,
                              [seq.WEIGH, seq.RATE])

    def test_later_source_can_change_a_saved_threshold(self):
        # Both weight < 55 and score < 83 fit every price. At (1,14)
        # they choose opposite branches, requiring five or eight jobs.
        points = [(2,7),(1,12),(3,1),(4,0),(1,15),(2,12),(1,1),(5,1)]
        turns = [*seq.examples(seq.WEIGH, seq.SOURCES, seq.weight), seq.WEIGH.format(a=5, b=4),
                 *seq.examples("price {a} bins with {b} pins", points,
                               lambda a,b: 3*a+2 if seq.weight(a,b) < 55 else 2*a+6)]
        self.competing_recipe(turns, lambda a,b: seq.weight(a,b) + 7*a + 2*b,
                              "price 1 bins with 14 pins", 5, 8, "price 3 bins with 3 pins => 11", 8,
                              [seq.WEIGH])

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
        journal.write_bytes(journal.read_bytes().replace(b"answer|mix 1 bags with 2 bins||6|end",b""))
        # Six fitting rows and the experiment summary remain. Neither can
        # replace the single missing observation that picked this program.
        for mode,path in [("host",self.records),("softwell",image)]:
            self.assertEqual(self.run_check(mode,path)["memory_restored"],0)

    def test_inferred_arithmetic_can_dispute_an_existing_episode(self):
        profile = self.root / ".pi-profile"
        profile.mkdir()
        (profile / "active").write_bytes(b"1\n")

        def chat(*lines):
            return subprocess.check_output([CHAT], cwd=self.root, text=True,
                                           input="\n".join(lines)+"\n", timeout=45)

        prompt = "pack 8 crates with 2 extras"
        chat(*(f"Example: pack {i} crates with {i} extras => 1" for i in range(1,7)),prompt)
        name = "pack @a crates with @b extras"
        state = json.loads((profile/"cognition.txt").read_bytes().strip().splitlines()[-1][:-4])
        self.store([["chat:"+name,state["library"][name]["mind"],"lists",1,1,0,0]])
        image = self.root / "memory.swssd"
        self.assertGreater(self.run_check("seed",self.records,image)["saved"],0)

        def restored(n):
            for mode,path in [("host",self.records),("softwell",image)]:
                self.assertEqual(self.run_check(mode,path)["memory_restored"],n)

        restored(1)
        # The second lesson exports division. Either orientation fits the
        # first lesson. An episode cannot assume all future points agree.
        chat("Example: split 8 nuts with 2 bolts => 4","Example: split 6 nuts with 3 bolts => 2")
        restored(0)
        self.assertIn("disagree",chat(prompt))
        self.assertIn("Simulated prediction: 1.",chat("Imagine: pack 7 crates with 7 extras"))
        chat("Example: split 9 nuts with 3 bolts => 7")
        restored(1)
        self.assertIn("Simulated prediction: 1.",chat("Imagine: "+prompt))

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
        self.append_record(profile/"demonstrations.txt","answer|charge 1 crates with 4 extras||777")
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
        self.append_record(profile/"demonstrations.txt","answer|rotate 1 trays with 1 steps||0")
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
        self.append_record(profile/"demonstrations.txt","answer|rate 1 grams with 1 struts||99")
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
        self.append_record(path,json.dumps(state))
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

    def test_memory_checks_can_read_but_never_replace_managed_inputs(self):
        profile = self.root / ".pi-profile"
        profile.mkdir()
        (profile / "active").write_bytes(b"1\n")
        vocab = profile / "pi_vocab.txt"
        original = b"I I * p0 p0\n"
        vocab.write_bytes(original)
        self.store(self.sample())
        self.assertEqual(self.run_check("host", self.records, vocab)["memory_restored"], 3)
        self.assertEqual(vocab.read_bytes(), original)
        for target in (vocab, self.root / "out/demonstrations.txt"):
            with self.subTest(target=target):
                target.write_bytes(original)
                self.assertFalse(self.run_check("write", target)["saved"])
                self.assertEqual(self.run_check("seed", self.records, target)["saved"], -1)
                self.assertEqual(target.read_bytes(), original)

    def test_service_experiments_cannot_replace_evidence_or_managed_images(self):
        service = self.managed_service()
        profile = self.root / ".pi-profile"
        profile.mkdir()
        (profile / "active").write_bytes(b"1\n")
        genome = profile / "pi.genome"
        genome.write_bytes(b"days 1\nattempts 0\ncap 40\nshards 1\ndreams 0\nnightwords 0\n")
        image = profile / "pi_softwell.swssd"
        out = self.root / "out"
        store = ProfileStore(self.root)
        with store.session():
            subprocess.check_output([service], cwd=self.root, timeout=120)
            original = image.read_bytes()
            # hostday checkpoints its vocabulary indirectly in live_night.
            # Give it valid words so a decoder error cannot mask a write.
            for target, args in (
                    (profile / "demonstrations.txt", ["seed", genome]),
                    (out / "cognition.txt", ["run", image]),
                    (image, ["run", image]),
                    (out / "research.kb", ["m5", "off"]),
                    (store.control / "words", ["hostday"])):
                with self.subTest(target=target):
                    if target != image:
                        target.write_bytes(b"I I * p0 p0\n")
                    before = target.read_bytes()
                    command = [service, *args, target]
                    if args[0] == "hostday":
                        command.append(genome)
                    result = subprocess.run(command, cwd=self.root, capture_output=True, text=True, timeout=30)
                    self.assertNotEqual(result.returncode, 0)
                    self.assertIn("invalid experiment", result.stdout + result.stderr)
                    self.assertEqual(target.read_bytes(), before)
            # Read-only inspection and a separate branch remain available.
            branch = out / "branch.swssd"
            subprocess.check_output([service, "load", image], cwd=self.root, timeout=120)
            subprocess.check_output([service, "run", image, branch], cwd=self.root, timeout=120)
            self.assertGreater(branch.stat().st_size, 0)
            self.assertEqual(image.read_bytes(), original)

    def test_standalone_vocabulary_keeps_profile_episodes_and_lessons_separate(self):
        profile = self.root / ".pi-profile"
        profile.mkdir()
        (profile / "active").write_bytes(b"1\n")
        (profile / "pi_vocab.txt").write_bytes(b"I I * p0 p0\n")
        episode = ["x^2", ["w", 0, [V]], "numbers", 7, 3, 4, 2]
        (profile / "pi_episodes.txt").write_text(json.dumps(episode) + "\n")
        lesson = profile / "chat_lessons.txt"
        lesson.write_bytes(b"heed1 brim sum 2,3 7\nheed1 brim product 2,3 12\n")
        before = {p.name: p.read_bytes() for p in profile.iterdir()}
        vocab = self.root / "out/pi_vocab.txt"
        vocab.write_bytes(b"")
        genome = self.root / "out/trial.genome"
        genome.write_bytes(b"days 1\nattempts 0\ncap 40\nshards 1\ndreams 0\nnightwords 0\n")
        args = [MIND, vocab, "half", "nodream", genome]
        result = subprocess.check_output(args, cwd=self.root, text=True, timeout=90)
        self.assertNotIn("Pi wakes remembering", result)
        self.assertNotIn("lesson: word", result)
        self.assertEqual(vocab.read_text().strip(), "")
        self.assertEqual({p.name: p.read_bytes() for p in profile.iterdir()}, before)
        # An explicitly supplied teacher is independent of the vocabulary.
        subprocess.check_output([*args, lesson], cwd=self.root, timeout=90)
        self.assertEqual(vocab.read_text().splitlines(), ["L L map + e 1 p0"])
        self.assertEqual({p.name: p.read_bytes() for p in profile.iterdir()}, before)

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
