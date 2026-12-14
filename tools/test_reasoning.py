"""Drive the shared Pi authority with explicit, isolated evidence snapshots."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
COMPILER = Path(sys.argv.pop(1)).resolve() if __name__ == "__main__" and len(sys.argv) > 1 else None

DRIVER = r'''
import "../../src/pi/chatentry.pi"

skill through_callback(read,lib,question) -> Any {
  return read(lib,question)
}

skill main() -> Any {
  let name = "combine @a crates with @b extras"
  let question = [name,[7,4]]
  let tree = ["+",["v",0],["v",1]]
  let body = cog_mind(tree)
  let fresh = discovery_load()
  let data = read_file("observations.txt")
  let rows = discovery_rows(data,name)
  let search = [[tree],1,"forward enumeration"]
  let entry = {"method":search[2],"examples":rows,"mind":body,"tree":tree}
  let state = put(fresh,"library",put({},name,entry))
  if arg(1) == "journal" {
    return chat_data(arg(2) ++ arg(3))
  }
  if arg(1) == "admit" {
    let snapshot = observation_snapshot()
    # Simulate a separate profile writer after evaluating the old rows.
    if arg(2) == "journal" { do write_file("out/demonstrations.txt",data ++ "answer|combine 2 crates with 3 extras||11|end\n") }
    if arg(2) == "cognition" { do write_file("out/cognition.txt",json_text(put(fresh,"generation",9)) ++ "|end\n") }
    if arg(2) == "stale-measurement" {
      do write_file("out/cognition.txt",json_text(put(fresh,"generation",9)) ++ "|end\n")
      let tool = {"input":name,"stamp":"test"}
      return json_text([pair_remember(snapshot,tool,"2 3",5),pair_remember(observation_snapshot(),tool,"2 3",5)])
    }
    let expected = if arg(2) == "mismatch" { 12 } else { 11 }
    if arg(2) == "busy" {
      let handle = rt_deploy_lock(chat_data("pi_observations.lock"))
      if handle == null { do fail("unable to set up contention") }
      let lesson = chat_demonstration({},"example: combine 2 crates with 3 extras => 5")
      let saved = cog_admit(fresh,{},snapshot,name,rows,search,[question,expected])
      do rt_deploy_unlock(handle)
      return json_text([saved[0] != null,discovery_journal() != null,contains(lesson[0],"Could not save")])
    }
    let saved = cog_admit(fresh,{},snapshot,name,rows,search,[question,expected])
    return json_text([saved[0] != null,discovery_journal() != null])
  }
  if arg(1) == "evaluate" {
    let xs = question[1]
    let program = swc_compile(tree,2)
    let wrong = swc_compile(["-",["v",0],["v",1]],2)
    return json_text([evidence_execution(tree,body,program,xs,64),
        evidence_execution(tree,Q(12),program,xs,64),
        evidence_execution(tree,body,wrong,xs,64),
        evidence_execution(tree,body,program,xs,0),
        evidence_execution(tree,body,null,xs,64)])
  }
  let pre = prelude()
  if arg(1) == "forged" {
    let state = put(state,"library",put({},name,put(entry,"mind",Q(11))))
  }
  if arg(1) == "withdrawn" {
    let data = data ++ "answer|combine 2 crates with 3 extras||11|end\n"
  }
  let live = cog_library(state,data)
  let reusable = evidence_reusable(state,data,pre)
  let read = fn(book,frame) => world_value(book,frame)
  return json_text([world_value(live,question),through_callback(read,live,question),
    world_value(reusable,question),world_decision(live,[name,[1000001,4]]),
    evidence_decide(live,question,put({},name,900)),evidence_decide(live,question,{"absent":12}),
    world_ready(live,["use",["absent"],1,0],question[1])])
}
'''


@unittest.skipUnless(COMPILER, "supply a native compiler")
class Reasoning(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        folder = tempfile.TemporaryDirectory(dir=ROOT / "out")
        cls.addClassCleanup(folder.cleanup)
        source = Path(folder.name) / "authority.pi"
        source.write_text(DRIVER)
        cls.binary = source.with_suffix(COMPILER.suffix)
        subprocess.check_output([COMPILER, source, cls.binary], cwd=ROOT, timeout=120)

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.home = Path(folder.name)
        (self.home / "out").mkdir()
        self.observations = "".join(
            f"answer|combine {a} crates with {b} extras||{a+b}|end\n"
            for a, b in [(2, 3), (1, 4), (5, 8), (7, 2), (3, 2), (8, 6)])
        (self.home / "observations.txt").write_bytes(self.observations.encode())

    def invoke(self, *args):
        output = subprocess.check_output([self.binary, *args], cwd=self.home, timeout=45)
        return json.loads(output)

    def test_callers_use_the_supplied_journal_and_reject_invalid_dependencies(self):
        # Ambient files must not override explicitly supplied evidence.
        (self.home / "out/demonstrations.txt").write_text("answer|combine 2 crates with 3 extras||11|end\n")
        self.assertEqual(self.invoke("valid"), [11, 11, 11, None, None, None, False])
        for case in ("withdrawn", "forged"):
            with self.subTest(case=case):
                self.assertEqual(self.invoke(case), [None] * 6 + [False])
        self.assertFalse((self.home / "out/cognition.txt").exists())

    def test_disagreement_or_guest_fault_withholds_the_result(self):
        good, wrong_body, wrong_guest, fault, native = self.invoke("evaluate")
        self.assertEqual(good[0], 11)
        self.assertGreater(good[1], 0)
        self.assertEqual([wrong_body, wrong_guest, fault], [None] * 3)
        self.assertEqual(native, [11, None])

    def test_computed_name_cannot_open_a_private_journal(self):
        for name in ("demonstrations.txt", "cognition.txt", "COGNITION.txt", "cognition.txt.  "):
            with self.subTest(name=name):
                r = subprocess.run([self.binary, "journal", name[:3], name[3:]], cwd=self.home,
                                   capture_output=True, timeout=45)
                self.assertNotEqual(r.returncode, 0)
                self.assertIn(b"observation journal", r.stderr + r.stdout)
        self.assertFalse(list((self.home / "out").iterdir()))

    def test_busy_writer_blocks_both_journals_and_releases_for_retry(self):
        journal = self.home / "out/demonstrations.txt"
        journal.write_bytes(self.observations.encode())
        self.assertEqual(self.invoke("admit", "busy"), [False, False, True])
        self.assertEqual(journal.read_bytes(), self.observations.encode())
        self.assertFalse((self.home / "out/cognition.txt").exists())
        self.assertEqual(self.invoke("admit", "valid"), [True, True])

    def test_unreadable_journal_cannot_be_treated_as_empty(self):
        (self.home / "out/demonstrations.txt").mkdir()
        result = subprocess.run([self.binary, "admit", "valid"], cwd=self.home,
                                capture_output=True, timeout=45)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn(b"Could not read the learning records", result.stderr + result.stdout)
        self.assertFalse((self.home / "out/cognition.txt").exists())

    def test_linked_journals_cannot_write_through_each_other(self):
        journal = self.home / "out/demonstrations.txt"
        journal.write_bytes(self.observations.encode())
        try:
            (self.home / "out/cognition.txt").hardlink_to(journal)
        except OSError as exc:
            self.skipTest(str(exc))
        result = subprocess.run([self.binary, "admit", "valid"], cwd=self.home,
                                capture_output=True, timeout=45)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn(b"Could not read the learning records", result.stderr + result.stdout)
        self.assertEqual(journal.read_bytes(), self.observations.encode())

    def test_measurement_rechecks_cognition_before_it_appends(self):
        self.assertEqual(self.invoke("admit", "stale-measurement"), [False, True])
        self.assertEqual((self.home / "out/demonstrations.txt").read_bytes(),
                         b"\ninstrument|combine 2 crates with 3 extras|test|5|end\n")

    def test_newer_evidence_or_state_blocks_admission(self):
        journal = self.home / "out/demonstrations.txt"
        journal.write_bytes(self.observations.encode())
        self.assertEqual(self.invoke("admit", "journal"), [False, False])
        self.assertIn("||11|end", journal.read_text())
        journal.write_bytes(self.observations.encode())
        self.assertEqual(self.invoke("admit", "cognition"), [False, True])
        saved = (self.home / "out/cognition.txt").read_text().splitlines()
        self.assertEqual(len(saved), 1)
        self.assertEqual(json.loads(saved[0].removesuffix("|end"))["generation"], 9)

    def test_rejected_prediction_cannot_publish_a_discovery(self):
        (self.home / "out/demonstrations.txt").write_bytes(self.observations.encode())
        self.assertEqual(self.invoke("admit", "mismatch"), [False, False])
        self.assertFalse((self.home / "out/cognition.txt").exists())
        self.assertEqual(self.invoke("admit", "valid"), [True, True])


if __name__ == "__main__":
    unittest.main()
