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
  if arg(1) == "admit" {
    let expected = if arg(2) == "valid" { 11 } else { 12 }
    let saved = cog_admit(fresh,{},data,name,rows,search,[question,expected])
    return json_text([saved[0] != null,read_file(chat_data("cognition.txt")) != null])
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

    def test_rejected_prediction_cannot_publish_a_discovery(self):
        self.assertEqual(self.invoke("admit", "mismatch"), [False, False])
        self.assertFalse(list((self.home / "out").iterdir()))
        self.assertEqual(self.invoke("admit", "valid"), [True, True])


if __name__ == "__main__":
    unittest.main()
