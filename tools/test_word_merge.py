"""Check independent word addresses, dormant imports and Softwell call arity."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]
COMPILER = Path(sys.argv.pop(1)).resolve() if __name__ == "__main__" and len(sys.argv) > 1 else None
DOMAINS = "numbers lists text grids time sets probability graphs".split()
P = ["p", 0]
PLUS = [["op", "+", [P, ["q", 1]]], "I", "I"]
SUM = [["op", "sum", [P]], "L", "I"]
PAIR = [["op", "-", [P, ["p", 1]]], "I,I", "I"]


def masks(bits):
    return {d: list(bits) for d in DOMAINS}


def call(i, *args):
    return ["w", i, list(args)]


DRIVER = r'''
import "../../src/pi/wordlib.pi"

# Exercise registry serialization in a fresh, disposable guest. The second
# word calls a two-parameter word stored in a different domain file.
skill registry_roundtrip(lib) -> Any {
  do sys_boot()
  let homes = ["numbers","lists"]
  let tests = [[["w",0,[["v","n"],["q",2]]],[[5,3],[8,6]]],
    [["w",1,[["v","x"]]],[[[7,9],14],[[1,3,6],7]]]]
  let pre = prelude()
  for i in range(0,2) {
    let cur = wordlib_load()
    if cur == 0-1 { return null }
    let prior = wordlib_lib(cur)[0]
    let ok = verify(tests[i][0],tests[i][1],append(prior,lib[i]),pre)
    # Fixed gate fixture. Verification is performed on the actual calls.
    let manifest = word_manifest([homes[i]],lib[i],[ok,true,1,1,1,2,1],null,1,prior,cur[0])
    if manifest == 0-1 { return null }
    if typeof(word_publish(word_text(lib[i]),manifest)) != "list" { return null }
    if word_link(manifest[0],homes[i]) != 0 { return null }
  }
  let cur = wordlib_load()
  if cur == 0-1 or wordlib_lib(cur)[0] != lib { return null }
  if wordlib_save_all(cur) != 0 { return null }
  return wordlib_lib(wordlib_load())[0]
}

skill main() -> Any {
  let x = json_parse(read_file(arg(1)))
  if arg(2) == "registry" { return json_text(registry_roundtrip(x)) }
  if arg(2) == "fold" {
    let tree = ["w",0,[["v","x"]]]
    let xs = [1,2,3]
    return json_text([sev(tree,null,xs,null,x),verify(tree,[[xs,6]],x,prelude())])
  }
  if arg(2) == "project" { return json_text(word_remap(x[0],x[1])) }
  return json_text(word_merge(x[0],x[1],x[2],x[3]))
}
'''


@unittest.skipUnless(COMPILER, "supply Pi compiler")
class WordMerge(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        (ROOT / "out").mkdir(exist_ok=True)
        temp = tempfile.TemporaryDirectory(dir=ROOT / "out")
        cls.addClassCleanup(temp.cleanup)
        cls.root = Path(temp.name)
        cls.binary = cls.root / ("merge" + COMPILER.suffix)
        src = cls.root / "merge.pi"
        src.write_bytes(DRIVER.encode())
        subprocess.check_output([COMPILER, src, cls.binary], cwd=ROOT, timeout=100)

    def run_case(self, data, mode="merge"):
        fixture = self.root / "words.json"
        fixture.write_bytes(json.dumps(data, separators=(",", ":")).encode())
        return json.loads(subprocess.check_output([self.binary, fixture, mode], cwd=self.root, timeout=20))

    def test_transitive_aliases_preserve_addresses_and_activation(self):
        local = [PLUS, SUM, PLUS, [call(2, call(1, P)), "L", "I"]]
        peer = [SUM, PLUS, [call(1, call(0, P)), "L", "I"],
                [call(1, call(2, P)), "L", "I"], [call(1, call(2, P)), "L", "I"]]
        awake = masks([0, 1, 0, 1])
        awake["time"] = [1, 0, 0, 0]
        other = masks([1] * len(peer))
        result = self.run_case([local, awake, peer, other])
        self.assertEqual(result["indices"], [1, 0, 3, 4, 4])
        self.assertEqual(result["lib"], local + [[call(0, call(3, P)), "L", "I"]])
        self.assertEqual(result["active"], {d: flags + [0] for d, flags in awake.items()})
        self.assertEqual(result, self.run_case([result["lib"], result["active"], peer, other]))

    def test_projection_rejects_a_missing_nested_dependency(self):
        w = [call(2, call(0, P), call(1, P)), "L", "I"]
        self.assertIsNone(self.run_case([w, [0, None, 1]], "project"))
        self.assertIsNone(self.run_case([w, [0, 1]], "project"))
        self.assertEqual(self.run_case([w, [4, 7, 8]], "project"),
                         [call(8, call(4, P), call(7, P)), "L", "I"])

    def test_invalid_peer_never_partially_appends(self):
        invalid = [
            [call(1, P), "I", "I"], [call(0, P, P), "I", "I"],
            [call(0, P), "L", "I"], [P, "I,L,I", "I"], [P, "I", "L"],
            [["v", "e"], "I", "I"], [["op", "hole", []], "", ""],
            [["op", "cm", [P, ["q", [[1]]]]], "I", "I"],
            [["op", "map", [["v", "e"], P]], "I", "L"],
        ]
        for bad in invalid:
            with self.subTest(word=bad):
                self.assertIsNone(self.run_case([[SUM], masks([1]), [PLUS, bad], masks([0, 1])]))
        for bad in [{}, masks([2]), masks([]), masks([1, 0])]:
            self.assertIsNone(self.run_case([[PLUS], masks([1]), [SUM], bad]))
        # A bounded number of tiny nodes can still encode an exponential expansion.
        diamond = [PLUS] + [[["op", "+", [call(i, P), call(i, P)]], "I", "I"]
                            for i in range(14)]
        self.assertIsNone(self.run_case([[], masks([]), diamond, masks([1] * len(diamond))]))

        # Substitution also duplicates the argument of a repeated parameter.
        nested = P
        for _ in range(15):
            nested = call(0, nested)
        duplicate = [["op", "+", [P, P]], "I", "I"]
        self.assertIsNone(self.run_case([[], masks([]), [duplicate, [nested, "I", "I"]], masks([1, 1])]))

    def test_valid_callbacks_and_colour_tables(self):
        words = [
            [["op", "map", [P, ["v", "x"]]], "F", "L"],
            [call(0, ["op", "+", [["v", "e"], ["q", 1]]]), "I", "L"],
            [["op", "fold", [["op", "+", [P, ["v", "e"]]], ["q", 0], P]], "L", "I"],
            [["op", "lrule", [P, ["q", [[2, 5], [6, 1]]]]], "G", "G"],
        ]
        output = self.run_case([[], masks([]), words, masks([1] * len(words))])
        self.assertEqual(output["lib"], words)
        self.assertEqual(output["active"], masks([0] * len(words)))
        # p0 names the accumulator inside the callback and the input
        # list outside it. Direct evaluation and expanded proof must agree.
        self.assertEqual(self.run_case([words[2]], "fold"), [6, True])

    def test_registry_uses_global_arity_across_domain_files(self):
        words = [PAIR, [call(0, ["op", "sum", [P]], ["op", "len", [P]]), "L", "I"]]
        self.assertEqual(self.run_case(words, "registry"), words)


if __name__ == "__main__":
    unittest.main(verbosity=2)
