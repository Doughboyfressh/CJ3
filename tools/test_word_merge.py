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
import "../../src/pi/induce.pi"
import "../../src/pi/judge.pi"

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
  if arg(2) == "decode" {
    let text = join(x,"\n")
    return json_text([word_decode(text) != null,word_decode_local(text) != null])
  }
  if arg(2) == "miss" {
    let train = [[[1,2],[51,52]],[[1,3],[52,54]]]
    let held = [[[2,4],[53,55]]]
    return json_text(solve_recall(train,held,x,[false],pools(),prelude(),2,1000))
  }
  if arg(2) == "recall" {
    let lib = word_decode_local(x[0])
    let train = [[[1,2],53],[[1,3],54],[[3,4,5],62]]
    let active = [false]
    let result = solve_recall(train,[[[2,4],56],[[9],x[2]]],lib,active,pools(),prelude(),x[1],10000)
    return json_text([recall_flags(lib,active),result[0],result[3]])
  }
  if arg(2) == "registry" { return json_text(registry_roundtrip(x)) }
  if arg(2) == "practice" {
    let rows = [["sum",x[1],"lists",2,1,3,0]]
    let pre = prelude()
    let restored = memory_restore(rows,x[0],all_tasks(false),pre,false)
    let life = {"lib":x[0],"pre":pre,"episodes":{"sum":x[1]},"taskdom":{"sum":"lists"}}
    return json_text([restored["restored"],len(keys(judge_practice(life,default_genome())))])
  }
  if arg(2) == "wake" {
    let name = "chat:pack @a crates with @b extras"
    let lib = word_decode_local("L I head p0\nL,I I last p0")
    let g = default_genome()
    let st = live_state(g,null,all_tasks(false))
    let st = put(put(st,"lib",lib),"active",{"lists":[true,true]})
    let row = [name,x,"lists",1,1,7,2]
    let checked = memory_restore([row],lib,st["tasks"],st["pre"],true)
    # Supply the previously verified state just before the journal is
    # checked again, so a correction between the two reads is deterministic.
    let i = 1
    for field in ["episodes","taskdom","task_tried","task_won","episode_age","episode_retrieved"] {
      let st = put(st,field,put(st[field],name,row[i]))
      let i = i+1
    }
    let next = memory_profile_wake(put(st,"memory_restored",1),false)
    return json_text([checked["restored"],next["episodes"][name],next["episode_age"][name],
      next["active"]["lists"],next["memory_restored"]])
  }
  if arg(2) == "learn" {
    let lib = x[0]
    let tree = x[1]
    let rewrites = []
    for word in candidates([tree],lib) {
      let r = rw(tree,len(lib),word,lib)
      let next = append(lib,word)
      let rewrites = append(rewrites,[word,r,word_library_valid(next,false),
        expand(r,next) == expand(tree,lib),check_candidate(r,x[2],x[2],next,prelude())])
    }
    return json_text(rewrites)
  }
  if arg(2) == "rewrite" {
    let lib = x[0]
    let word = x[1]
    let tree = x[2]
    let rows = x[3]
    let rewritten = rw(tree,len(lib),word,lib)
    let next = append(lib,word)
    let prepared = prepare_eval(rewritten,next,prepare_words(next))
    let outputs = []
    for row in rows { let outputs = append(outputs,prepared(null,row[0],null)) }
    return json_text([rewritten,expand(rewritten,next) == expand(tree,lib),
      check_candidate(rewritten,rows,rows,next,prelude()),outputs])
  }
  if arg(2) == "restore-fold" {
    let lib = word_decode_local(save_lib(x[0]))
    if lib != x[0] { return null }
    let text = save_episodes({"length":x[1]},{"length":"lists"},{"length":2},{"length":1},{"length":7},{})
    let memory = memory_restore(memory_load(text),lib,all_tasks(false),prelude(),false)
    if memory["restored"] != 1 { return null }
    let tree = memory["episodes"]["length"]
    return json_text([tree,memory["episode_age"]["length"],rw(tree,1,lib[1],lib)])
  }
  if arg(2) == "scope" {
    let valid = memory_word_mask(x[0])
    return json_text([valid,memory_shape(x[1],x[0],valid,0,0)])
  }
  if arg(2) == "induce" {
    let bundle = join(x[0],"\n")
    let res = induce_packages(bundle,"",x[1],{"genome":genome_text(default_genome())})
    if res == 0-1 { return null }
    return json_text([len(res["packages"]),res["skipped"],res["obs"],induce_bundle_obs(bundle)])
  }
  if arg(2) == "admit" or arg(2) == "bad-domain" {
    do sys_boot()
    let word = word_decode_line("L L map + e 1 p0",[])
    let m = word_manifest(["lists"],word,[true,true,3,3,22,22,3],null,22,[],[])
    if arg(2) == "bad-domain" { let m = slice(m,0,3) ++ [["missing"]] ++ slice(m,4,9) }
    let pkg = [word_text(word),m,pkg_sha256_hex("")]
    let r = induce_admit([],{"lists":[]},[pkg],x,default_genome(),all_tasks(false),pools(),prelude())
    return json_text([len(r[2]),r[4]])
  }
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

    def run_case(self, data, mode="merge", cwd=None):
        fixture = self.root / "words.json"
        fixture.write_bytes(json.dumps(data, separators=(",", ":")).encode())
        return json.loads(subprocess.check_output([self.binary, fixture, mode], cwd=cwd or self.root, timeout=20))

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

    def test_local_only_growth_preserves_validation(self):
        limit = ["I I + p0 5"] * 128
        self.assertEqual(self.run_case(limit, "decode"), [True, True])
        self.assertEqual(self.run_case(limit + ["I I w127 p0"], "decode"), [False, True])
        self.assertEqual(self.run_case(limit + ["I I w128 p0"], "decode"), [False, False])
        self.assertEqual(self.run_case(limit + ["L I + p0 1"], "decode"), [False, False])
        long = ["I I " + "+ 1234567890123456 " * 29 + "p0"] * 128
        self.assertGreater(len("\n".join(long)), 65536)
        self.assertEqual(self.run_case(long, "decode"), [False, True])
        self.assertIsNone(self.run_case([[], masks([]), [PLUS] * 129, masks([1] * 129)]))

    def test_failed_search_keeps_only_independent_candidates(self):
        # Neither search solves both rows. Only the offset word matches
        # even one row, so using it would archive an unverified dependency.
        primitive = self.run_case([SUM], "miss")
        self.assertEqual((primitive[0], primitive[2], primitive[3]), (None, ["v", "x"], []))
        offset = [["op", "map", [["op", "+", [["v", "e"], ["q", 50]]], P]], "L", "L"]
        dormant = self.run_case([offset], "miss")
        self.assertEqual((dormant[0], dormant[2], dormant[3]), (None, None, []))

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

    def test_restoration_and_practice_credit_require_an_executable_call(self):
        # The second argument disappears on expansion but runs on every call.
        xs, one = ["v", "x"], ["q", 1]
        ignore = [SUM[0], "L,I", "I"]
        bad = [["op", "head", [P]], "I", "I"]
        hole = [["op", "hole", []], "", ""]
        for missing in [bad, hole]:
            lib = [ignore, missing, [call(1, P), "I", "I"], SUM]
            for tree in [call(0, xs, one), call(3, xs)]:
                self.assertEqual(self.run_case([lib, tree], "practice"), [1, 1])
            for arg in [call(2, one), ["op", "head", [one]], ["op", "//", [one, ["q", 0]]],
                        ["op", "cm", [one, ["q", 2]]]]:
                self.assertEqual(self.run_case([lib, call(0, xs, arg)], "practice"), [0, 0])

    def test_correction_between_restore_and_wake_replaces_the_old_call(self):
        name = "pack @a crates with @b extras"
        xs, one = ["v", "x"], ["q", 1]
        current = ["op", "last", [xs]]
        rows = [[[a, a + 2], a + 2] for a in range(1, 7)]
        entry = {"tree": ["v", 1], "mind": current, "examples": rows, "method": "affine response"}
        with tempfile.TemporaryDirectory(dir=self.root) as tmp:
            profile = Path(tmp) / ".pi-profile"
            profile.mkdir()
            (profile / "active").write_bytes(b"1\n")
            state = {"version": 1, "library": {name: entry}}
            (profile / "cognition.txt").write_bytes((json.dumps(state) + "|end\n").encode())
            evidence = "".join(f"answer|pack {a} crates with {b} extras||{b}|end\n" for (a, b), _ in rows)
            (profile / "demonstrations.txt").write_bytes(evidence.encode())
            valid = call(1, xs, one)
            self.assertEqual(self.run_case(valid, "wake", tmp), [1, valid, 7, [1, 1], 1])
            self.assertEqual(self.run_case(call(0, xs), "wake", tmp), [0, current, 0, [0, 1], 0])
            failing = call(1, xs, ["op", "//", [one, ["q", 0]]])
            self.assertEqual(self.run_case(failing, "wake", tmp), [0, current, 0, [1, 0], 0])

    def test_callback_scope_and_expansion_budget(self):
        # These eleven unary calls expand to 67 nodes. Each accumulator
        # belongs to its own fold and does not duplicate the outer list.
        nested = "L L " + "upto w0 " * 11 + "p0"
        self.assertEqual(self.run_case(["L I fold + p0 e 0 p0", nested], "decode"), [True, True])
        self.assertEqual(self.run_case(["L L map rec2 + p0 e 0 1 p0"], "decode"), [False, False])
        forwarded = [["op", "fold", [P, ["q", 0], ["p", 1]]], "F2,L", "I"]
        bad = [call(0, ["op", "+", [["p", 1], ["v", "e"]]], P), "L,I", "I"]
        bare = call(0, P, ["v", "x"])
        self.assertEqual(self.run_case([[forwarded, bad], bare], "scope"), [[1, 0], 0])

    def test_scalar_reuse_in_forwarded_callbacks_preserves_primitive_results(self):
        # Primitive functions stay in the fixed search pool. Forwarded
        # expressions can shorten, preserving their element and accumulator.
        e, xs, one = ["v", "e"], ["v", "x"], ["q", 1]
        rows = [[[2, 0, -1], [3, 1, 0]], [[7, -6], [8, -5]]]
        add = ["op", "+", [e, one]]
        mapper = [["op", "map", [P, xs]], "F", "L"]
        primitive = ["op", "map", [add, xs]]
        for tree, expected in [(primitive, primitive), (call(0, add), call(0, call(1, e)))]:
            self.assertEqual(self.run_case([[mapper], PLUS, tree, rows], "rewrite"),
                             [expected, 1, 1, [row[1] for row in rows]])
        seed = ["q", 0]
        add_to_acc = ["op", "+", [P, one]]
        fold = [["op", "fold", [P, seed, xs]], "F2", "I"]
        counts = [[row[0], len(row[0])] for row in rows]
        primitive = ["op", "fold", [add_to_acc, seed, xs]]
        for tree, expected in [(primitive, primitive), (call(0, add_to_acc), call(0, call(1, P)))]:
            self.assertEqual(self.run_case([[fold], PLUS, tree, counts], "rewrite"),
                             [expected, 1, 1, [3, 2]])

    def test_saved_fold_accumulator_survives_restore_and_scalar_replay(self):
        xs, seed = ["v", "x"], ["q", 0]
        fold = [["op", "fold", [P, seed, xs]], "F2", "I"]
        # A local accumulator can already be abbreviated in an older
        # episode. Reload it with its original word address and replay it.
        literal = ["op", "+", [P, ["q", 1]]]
        for callback in [literal, call(1, P)]:
            primitive = ["op", "fold", [callback, seed, xs]]
            for saved, replayed in [(primitive, primitive), (call(0, callback), call(0, call(1, P)))]:
                with self.subTest(saved=saved):
                    self.assertEqual(self.run_case([[fold, PLUS], saved], "restore-fold"),
                                     [saved, 7, replayed])

    def test_rewrite_keeps_a_partial_callback_argument_behind_its_guard(self):
        e, xs, zero = ["v", "e"], ["v", "x"], ["q", 0]
        def guarded(x, y):
            return ["op", "ite", [["op", "==", [x, zero]], zero, y]]
        word = [guarded(P, ["p", 1]), "I,I", "I"]
        expr = guarded(e, ["op", "//", [["q", 12], e]])
        rows = [[[3, 0, 6], [4, 0, 2]]]
        mapper = [["op", "map", [P, xs]], "F", "L"]
        for tree in [["op", "map", [expr, xs]], call(0, expr)]:
            self.assertEqual(self.run_case([[mapper], word, tree, rows], "rewrite"),
                             [tree, 1, 1, [rows[0][1]]])

    def test_indirect_callback_candidates_rewrite_and_verify(self):
        e, xs, one, zero = ["v", "e"], ["v", "x"], ["q", 1], ["q", 0]
        for kind, op, callback, out, expected in [
            ("F", "map", ["op", "+", [e, one]], "L", [2, 3, 4]),
            ("P", "filter", ["op", "<", [one, e]], "L", [2, 3]),
            ("F2", "fold", ["op", "+", [P, e]], "I", 6),
        ]:
            with self.subTest(kind=kind):
                # Put the function second to test signature lookup, not a
                # special case for a primitive's first argument.
                args = [["p", 1]] + ([zero] if op == "fold" else []) + [P]
                word = [["op", op, args], "L," + kind, out]
                tree = call(0, xs, callback)
                cases = self.run_case([[word], tree, [[[1, 2, 3], expected]]], "learn")
                self.assertEqual(cases, [
                    [[call(0, P, callback), "L", out], call(1, xs), 1, 1, 1],
                    [[call(0, xs, P), kind, out], call(1, callback), 1, 1, 1],
                ])

    def test_dormant_callbacks_need_a_list_and_a_verified_solution(self):
        e, xs = ["v", "e"], ["v", "x"]
        plus = ["op", "+", [P, e]]
        for word, size, args in [
            ("L,F I + 50 sum map p1 p0", 3, [xs, e]),
            ("F,L I + 50 sum map p0 p1", 3, [e, xs]),
            ("F I + 50 sum map p0 x", 2, [e]),
            ("L,F2 I fold p1 50 p0", 5, [xs, plus]),
            ("F2,L I fold p0 50 p1", 5, [plus, xs]),
        ]:
            with self.subTest(word=word):
                self.assertEqual(self.run_case([word, size, 59], "recall"),
                                 [[1], call(0, *args), [0]])
                self.assertEqual(self.run_case([word, size, 58], "recall"), [[1], None, []])
        self.assertEqual(self.run_case(["L I rec2 + p0 e 0 1", 3, 59], "recall"),
                         [[0], None, []])

    def test_induction_observations_match_service_and_in_process(self):
        rows = ["heed1 brim sum 2,3 7", "heed1 brim product 2,3 12"]
        alias = ["heed1 zip sum 1,3 6", "heed1 zip product 1,3 8"]
        expected = {"L L map + e 1 p0": [["sum", [2, 3], 7], ["product", [2, 3], 12]]}
        mixed = ["heed2 reverse order 1,2 2,1"] + alias + rows
        self.assertEqual(self.run_case([mixed, ""], "induce"), [1, 2, expected, expected])
        damaged = rows + ["heed1 brim product 2,3 ?"]
        self.assertEqual(self.run_case([damaged, ""], "induce"), [0, 3, {}, {}])
        self.assertIsNone(self.run_case([rows, "L L map"], "induce"))

    def test_matching_snapshot_still_requires_current_evidence(self):
        text = "L L map + e 1 p0"
        rows = [["sum", [2, 3], 7], ["product", [2, 3], 12]]
        self.assertEqual(self.run_case({text: rows}, "admit"), [1, []])
        self.assertEqual(self.run_case({text: rows}, "bad-domain"), [0, ["bad package manifest"]])
        for evidence in [{}, {text: rows + [["sum", [4, 5], 99]]}, {text: [["sum"]]}]:
            self.assertEqual(self.run_case(evidence, "admit"), [0, ["gate refused on admission"]])


if __name__ == "__main__":
    unittest.main(verbosity=2)
