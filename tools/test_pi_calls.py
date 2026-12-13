"""Check the call audit against executable Pi, including negative controls."""
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from pi_calls import Reader, trace


ROOT = Path(__file__).resolve().parents[1]
COMPILER = (Path(sys.argv.pop(1)).resolve() if len(sys.argv) > 1 and not sys.argv[1].startswith("-")
            else ROOT / "seed" / ("pic.exe" if sys.platform == "win32" else "pic"))

PROGRAM = """
skill wanted(x) -> Any { return x + 1 }
skill decoy(x) -> Any { return x - 100 }
skill unused(x) -> Any { return x - 1 }
skill forward(callback, x) -> Any { return callback(x) }
skill factory(k) -> Any {
  let dead = fn(x) => unused(x)
  return fn(x) => wanted(x) + k
}
skill read(tool, x) -> Any {
  let selected = tool["read"]
  return forward(selected, x)
}
skill another() -> Any { return forward(decoy, 40) }
skill main() -> Any {
  let tool = {"write": decoy, "read": factory(1)}
  return read(tool, 40)
}
"""


class CallbackPaths(unittest.TestCase):
    def test_stored_returned_and_invoked_are_distinct(self):
        calls, sites = trace(Reader(PROGRAM).skills)
        self.assertEqual(sites, {"forward.callback": ["factory@2"]})
        self.assertEqual(calls["factory@2"], ["wanted"])
        self.assertNotIn("wanted", calls["factory"])
        self.assertTrue(set(calls).isdisjoint({"unused", "decoy", "another", "factory@1"}))
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder) / "callback.pi"
            target = source.with_suffix(COMPILER.suffix)
            source.write_bytes(PROGRAM.encode())
            subprocess.run([COMPILER, source, target], cwd=ROOT, check=True, capture_output=True)
            self.assertEqual(subprocess.check_output([target], cwd=folder).strip(), b"42")

    def test_one_entry_cannot_supply_another_entrys_callback(self):
        skills = Reader(PROGRAM).skills
        self.assertEqual(trace(skills, "another")[1], {"forward.callback": ["decoy"]})
        self.assertNotIn("decoy", trace(skills)[0])
        changed = PROGRAM.replace("return callback(x)", "let saved = callback return x")
        calls, sites = trace(Reader(changed).skills)
        self.assertFalse(sites)
        self.assertNotIn("wanted", calls)

    def test_named_functions_capture_and_list_assignment(self):
        calls, sites = trace(Reader("""
            skill plus(x) -> Any { return x + 1 }
            skill minus(x) -> Any { return x - 1 }
            skill wrap(run) -> Any { return x => run(x) }
            skill main() -> Any {
              let jobs = [[0, minus], [1, wrap(plus)]]
              let invoke = jobs[1][1]
              return invoke(5)
            }
        """).skills)
        self.assertEqual(sites["wrap@1.run"], ["plus"])
        self.assertEqual(sites["main.invoke"], ["wrap@1"])
        self.assertNotIn("minus", calls)

    def test_negative_branch_does_not_hide_following_calls(self):
        calls, sites = trace(Reader("""
            skill observe(x) -> Any { return x }
            skill decide(x) -> Any { return x }
            skill main() -> Any {
              let x = if not false { -1 } else { 0 }
              let apply_rule = decide
              return apply_rule(observe(x))
            }
        """).skills)
        self.assertEqual(calls["main"], ["decide", "observe"])
        self.assertEqual(sites, {"main.apply_rule": ["decide"]})

    def test_indirect_return_forwards_the_next_callback(self):
        _, sites = trace(Reader("""
            skill value(x) -> Any { return x }
            skill maker() -> Any { return value }
            skill main() -> Any {
              let build = maker
              let execute = build()
              return execute(1)
            }
        """).skills)
        self.assertEqual(sites, {"main.build": ["maker"], "main.execute": ["value"]})

    def test_iteration_join_and_guarded_null_slot(self):
        calls, sites = trace(Reader("""
            skill first(x) -> Any { return x }
            skill second(x) -> Any { return x + 1 }
            skill maybe(check) -> Any { if check == null { return 0 } return check(1) }
            skill main() -> Any {
              let rows = append([["a", first]], ["b", second])
              for row in rows { let read = row[1] do read(1) }
              return maybe(null)
            }
        """).skills)
        self.assertEqual(sites["main.read"], ["first", "second"])
        self.assertEqual(sites["maybe.check"], [])
        self.assertEqual(calls["maybe"], [])

    def test_comments_strings_and_uninvoked_callbacks_cannot_supply_proof(self):
        calls, sites = trace(Reader("""
            skill verify(x) -> Any { return x }
            skill main() -> Any {
              // verify(1)
              let doc = 'verify(2)' # verify(3)
              let help = "verify(4)"
              let f = (x) => x // verify(5)
              return 0
            }
        """).skills)
        self.assertEqual(calls, {"main": []})
        self.assertFalse(sites)


if __name__ == "__main__":
    unittest.main()
